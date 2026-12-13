"""Cheap, seeded checks for objective, policy isolation, masks and reconstruction."""

import copy
import math
import random
import unittest

import torch

from observatory.config import configuration
from observatory.learner import Heads, Population, Sampler, discount, legal_prices, returns
from observatory.market import Market


def tick(population, market):
    private = market.begin()
    choices = population.attend(private, {})
    views = {}
    for i, decision in choices.items():
        focus = decision["focus"]
        if focus in ("auction", "secondary"):
            views[i] = market.view(i, focus)
        elif focus.endswith("_history"):
            # Empty public intervals test the archive encoder independently of storage.
            views[i] = dict(as_of=market.tick - 1, start=decision["start"],
                            records=[[] for _ in range(decision["length"])])
        else:
            views[i] = {}
    decisions, traces = population.act(views)
    result = market.finish(decisions)
    eliminated = [e["slot"] for e in result["events"] if e["type"] == "elimination"]
    update = population.learn(result["rewards"], eliminated, market.tick,
                              lambda: (copy.deepcopy(market).begin(), {}))
    return decisions, traces, update


class Objective(unittest.TestCase):
    def test_cash_share_discount_and_nonterminal_bootstrap(self):
        for half_life in (100, 1000):
            gamma = discount(half_life)
            held = torch.tensor([.1], dtype=torch.float64)
            rewards = torch.ones((half_life, 1), dtype=torch.float64) * held
            self.assertAlmostEqual(returns(rewards, held, gamma)[0].item(), .1, places=12)
            self.assertAlmostEqual(returns(rewards, held * 0, gamma)[0].item(), .05, places=12)
            # A 10,000 cent purchase and three candidate perpetual cash levels after resale.
            for resale in (19_999, 20_000, 20_001):
                after = held + (resale - 10_000) / 1_000_000
                buy = returns(rewards - .01, after, gamma)[0].item()
                advantage = (resale * gamma ** half_life - 10_000) / 1_000_000
                self.assertAlmostEqual(buy - held.item(), advantage, places=12)
                self.assertEqual(round((buy - held.item()) * 2_000_000), resale - 20_000)

    def test_bid_ask_and_raise_masks(self):
        config = configuration(order_cap=1)
        account = dict(free_cash=30, free_units=1, orders=[])
        book = [dict(side="bid", price=10, mine=True), dict(side="ask", price=20, mine=True)]
        masks = legal_prices(account, {"book": book}, "secondary", config)
        self.assertEqual(masks, {"bid": (1, 19), "ask": (11, 10_000_000)})
        account["orders"].append({"order": "o"})
        self.assertEqual(legal_prices(account, {"book": book}, "secondary", config), {})
        for row in book:
            row["mine"] = False
        self.assertEqual(legal_prices(account, {"book": book}, "secondary", config),
                         {"bid": (20, 30), "ask": (1, 10)})
        auction = dict(active=True, high=50, leading=True)
        self.assertEqual(legal_prices(account, auction, "auction", config), {"raise": (51, 80)})
        auction["leading"] = False
        self.assertEqual(legal_prices(account, auction, "auction", config), {})

    def test_every_cent_and_archive_bounds(self):
        heads = Heads(32)
        rng = random.Random(352)
        # Follow a path to each target by setting the corresponding categorical logits.
        for low, high in ((1, 127), (79, 110), (1, 10_000_000), (2**30, 2**31 - 1)):
            for target in range(low, high + 1) if high < 1000 else (low, high, high - 1):
                logits = [0.0] * heads.width
                band = target.bit_length() - 1
                offset = heads.price["ask"]
                logits[offset + band] = 1000
                a, b = max(low, 1 << band), min(high, (2 << band) - 1)
                bit = 0
                while a < b:
                    mid = (a + b) // 2
                    logits[offset + 31 + 2 * bit + int(target > mid)] = 1000
                    if target > mid:
                        a = mid + 1
                    else:
                        b = mid
                    bit += 1
                self.assertEqual(Sampler(heads, rng, logits, 0).price("ask", low, high), target)
        for t in (2, 3, 21, 100_000, 2**62):
            logits = [0.0] * heads.width
            logits[2] = 1000
            d = Sampler(heads, rng, logits, 0).attention(t, False)
            self.assertTrue(1 <= d["length"] <= 20)
            self.assertTrue(1 <= d["start"] <= d["start"] + d["length"] - 1 < t)


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_cloning_training_both_stages_and_partial_resume(self):
        cfg = configuration(hidden=16, rollout=6, debug_start=6, debug_end=6)
        p, market = Population(cfg), Market(cfg)
        for model in p.models[1:]:
            for x, y in zip(p.models[0].parameters(), model.parameters()):
                self.assertTrue(torch.equal(x, y))
                self.assertNotEqual(x.data_ptr(), y.data_ptr())
        before = copy.deepcopy(p.models[0])
        for _ in range(5):
            decisions, traces, update = tick(p, market)
            self.assertEqual(update, {})
            for i, trace in traces.items():
                self.assertAlmostEqual(sum(head["logp"] for head in trace["heads"]), trace["logp"])
                if decisions[i]["focus"].endswith("_history"):
                    self.assertEqual(decisions[i]["action"], "wait")
        resumed = Population(cfg)
        resumed.load(copy.deepcopy(p.state()))
        self.assertEqual(p.digest(), resumed.digest())
        restored = tick(resumed, copy.deepcopy(market))
        result = tick(p, market)
        self.assertEqual(result, restored)
        update = result[-1]
        self.assertEqual(len(update["gradients"]), 4 * 10 * p.parameter_count)
        self.assertEqual(len(update["agents"]), 10)
        for stats in update["agents"].values():
            self.assertEqual(stats["step"], 1)
            self.assertTrue(math.isfinite(stats["loss"]))
            self.assertNotEqual(stats["bootstrap"], 0.0)
        for name in ("inputs", "recurrent", "execution"):
            self.assertTrue(any(not torch.equal(getattr(before, name), getattr(model, name))
                                for model in p.models))
        self.assertTrue(any(not torch.equal(before.attention[:, :5], m.attention[:, :5])
                            for m in p.models))
        self.assertFalse(torch.equal(p.models[0].inputs, p.models[1].inputs))
        self.assertEqual(update["hash"], p.digest())
        self.assertNotIn("gradients", tick(p, market)[-1])

    def test_private_information_and_optimizer_isolation(self):
        cfg = configuration(hidden=16, rollout=1)
        a, b = Population(cfg), Population(cfg)
        private = Market(cfg).begin()
        changed = copy.deepcopy(private)
        changed[1]["cash"] = changed[1]["free_cash"] = 0
        a.attend(private, {})
        b.attend(changed, {})
        a_views = {i: dict(book=[], last=None, high=None, leading=False, active=False)
                   for i in private}
        a_choices, a_traces = a.act(a_views)
        b_choices, b_traces = b.act(a_views)
        self.assertEqual(a_choices[0], b_choices[0])
        self.assertEqual(a_traces[0], b_traces[0])
        rewards = dict.fromkeys(private, .1)
        a.learn(rewards, [], 1, lambda: (private, {}))
        b.learn(rewards | {1: .3}, [], 1, lambda: (changed, {}))
        for x, y in zip(a.models[0].parameters(), b.models[0].parameters()):
            self.assertTrue(torch.equal(x, y))
        self.assertFalse(torch.equal(a.models[1].inputs, b.models[1].inputs))

    def test_elimination_zero_bootstrap_and_no_more_learning(self):
        cfg = configuration(hidden=16, rollout=3)
        p, market = Population(cfg), Market(cfg)
        market.drop_ticks.clear()
        market.openings.clear()
        market.accounts[1].cash += market.accounts[0].cash
        market.accounts[0].cash = 0
        update = tick(p, market)[-1]
        self.assertEqual(set(update["agents"]), {0})
        self.assertEqual(update["agents"][0]["bootstrap"], 0)
        initial = copy.deepcopy(p.models[0])
        rng = p.random[0].getstate()
        for _ in range(5):
            choices, traces, update = tick(p, market)
            self.assertNotIn(0, choices)
            self.assertNotIn(0, traces)
            self.assertNotIn(0, update.get("agents", {}))
        for old, new in zip(initial.parameters(), p.models[0].parameters()):
            self.assertTrue(torch.equal(old, new))
        self.assertEqual(p.random[0].getstate(), rng)
        self.assertEqual(p.hidden[0].abs().sum().item(), 0.0)

    def test_controls_and_frozen_swap(self):
        for mode in ("frozen", "wait", "random"):
            cfg = configuration(hidden=12, mode=mode, rollout=1)
            p, market = Population(cfg), Market(cfg)
            decisions, traces, update = tick(p, market)
            self.assertEqual(update, {})
            if mode == "wait":
                self.assertTrue(all(d["focus"] == "wait" for d in decisions.values()))
            if mode == "random":
                self.assertEqual(traces[0]["heads"][0]["logits"], [0, 0, 0])
        cfg = configuration(hidden=12, rollout=1)
        p, market = Population(cfg), Market(cfg)
        tick(p, market)
        control = Population(cfg)
        control.load(copy.deepcopy(p.state()))
        p.freeze((0, 1), True, 32)
        control.freeze((0, 1), False, 32)
        self.assertTrue(torch.equal(control.models[0].inputs, p.models[1].inputs))
        self.assertTrue(torch.equal(control.hidden, p.hidden))
        self.assertEqual(p.hidden[:2].abs().sum().item(), 0.0)
        self.assertEqual(control.random[1].getstate(), p.random[1].getstate())
        self.assertEqual(tick(p, market)[-1], {})
