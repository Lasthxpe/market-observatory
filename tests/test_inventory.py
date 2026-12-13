"""Paired inventory protocols. All persistence is in disposable data roots."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest

import torch

from observatory.analysis import summarize
from observatory.config import configuration
from observatory.learner import legal_prices
from observatory.market import Market, WINDOW
from observatory.observations import deliver, memories
from observatory.session import advance, initialize, replay, restore
from observatory.storage import Store


def settings(supply):
    return configuration(seed=917, hidden=12, rollout=32, supply=supply)


class InventoryMarket(unittest.TestCase):
    def test_legacy_default_and_invalid_supply(self):
        legacy = Market(configuration())
        self.assertEqual(legacy.supply, "legacy")
        self.assertTrue(legacy.auction_enabled)
        self.assertEqual((len(legacy.openings), len(legacy.drop_ticks)), (500, 500))
        with self.assertRaises(ValueError):
            settings("unknown")

    def test_starting_inventory_is_sellable_before_first_action(self):
        config = settings("starting")
        market = Market(config)
        market.check()
        self.assertEqual((market.tick, market.initial_units, market.drops), (0, 100, 0))
        self.assertEqual(market.issued, 1_000)
        self.assertFalse(market.drop_schedule)
        for account in market.accounts:
            self.assertEqual(list(account.held), [0] * 100)
            self.assertEqual((account.cash, account.free_units), (100_000, 100))
        for slot, account in market.begin().items():
            self.assertEqual((account["tick"], account["free_units"]), (1, 100))
            self.assertFalse(account["notices"] or account["orders"])
            view = market.view(slot, "secondary")
            prices = legal_prices(account, view, "secondary", config)
            self.assertEqual(prices["ask"], (1, config["ask_cap"]))
        first = market.finish({0: dict(focus="secondary", action="ask", price=127)})
        self.assertEqual([e["type"] for e in first["events"]], ["post"])
        self.assertEqual(first["balances"][0]["reserved_units"], 1)
        self.assertEqual(first["rewards"], dict.fromkeys(range(10), 0.1))
        market.begin()
        second = market.finish({1: dict(focus="secondary", action="bid", price=128)})
        trade, = second["events"]
        self.assertEqual((trade["type"], trade["price"], trade["holding"]), ("trade", 127, 2))
        self.assertEqual([(a.cash, a.units) for a in market.accounts[:2]],
                         [(100_127, 99), (99_873, 101)])

    def test_balanced_private_receipts_and_matched_execution(self):
        a, b = Market(settings("staggered")), Market(settings("starting"))
        self.assertEqual((a.tick, a.initial_units, a.drops), (0, 0, 0))
        self.assertEqual(a.issued, 0)
        schedule = a.drop_schedule.copy()
        self.assertEqual(schedule, Market(settings("staggered")).drop_schedule)
        self.assertEqual(len(schedule), 1_000)
        self.assertTrue(all(1 <= t <= WINDOW for t in schedule))
        self.assertEqual(Counter(schedule.values()), dict.fromkeys(range(10), 100))
        for market in (a, b):
            self.assertFalse(market.auction_enabled or market.openings)
        received = Counter()
        for tick in range(1, WINDOW + 2):
            private = a.begin()
            b.begin()
            left, right = a.finish({}), b.finish({})
            self.assertEqual(left["shuffle"], right["shuffle"])
            self.assertFalse(right["events"])
            expected = [schedule[tick]] if tick in schedule else []
            self.assertEqual([(e["type"], e["slot"]) for e in left["events"]],
                             [("drop", slot) for slot in expected])
            self.assertEqual([(slot, notice) for slot, own in private.items()
                              for notice in own["notices"]],
                             [(slot, {"type": "drop"}) for slot in expected])
            received.update(expected)
            self.assertEqual((left["drops"], right["drops"]), (received.total(), 0))
            for record in (left, right):
                self.assertIsNone(record["auction"])
                self.assertFalse(record["public"]["auction"])
                for field in ("attempts", "completed", "pending", "sold"):
                    self.assertEqual(record[field], 0)
                self.assertEqual(sum(row["cash"] for row in record["balances"]), 1_000_000)
                self.assertEqual(sum(row["units"] for row in record["balances"]), record["issued"])
                self.assertEqual(record["issued"] + record["unissued"], 1_000)
        self.assertEqual(received, dict.fromkeys(range(10), 100))
        self.assertEqual((left["issued"], right["issued"]), (1_000, 1_000))

    def test_auction_views_unavailable_even_with_forced_attention(self):
        for supply in ("staggered", "starting"):
            market = Market(settings(supply))
            market.begin()
            market.finish({})
            private = market.begin()
            with self.assertRaises(ValueError):
                market.view(0, "auction")
            choices = {i: dict(focus="auction_history", start=1, length=1) for i in private}
            with self.assertRaises(ValueError):
                deliver(market, None, private, choices)
            forced = market.finish({0: dict(focus="auction", action="raise", price=100)})
            self.assertEqual([e["type"] for e in forced["events"] if e["type"] != "drop"],
                             ["reject"])
            self.assertFalse(forced["balances"][0]["reserved_cash"])


class InventoryLearning(unittest.TestCase):
    def test_twin_copies_only_a_fresh_seeded_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            initialize(root, "left", settings("staggered"))
            with Store(root, "left", writable=True) as left:
                fresh = restore(left, 0).population
                initialize(root, "right", settings("starting"), fresh_state=fresh.state())
                with Store(root, "right") as right:
                    self.assertIsNone(right.meta["origin"])
                    self.assertEqual(left.snapshots(), right.snapshots())
                    self.assertEqual(fresh.digest(), restore(right, 0).population.digest())
                advance(left, 1)
                experienced = restore(left, 1).population.state()
                with self.assertRaisesRegex(ValueError, "identical fresh"):
                    initialize(root, "invalid", settings("starting"), fresh_state=experienced)
                self.assertFalse((root / "invalid").exists())

    def test_fresh_pair_masks_and_mid_rollout_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            openings = {}
            for arm in ("staggered", "starting"):
                initialize(root, arm, settings(arm))
                with Store(root, arm) as store:
                    self.assertIsNone(store.meta["origin"])
                    self.assertEqual(store.latest(), 0)
                    sim = restore(store, 0)
                    self.assertEqual(sim.market.drop_schedule, Market(settings(arm)).drop_schedule)
                    plan = store.meta["allocation"]
                    expected = ([[t, i] for t, i in sorted(sim.market.drop_schedule.items())]
                                if arm == "staggered" else [[0, i] for i in range(10) for _ in range(100)])
                    self.assertEqual(plan["schedule"], expected)
                    self.assertEqual(len(plan["sha256"]), 64)
                    self.assertEqual(memories(store, sim.market.active, 1),
                                     {slot: [] for slot in range(10)})
                    openings[arm] = sim.population
            a, b = openings.values()
            self.assertEqual(a.digest(), b.digest())
            state = a.state()
            self.assertEqual(len(set(state["random"])), 10)
            self.assertFalse(torch.count_nonzero(state["hidden"]))
            self.assertFalse(state["rollout"])
            self.assertTrue(all(not o["state"] for o in state["optimizers"]))
            for model in state["models"][1:]:
                torch.testing.assert_close(model, state["models"][0], rtol=0, atol=0)
            a.random[0].random()
            self.assertEqual(b.state()["random"], state["random"])

            shuffles = {}
            for arm, units in (("staggered", 0), ("starting", 100)):
                with Store(root, arm, writable=True) as store:
                    advance(store, 17)
                    self.assertEqual(len(restore(store, 17).population.rollout), 17)
                    advance(store, 19)
                    self.assertEqual(store.latest(), 36)
                    shuffles[arm] = []
                    for record in store.records(1, 36):
                        shuffles[arm].append(record["shuffle"])
                        first = record["tick"] == 1
                        for agent in record["agents"].values():
                            if first:
                                self.assertEqual(agent["retrieved"], [])
                            self.assertEqual(agent["attention_cost"], 1)
                            self.assertEqual(agent["trace"]["heads"][0]["mask"],
                                             [0, 4] if first else [0, 2, 4])
                            self.assertIn(agent["decision"]["focus"],
                                          ("secondary", "secondary_history", "wait"))
                            self.assertNotEqual(agent["decision"]["action"], "raise")
                            self.assertEqual(set(agent["private"]), {
                                "tick", "cash", "reserved_cash", "free_cash", "units",
                                "reserved_units", "free_units", "notices", "orders"})
                    agents = summarize(store)["agents"]
                    self.assertEqual([row["opening_units"] for row in agents.values()], [units] * 10)
                    # Continuous replay from zero must match both saved checkpoints.
                    result = replay(store)
                    self.assertTrue(result["actions"]["exact"] and result["learner"]["exact"])
                    self.assertEqual(result["learner"]["updates"], 1)
            self.assertEqual(shuffles["staggered"], shuffles["starting"])
