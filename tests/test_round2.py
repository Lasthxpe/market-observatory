import copy
from pathlib import Path
import tempfile
import unittest

import torch

from observatory.__main__ import execute, parser
from observatory.config import configuration
from observatory.market import Market, WINDOW
from observatory.observations import deliver, memories, policy_account, policy_view
from observatory.session import advance, initialize, replay, restore
from observatory.storage import Store


class ExperiencedOpening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.cfg = configuration(seed=917, hidden=12, rollout=32)
        initialize(cls.root, "pilot", cls.cfg)
        with Store(cls.root, "pilot", writable=True) as pilot:
            advance(pilot, 512)
        execute(parser().parse_args(["--root", str(cls.root), "round2", "pilot", "returning",
                                    "--at", "512"]))

    def test_opening_preserves_learners_and_only_permitted_memory(self):
        with Store(self.root, "returning") as store:
            parent = store.parent
            before = restore(parent, 512)
            after = restore(store, 512)
            self.assertTrue(before.market.orders)
            self.assertEqual(after.population.digest(), before.population.digest())
            self.assertEqual(after.population.rollout, [])
            self.assertTrue(torch.equal(after.population.initial, before.population.hidden))
            self.assertEqual(after.market.local_tick, 0)
            self.assertEqual(after.market.orders, {})
            self.assertIsNone(after.market.auction)
            self.assertIsNone(after.market.last)
            self.assertFalse(after.market.retry_queue)
            accounts = after.market.begin()
            recalled = memories(store, accounts, 513)
            for i, account in accounts.items():
                self.assertEqual((account["tick"], account["cash"], account["units"]), (513, 100000, 0))
                self.assertFalse(account["reserved_cash"] or account["reserved_units"])
                self.assertFalse(account["orders"] or account["notices"])
                self.assertNotIn("local_tick", account)
                self.assertNotIn("auction", account)
                self.assertEqual([entry["tick"] for entry in recalled[i]], [512, 505, 449, 1])
                for entry in recalled[i]:
                    expected = parent.read(entry["tick"])["agents"][i]
                    self.assertEqual(entry["private"], policy_account(expected["private"]))
                    self.assertEqual(entry["view"], policy_view(expected["view"]))
                    self.assertEqual(entry["decision"], expected["decision"])
                    self.assertEqual(set(entry), {"tick", "private", "view", "decision"})
            choices = {i: dict(focus="auction_history", start=1, length=20, action="wait")
                       for i in accounts}
            views = deliver(after.market, store, accounts, choices)
            self.assertEqual(views[0], parent.page("auction", 1, 20, 512))
            self.assertTrue(any(views[0]["records"]))
            self.assertEqual(after.market.finish(choices)["rewards"], dict.fromkeys(accounts, 0.1))

    def test_resume_replay_and_cross_boundary_archives(self):
        with Store(self.root, "returning", writable=True) as store:
            advance(store, 17)
            self.assertEqual(len(restore(store, 529).population.rollout), 17)
            advance(store, 31)
            self.assertEqual(store.latest(), 560)
            first = store.read(513)
            for i, agent in first["agents"].items():
                self.assertEqual(agent["trace"]["heads"][0]["mask"], list(range(5)))
                self.assertEqual(store.read(1)["agents"][i]["trace"]["heads"][0]["mask"], [0, 1, 4])
                self.assertEqual(first["rewards"][i], .1)
            for venue in ("secondary", "auction"):
                records = store.page(venue, 503, 20, 522)["records"]
                self.assertEqual(records[:10], store.parent.page(venue, 503, 10, 512)["records"])
                self.assertEqual(records[10:], [store.read(t)["public"][venue] for t in range(513, 523)])
                with self.assertRaises(ValueError):
                    store.page(venue, 504, 20, 522)
            for t in range(513, 561):
                record = store.read(t)
                self.assertEqual(record["local_tick"], t - 512)
                self.assertEqual(record["shuffle"], store.parent.read(t - 512)["shuffle"])
                self.assertEqual(bool(record["training"]), t == 544)
                self.assertTrue(all(513 <= o["tick"] <= t for o in record["book"]))
            update = store.read(544)["training"]
            self.assertEqual((update["start"], update["end"]), (513, 544))
            self.assertEqual([v["step"] for v in update["agents"].values()], [17] * 10)
            self.assertEqual(len(restore(store, 560).population.rollout), 16)
            result = replay(store)
            self.assertTrue(result["actions"]["exact"] and result["learner"]["exact"])
            self.assertEqual(result["learner"]["updates"], 1)
            self.assertEqual(store.parent.latest(), 512)

    def test_ordinary_fork_and_partial_sequence_guard(self):
        with Store(self.root, "pilot") as source:
            initialize(self.root, "ordinary", self.cfg, source, 512)
            with Store(self.root, "ordinary", writable=True) as child:
                self.assertEqual(restore(child, 512).market.check(), source.read(512)["checksum"])
                advance(child, 1)
                self.assertNotIn("local_tick", child.read(513))
                with self.assertRaisesRegex(ValueError, "rollout"):
                    initialize(self.root, "invalid", self.cfg, child, 513, reset=True)

    def test_local_schedule_expiry_and_unambiguous_timestamps(self):
        original = Market(self.cfg)
        fresh = copy.deepcopy(original)
        fresh.start_at(100000)
        for n in range(1, 7):
            fresh.begin()
            original.begin()
            if n == 2:
                self.assertEqual(fresh.view(0, "auction")["remaining"], 5)
                self.assertEqual(fresh.view(0, "auction")["close"], 100006)
            record = fresh.finish({})
            other = original.finish({})
            self.assertEqual(record["shuffle"], other["shuffle"])
            if n in (2, 3):
                drops = [e["slot"] for e in record["events"] if e["type"] == "drop"]
                self.assertEqual(drops, [4 if n == 2 else 3])
        self.assertIsNone(fresh.retry_at)
        self.assertEqual(record["public"]["auction"][0]["duration"], 5)
        self.assertEqual(record["pending"], 1)
        fresh.tick = 100000 + WINDOW - 1
        fresh.openings.clear()
        fresh.begin()
        fresh.finish({})
        self.assertGreater(fresh.retry_at, 110000)
