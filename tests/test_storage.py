from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from observatory.config import configuration
from observatory.market import Market
from observatory.observations import collect, deliver, memories, policy_view, replay_actions
from observatory.storage import Budget, LimitReached, Store, SCHEMA


class StorageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def create(self, free=False):
        config = configuration(free_visibility=free)
        meta = dict(schema=SCHEMA, config=config, origin=None)
        return Store(self.root, "case", create=meta), Market(config)

    def step(self, store, market):
        private = market.begin()
        memory = memories(store, private, market.tick)
        decisions = {i: dict(focus="secondary", action="wait") for i in private}
        decisions[0].update(action="bid", price=21)
        if market.tick > 1:
            decisions[1] = dict(focus="auction_history", start=1, length=1, action="wait")
            decisions[2] = dict(focus="secondary_history", start=1, length=1, action="wait")
        views = deliver(market, store, private, decisions)
        record = market.finish(decisions)
        record.update(agents=collect(private, memory, views, decisions, dict.fromkeys(private, {})),
                      training={})
        store.append(market.tick, store.encode(record))
        store.db.commit()
        self.assertEqual(store.read(market.tick), record)

    def test_anonymous_views_pages_memory_and_action_replay(self):
        store, market = self.create(free=True)
        with store:
            for _ in range(12):
                self.step(store, market)
            self.assertEqual(store.read(12)["agents"][2]["retrieved"], [11, 4])
            self.assertEqual(store.read(2)["agents"][1]["view"]["records"], [[]])
            self.assertTrue(store.read(2)["agents"][0]["view"]["book"][0]["mine"])
            book = policy_view(store.read(2)["agents"][0]["view"])["book"]
            with self.assertRaises(TypeError):
                book[0]["price"] = 0
            paid = policy_view(store.read(2)["agents"][2]["view"])["records"]
            with self.assertRaises(TypeError):
                paid[0][0]["price"] = 0
            with self.assertRaises(ValueError):
                store.page("auction", 1, 2, 1)
            store.verify()
            replay_actions(Market(store.config), store, 12)
            store.db.execute("UPDATE pages SET projection=x'00' WHERE t=2")
            with self.assertRaisesRegex(ValueError, "tick 2"):
                store.verify()

    def test_process_exit_in_transaction(self):
        store, market = self.create()
        with store:
            self.step(store, market)
        # Force dirty pages out to the db, then exit without rollback or close.
        crash = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size=5')
db.execute('INSERT INTO ticks VALUES(2,zeroblob(1000000),zeroblob(32))')
os._exit(17)
"""
        proc = subprocess.run([sys.executable, "-c", crash, str(store.path / "history.sqlite")])
        self.assertEqual(proc.returncode, 17)
        with Store(self.root, "case", writable=True) as restored:
            restored.verify()
            self.assertEqual(restored.latest(), 1)
            replay = Market(restored.config)
            replay_actions(replay, restored, 1)
            self.step(restored, replay)
            replay_actions(Market(restored.config), restored, 2)

    def test_budget(self):
        with self.assertRaises(LimitReached):
            Budget(self.root, configuration(budget_gb=0.001)).require(2_000_000)
        with self.assertRaises(LimitReached):
            Budget(self.root, configuration(floor_gb=10**9)).require(0)
