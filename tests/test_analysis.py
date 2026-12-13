import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from observatory.analysis import Persistence, summarize
from observatory.config import configuration
from observatory.dashboard import Replay
from observatory.market import Market
from observatory.observations import collect, deliver
from observatory.storage import SCHEMA, Store


class ResearchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        config = configuration(seed=2**62 + 17)
        self.meta = dict(schema=SCHEMA, config=config, origin=None)
        self.store = Store(self.root, "fixture", create=self.meta)
        self.addCleanup(self.store.close)
        self.market = Market(config)
        self.market.drop_ticks = set()
        self.market.openings = {1: ("L1", 1)}

    def step(self, choice=None, slot=0, target=None):
        target = target or self.store
        private = self.market.begin()
        choices = {i: dict(focus="wait", action="wait") for i in private}
        if choice:
            choices[slot] = choice
        views = deliver(self.market, target, private, choices)
        rec = self.market.finish(choices)
        rec["agents"] = collect(private, {i: [] for i in private}, views, choices,
                                {i: {"value": None} for i in private})
        rec["training"] = {}
        target.append(rec["tick"], target.encode(rec))
        target.db.commit()
        return rec

    def test_closed_accounting_across_fork(self):
        self.step(dict(focus="auction", action="raise", price=103))
        self.step(dict(focus="secondary", action="ask", price=50))
        origin = dict(parent=self.store.name, tick=2, chain=self.store.chain(2).hex())
        with Store(self.root, "child", create=dict(self.meta, origin=origin)) as child:
            self.step(dict(focus="secondary", action="bid", price=80), 1, child)
            replay = Replay(child)
            self.assertEqual([f["tick"] for f in replay.seek(3)["frames"]], [1, 2, 3])
            self.assertEqual(replay.seek(2)["source"], self.store.name)
            self.assertEqual(replay.seek(3)["source"], child.name)
            summary = summarize(child)
            self.assertEqual(summary["ticks"], 1)
            self.assertEqual(summary["first_tick"], 3)
            self.assertEqual(summary["market"]["auction_sales"], 0)
            self.assertEqual(summary["market"]["fill_rate"], 1)
            self.assertEqual(summary["market"]["turnover"], 50)
            self.assertEqual(summary["market"]["mean_holding_ticks"], 2)
            seller, buyer = summary["agents"][0], summary["agents"][1]
            self.assertEqual(seller["passive_sales"], 1)
            self.assertEqual(seller["inherited_orders"], 1)
            self.assertEqual(buyer["aggressive_buys"], 1)
            self.assertEqual(buyer["marked_value"], buyer["opening_cash"])
            self.assertEqual(buyer["cash_share"], buyer["discounted_cash_share"])
        report = summarize(self.store, labels={"0": "analyst interpretation"})
        self.assertEqual(report["market"]["auction_payments"], 103)
        self.assertEqual(report["market"]["rebates"], 103)
        self.assertEqual(report["agents"][0]["attempts_bid"], 1)
        self.assertEqual(report["agents"][0]["fill_rate"], 0)
        self.assertIsNone(report["agents"][0]["marked_value"])
        self.assertEqual(report["analyst_labels"]["0"], "analyst interpretation")
        json.dumps(report, allow_nan=False)

    def test_sparse_market_and_live_seek(self):
        self.step()
        replay = Replay(self.store)
        self.assertEqual(replay.info()["seed"], str(self.meta["config"]["seed"]))
        with self.assertRaises(ValueError):
            replay.seek(2)
        final = self.step(dict(focus="auction_history", action="wait", start=1, length=1))
        self.assertEqual(replay.info()["latest"], 2)
        result = replay.seek(2)
        self.assertEqual(result["record"], final)
        self.assertEqual(len(result["frames"]), 2)
        self.assertEqual(result["frames"][0]["auctions"][-1]["type"], "close")
        json.dumps(result, allow_nan=False)
        report = summarize(self.store, window=1)
        self.assertIsNone(report["market"]["fill_rate"])
        self.assertEqual(report["market"]["unsold"], 1)
        self.assertEqual(report["agents"][0]["archive_requests"], 1)
        self.assertEqual(report["persistence"]["agents"][0]["orders"]["status"],
                         "insufficient activity")

    def test_reset_isolates_summary_and_chart_from_parent_ledger(self):
        self.step(dict(focus="auction", action="raise", price=103))
        self.step(dict(focus="secondary", action="ask", price=50))
        origin = dict(parent=self.store.name, tick=2, chain=self.store.chain(2).hex(),
                      reset={"offset": 2})
        self.market = Market(self.meta["config"])
        self.market.start_at(2)
        self.market.drop_ticks = set()
        self.market.openings = {2: ("L1", 1)}
        with Store(self.root, "fresh", create=dict(self.meta, origin=origin)) as child:
            self.step(target=child)
            self.step(dict(focus="auction", action="raise", price=50), target=child)
            summary = summarize(child)
            self.assertEqual(summary["ticks"], 2)
            self.assertEqual(summary["first_tick"], 3)
            self.assertEqual(summary["market"]["attempts_opened"], 1)
            self.assertEqual(summary["market"]["completed"], 1)
            self.assertEqual(summary["market"]["auction_payments"], 50)
            self.assertIsNone(summary["market"]["fill_rate"])
            for agent in summary["agents"].values():
                self.assertEqual(agent["opening_cash"], 100_000)
                self.assertEqual(agent["opening_units"], 0)
                self.assertEqual(agent["inherited_orders"], 0)

            replay = Replay(child)
            self.assertEqual(replay.seek(2)["source"], self.store.name)
            first = replay.seek(3)
            self.assertEqual(first["record"]["local_tick"], 1)
            self.assertEqual([f["tick"] for f in first["frames"]], [3])
            self.assertEqual(first["frames"][0]["auctions"], [])
            self.assertEqual([f["tick"] for f in replay.seek(4)["frames"]], [3, 4])
            self.assertEqual([f["tick"] for f in replay.seek(2)["frames"]], [1, 2])

    def test_profiles_compare_only_shared_context_and_full_windows(self):
        profiles = Persistence(10)
        for tick in range(1, 28):
            for slot, focus in enumerate(("secondary", "auction", "secondary")):
                free = int(slot == 2 and tick > 10)
                decision = dict(focus=focus, action="wait")
                obs = dict(private=dict(free_cash=200, free_units=free), decision=decision)
                profiles.add(slot, obs, (True, True), True)
            profiles.end_tick(tick)
        report = profiles.result()
        self.assertEqual(report["complete_windows"], 2)
        self.assertEqual(report["agents"][0]["attention"]["similarity"], 1)
        self.assertEqual(report["agents"][0]["attention"]["same_minus_other"], 1)
        self.assertIsNone(report["agents"][2]["attention"]["similarity"])
        self.assertIsNone(report["agents"][0]["orders"]["similarity"])
