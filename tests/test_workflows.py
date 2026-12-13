import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from observatory.__main__ import execute, parser
from observatory.config import configuration
from observatory.session import advance, initialize, replay, restore
from observatory.storage import Budget, Store, export_run, writer


class Workflows(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config = configuration(hidden=12, rollout=4, commit_interval=3,
                                    checkpoint_interval=10, debug_start=4, debug_end=4)
        initialize(self.root, "base", self.config)

    def cli(self, *parts):
        return execute(parser().parse_args(["--root", str(self.root), *parts]))

    def open(self, name="base"):
        return Store(self.root, name, writable=True)

    def test_partial_rollout_resume_and_fork(self):
        with self.open() as store:
            advance(store, 7)
            self.assertGreater(store.sizes()["gradient_bytes"], 0)
            initialize(self.root, "copy", self.config, store, 7)
            advance(store, 9)
            self.assertEqual(list(store.snapshots()), [0, 7, 10, 16])
            self.assertTrue(replay(store)["learner"]["exact"])
            with self.open("copy") as child:
                advance(child, 9)
                self.assertEqual(store.snapshots()[16], child.snapshots()[16])
                self.assertEqual(store.chain(16), child.chain(16))
                self.assertEqual(list(child.records()), list(store.records()))
                self.assertTrue(replay(child)["actions"]["exact"])
                target = self.root / "bundle"
                export_run(child, target, Budget(self.root, self.config))
        with Store(target, "copy") as imported:
            self.assertEqual(imported.latest(), 16)
            self.assertTrue(replay(imported)["learner"]["exact"])

    def test_failed_write_replays_committed_tail_and_resumes(self):
        with self.open() as store:
            append = store.append

            def interrupt(tick, blobs):
                append(tick, blobs)
                if tick == 5:
                    raise sqlite3.OperationalError("simulated disk failure")

            with patch.object(store, "append", interrupt):
                with self.assertRaises(sqlite3.OperationalError):
                    advance(store, 8)
            self.assertEqual(store.latest(), 3)
            self.assertEqual(list(store.snapshots()), [0])
        with self.open() as store:
            result = advance(store, 5)
            self.assertEqual(result["end"], 8)
            self.assertEqual(replay(store)["learner"]["updates"], 2)
            self.assertEqual(len(list(store.records())), 8)

    def test_intervention_and_paired_seed_controls(self):
        self.cli("resume", "base", "--ticks", "5")
        self.cli("intervene", "base", "pair", "--slots", "1", "9", "--ticks", "6", "--seeds", "812")
        with self.open("pair-812-control") as a, self.open("pair-812-swap") as b:
            self.assertEqual(a.latest(), b.latest())
            self.assertEqual(a.read(5), b.read(5))
            left, right = restore(a, 5), restore(b, 5)
            self.assertEqual(left.market.check(), right.market.check())
            self.assertEqual(left.market.orders, right.market.orders)
            self.assertEqual(left.population.random[1].getstate(), right.population.random[1].getstate())
            self.assertTrue(left.population.models[1].inputs.equal(right.population.models[9].inputs))
            self.assertEqual(left.population.hidden[[1, 9]].abs().sum().item(), 0)
            for x, y in zip(a.records(6), b.records(6)):
                self.assertEqual(x["shuffle"], y["shuffle"])
                self.assertEqual(x["training"], y["training"])
                self.assertFalse(x["training"])
            self.assertTrue(replay(b)["learner"]["exact"])

    def test_batch_cli_and_visibility(self):
        path = self.root / "test.json"
        path.write_text(json.dumps(self.config))
        result = self.cli("batch", "grid", "--config", str(path), "--ticks", "3",
                          "--seeds", "7", "8", "--conditions", "baseline", "patient", "visible", "wait")
        self.assertEqual(len(result), 8)
        with self.open("grid-7-baseline") as a, self.open("grid-7-patient") as b:
            self.assertEqual(a.read(1)["agents"], b.read(1)["agents"])
            self.assertEqual(b.config["half_life"], 1000)
        visible = self.cli("inspect", "grid-7-visible", "1", "--slot", "0")
        self.assertIn("secondary", visible["private"])
        self.assertIn("auction", visible["private"])
        self.assertEqual(self.cli("summary", "grid-8-wait")["market"]["volume"], 0)

    def test_limit_and_concurrent_writer(self):
        with self.open() as store:
            result = advance(store, 4, limits={"budget_gb": .005})
            self.assertEqual(store.latest(), 0)
            self.assertIn("budget", result["stopped"])
            self.assertEqual(advance(store, 4)["end"], 4)
        with writer(self.root):
            with self.assertRaises(TimeoutError):
                with writer(self.root):
                    self.fail("two writers")
