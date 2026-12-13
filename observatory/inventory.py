"""Bounded paired inventory experiment. Invoke with python -m observatory.inventory."""

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tempfile
import time
import traceback
from uuid import uuid4

from .config import configuration
from .observations import memories
from .runtime import Monitor, source_digest
from .session import advance, initialize, replay, replay_learning, restore
from .storage import GB, Store, data_root, directory_size, now, writer

ARMS = {"A": "staggered", "B": "starting"}
TARGET = 20_000


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def save(path, payload):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def arm(base, key):
    return data_root(base / key), ARMS[key] + "-917"


def settings(key):
    return configuration(seed=917, supply=ARMS[key], mode="adaptive", device="cpu",
                         threads=1, hidden=128, rollout=32, half_life=100, temperature=1.0)


def prepare_pair(base, resume):
    """Persist both allocations. Reopen and compare the actual checkpoints before play."""
    import torch
    initial = {}
    digests = {}
    for key in ARMS:
        root, name = arm(base, key)
        config = settings(key)
        with writer(root):
            if not resume:
                twin = initial["A"].population.state() if key == "B" else None
                initialize(root, name, config, fresh_state=twin)
            with Store(root, name) as s:
                require(s.parent is None and s.config == config, "Unexpected lineage or config")
                require(s.meta["environment"]["code_sha256"] == source_digest(), "Source mismatch")
                if not resume:
                    require(s.latest() == 0 and list(s.snapshots()) == [0], "Run already started")
                    for table in ("ticks", "pages", "gradients"):
                        require(s.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0,
                                "Nonempty opening history")
                sim = initial[key] = restore(s, 0)
                m = sim.market
                require(m.active == list(range(10)) and not m.orders and not m.auction_enabled,
                        "Unexpected opening market")
                require(memories(s, m.active, 1) == {i: [] for i in range(10)}, "Inherited memory")
                units = 0 if key == "A" else 100
                for account in m.accounts:
                    require(account.cash == account.free_cash == 100_000 and
                            account.free_units == units and list(account.held) == [0] * units
                            and not account.notices, "Invalid opening endowment")
                plan = s.meta["allocation"]
                events = plan["schedule"]
                digest = hashlib.sha256(json.dumps(events, separators=(",", ":")).encode()).hexdigest()
                require(plan["sha256"] == digest, "Allocation hash mismatch")
                require(Counter(i for t, i in events) == dict.fromkeys(range(10), 100), "Entitlements")
                times = [t for t, i in events]
                if key == "A":
                    require(times == sorted(set(times)) and 1 <= min(times) <= max(times) <= 10_000,
                            "Invalid staggered timetable")
                else:
                    require(set(times) == {0} and m.issued == 1000, "Invalid starting inventory")
                path = root / "schedule.json"
                if resume:
                    require(json.loads(path.read_text()) == plan, "Stored schedule mismatch")
                else:
                    save(path, plan)
                digests[key] = digest

    a, b = initial.values()
    require(a.population.digest() == b.population.digest(), "Learner mismatch")
    for attr in ("shuffle_rng", "id_rng"):
        require(getattr(a.market, attr).getstate() == getattr(b.market, attr).getstate(),
                "Execution RNG mismatch")
    left, right = a.population.state(), b.population.state()
    require(left["optimizers"] == right["optimizers"] and
            all(not opt["state"] for opt in left["optimizers"]), "Adam state mismatch")
    require(left["random"] == right["random"] and len(set(left["random"])) == 10,
            "Sampling RNG mismatch")
    pointers = set()
    for state in (left, right):
        require(not state["rollout"] and not torch.count_nonzero(state["hidden"])
                and not torch.count_nonzero(state["initial"]), "Inherited recurrent state")
        for model in state["models"]:
            torch.testing.assert_close(model, left["models"][0], rtol=0, atol=0)
            pointers.add(next(iter(model.values())).data_ptr())
    require(len(pointers) == 20, "Shared model storage")
    checks = dict(code_sha256=source_digest(), learner_sha256=a.population.digest(),
                  allocation_sha256=digests, config={k: settings(k) for k in ARMS},
                  independent_models=20, distinct_streams_per_arm=10,
                  matched_sampling_and_execution=True, empty_optimizers_and_memory=True,
                  no_parent=True, opening_ledgers_verified=True)
    path = base / "opening.json"
    if resume:
        require(checks == json.loads(path.read_text()), "Opening checks changed")
    else:
        save(path, checks)
    print("Opening checks passed", checks["learner_sha256"], flush=True)


def validate(store, target):
    require(store.latest() == target and target in store.snapshots(), "Missing endpoint")
    store.db.execute("BEGIN")
    result = replay(store, "actions")
    print(now(), "SQLite, history chain, snapshots and recorded actions passed", flush=True)
    result["learner"] = replay_learning(restore(store, 0), target)
    print(now(), "Learner replay passed", flush=True)
    checkpoints = {}
    for tick, digest in store.snapshots().items():
        sim = restore(store, tick)
        pending = len(sim.population.rollout)
        require(pending == tick % store.config["rollout"], "Unexpected pending sequence")
        if tick and tick % store.config["rollout"] == 0:
            require(sim.population.digest() == digest, "Unexpected checkpoint state")
        checkpoints[tick] = dict(learner_sha256=digest, pending=pending, issued=sim.market.issued)
    if target == TARGET:
        require(10_000 in checkpoints and checkpoints[target]["issued"] == 1000,
                "Missing phase boundary or supply")
    return dict(**result, integrity_check="ok", chain_sha256=store.chain(target).hex(),
                checkpoints=checkpoints)


def worker(base, key, target, phase, gate, out):
    root, name = arm(base, key)
    with (out / f"{key}.log").open("x", encoding="utf-8", buffering=1) as log, \
            redirect_stdout(log), redirect_stderr(log):
        try:
            with writer(root), Store(root, name, writable=phase == "run") as store:
                require(store.config == settings(key) and store.parent is None, "Wrong run")
                require(store.meta["environment"]["code_sha256"] == source_digest(), "Code changed")
                remaining = target - store.latest()
                require(remaining >= 0, "Endpoint already exceeded")
                restore(store, 0)
                print(now(), name, phase, store.latest(), "to", target, flush=True)
                with Monitor("cpu") as monitor:
                    gate.wait()
                    start, clock = now(), time.perf_counter()
                    print(start, "start", flush=True)
                    if phase == "run":
                        result = advance(store, remaining)
                    else:
                        result = validate(store, target)
                    finish, end = time.perf_counter(), now()
                info = dict(name=name, pid=os.getpid(), start_utc=start, end_utc=end,
                            monotonic_start=clock, monotonic_end=finish, seconds=finish-clock,
                            result=result, resources=monitor.result)
                save(out / f"{key}.json", info)
                print(json.dumps(info, indent=2))
                require(store.latest() == target and target in store.snapshots(), "Partial run")
        except BaseException:
            gate.abort()
            traceback.print_exc()
            raise


def concurrent(base, target, phase):
    ctx = mp.get_context("spawn")
    gate = ctx.Barrier(2, timeout=120)
    out = base / f"{phase}-{uuid4().hex[:10]}"
    out.mkdir()
    print(phase, out, flush=True)
    children = [ctx.Process(target=worker, args=(base, k, target, phase, gate, out)) for k in ARMS]
    minimum_disk = shutil.disk_usage(base).free
    peak_bytes = directory_size(base)
    with Monitor("cpu") as aggregate:
        for child in children:
            child.start()
        while any(p.is_alive() for p in children):
            minimum_disk = min(minimum_disk, shutil.disk_usage(base).free)
            peak_bytes = max(peak_bytes, directory_size(base))
            time.sleep(1)
        for child in children:
            child.join()
    stats = dict(**aggregate.result, minimum_disk_free=minimum_disk,
                 peak_pair_bytes=max(peak_bytes, directory_size(base)),
                 exit_codes=[child.exitcode for child in children])
    save(out / "aggregate.json", stats)
    require(not any(stats["exit_codes"]), f"Check logs in {out}. Committed ticks are preserved.")
    results = [json.loads((out / f"{k}.json").read_text()) for k in ARMS]
    stats["overlap_seconds"] = max(0, min(r["monotonic_end"] for r in results) -
                                   max(r["monotonic_start"] for r in results))
    save(out / "aggregate.json", stats)
    if phase == "run" and all(r["result"]["start"] == 0 for r in results):
        require(stats["overlap_seconds"] > 0, "No overlap")
    print(phase, "completed, overlap (seconds)", stats["overlap_seconds"], flush=True)


def run(base, target, resume=False, verify=False):
    if not (resume or verify):
        base.mkdir(parents=True, exist_ok=False)
    require((base / "opening.json").is_file() or not (resume or verify), "No prepared pair")
    cfg = settings("A")
    require(shutil.disk_usage(base).free > (cfg["floor_gb"] + 2 * cfg["budget_gb"]) * GB,
            "Insufficient disk headroom for the pair")
    with writer(base):
        prepare_pair(base, resume or verify)
        if not verify:
            concurrent(base, target, "run")
        concurrent(base, target, "verify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--smoke", action="store_true", help="96 ticks per disposable arm plus replay")
    actions.add_argument("--resume", action="store_true", help="Finish only the remaining ticks")
    actions.add_argument("--verify", action="store_true", help="Replay existing pair without advancing")
    parser.add_argument("--output", help="New pair folder, default <data root>/inventory-917")
    args = parser.parse_args()
    if args.smoke:
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp).resolve() / "pair", 96)
    else:
        base = data_root(args.output) if args.output else data_root() / "inventory-917"
        run(base, TARGET, args.resume, args.verify)


if __name__ == "__main__":
    main()
