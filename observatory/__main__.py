"""Local-only command line. Every execution session has an explicit budget."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sqlite3
import sys

from .config import DEFAULTS, LIMITS, MODES, SUPPLIES, configuration
from .storage import Budget, Store, data_root, export_run, writer

CONDITIONS = {
    "baseline": {"half_life": 100},
    "patient": {"half_life": 1000},
    "visible": {"free_visibility": True},
    "random": {"mode": "random"},
    "frozen": {"mode": "frozen"},
    "wait": {"mode": "wait"},
}


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return value


def parser():
    cli = argparse.ArgumentParser(prog="python -m observatory")
    cli.add_argument("--root", help="Directory containing runs (default OBSERVATORY_RUNS or ./runs)")
    commands = cli.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "resume", "step", "replay", "fork", "round2", "intervene", "batch",
                "summary", "inspect", "dashboard", "export", "benchmark", "info"):
        p = commands.add_parser(cmd)
        p.add_argument("name", help="Run name or new batch prefix")
        if cmd in ("run", "resume", "intervene", "batch"):
            p.add_argument("--ticks", type=positive, required=True, help="Additional market ticks")
        if cmd in ("run", "resume", "step", "fork", "intervene", "batch", "benchmark", "export"):
            for key in LIMITS:
                p.add_argument("--" + key.replace("_", "-"), type=type(DEFAULTS[key]))
        if cmd in ("run", "batch"):
            p.add_argument("--config", type=Path)
            p.add_argument("--device", choices=("cpu", "cuda"))
            p.add_argument("--threads", type=positive)
        if cmd == "run":
            p.add_argument("--seed", type=int)
            p.add_argument("--supply", choices=SUPPLIES)
            p.add_argument("--mode", choices=MODES)
            p.add_argument("--half-life", type=positive)
            p.add_argument("--free-visibility", action=argparse.BooleanOptionalAction, default=None)
        if cmd == "batch":
            p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["baseline", "patient"])
        if cmd in ("intervene", "batch"):
            p.add_argument("--seeds", type=int, nargs="+", required=True)
        if cmd in ("fork", "round2", "intervene"):
            p.add_argument("destination")
            p.add_argument("--at", type=int, help="Checkpoint tick, defaults to run end")
        if cmd == "intervene":
            p.add_argument("--slots", type=int, nargs=2, required=True)
        if cmd == "replay":
            p.add_argument("--kind", choices=("actions", "learner", "both"), default="both")
            p.add_argument("--start", type=int)
            p.add_argument("--end", type=int)
        if cmd == "summary":
            p.add_argument("--window", type=positive, default=1000)
            p.add_argument("--labels", type=Path)
        if cmd == "inspect":
            p.add_argument("tick", type=positive)
            p.add_argument("--slot", type=int, choices=range(10))
        if cmd in ("summary", "inspect", "benchmark"):
            p.add_argument("--out", type=Path)
        if cmd == "dashboard":
            p.add_argument("--port", type=int, default=8765)
        if cmd == "export":
            p.add_argument("destination", type=Path)
        if cmd == "benchmark":
            p.add_argument("--ticks", type=positive, default=256)
            p.add_argument("--pilot", type=int, default=0, choices=range(10001), metavar="0..10000")
    return cli


def selected(args, keys):
    return {k: v for k, v in vars(args).items() if k in keys and v is not None}


def execute(args):
    from .session import advance, initialize, replay
    root, name, cmd = data_root(args.root), args.name, args.cmd
    limits = selected(args, LIMITS)
    configuration(**limits)
    if cmd == "benchmark":
        from .benchmark import calibrate
        return calibrate(root, name, args.ticks, args.pilot, limits)
    if cmd in ("run", "batch"):
        config = configuration(args.config, **selected(args, DEFAULTS))
        if cmd == "run":
            initialize(root, name, config)
            with Store(root, name, writable=True) as store:
                return advance(store, args.ticks)
        results = []
        for seed in args.seeds:
            for condition in args.conditions:
                run = f"{name}-{seed}-{condition}"
                settings = dict(config, seed=seed, half_life=100, mode="adaptive", free_visibility=False)
                initialize(root, run, configuration(**(settings | CONDITIONS[condition])))
                with Store(root, run, writable=True) as store:
                    results.append(advance(store, args.ticks))
                    if results[-1]["ticks"] != args.ticks:
                        return results
        return results
    with Store(root, name, writable=cmd in ("step", "resume")) as store:
        if cmd in ("step", "resume"):
            return advance(store, getattr(args, "ticks", 1), limits=limits)
        if cmd == "info":
            return dict(metadata=store.meta, latest=store.latest(), sizes=store.sizes(),
                        checkpoint_digests=store.snapshots())
        if cmd == "inspect":
            record = store.read(args.tick)
            return record if args.slot is None else record["agents"].get(args.slot, {"active": False})
        if cmd == "summary":
            from .analysis import summarize
            labels = json.loads(args.labels.read_text(encoding="utf-8-sig")) if args.labels else None
            return summarize(store, args.window, labels)
        if cmd == "dashboard":
            from .dashboard import serve
            return serve(store, args.port)
        if cmd == "replay":
            return replay(store, args.kind, args.start, args.end)
        config = store.config | limits
        if cmd == "export":
            export_run(store, args.destination, Budget(root, config))
            return dict(exported=str(args.destination.resolve()), run=name)
        if cmd in ("fork", "round2"):
            return initialize(root, args.destination, config, store, args.at, reset=cmd == "round2")
        if cmd == "intervene":
            results = []
            for seed in args.seeds:
                for swap in (False, True):
                    run = f"{args.destination}-{seed}-{'swap' if swap else 'control'}"
                    intervention = dict(slots=args.slots, swap=swap, seed=seed, recurrent="clear selected")
                    initialize(root, run, config, store, args.at, intervention)
                    with Store(root, run, writable=True) as child:
                        results.append(advance(child, args.ticks))
                        if results[-1]["ticks"] != args.ticks:
                            return results
            return results


def main():
    args = parser().parse_args()
    read_only = args.cmd in ("summary", "inspect", "dashboard", "info", "replay")
    try:
        out = getattr(args, "out", None)
        if out and out.exists():
            raise FileExistsError(f"Choose a new output file. {out} exists.")
        with nullcontext() if read_only else writer(data_root(args.root)):
            result = execute(args)
        if result is not None:
            text = json.dumps(result, indent=2, allow_nan=False)
            if out:
                with out.open("x", encoding="utf-8") as handle:
                    handle.write(text + "\n")
                print(out.resolve())
            else:
                print(text)
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        if not read_only:
            print("Check info for the last committed tick. After correcting the cause, "
                  "use resume with the remaining tick count.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
