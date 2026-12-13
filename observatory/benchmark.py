"""Bounded, local calibration. No multi-seed research jobs."""

import gc
from pathlib import Path
import sys
import time

from .config import configuration
from .runtime import Monitor, environment
from .session import advance, initialize, replay
from .storage import Store, directory_size, now


def activity(store, start):
    # Real high-activity ticks: three or more secondary-book changes/trades.
    totals = dict(high=[0, 0], ordinary=[0, 0])
    norms, losses = [], []
    query = """SELECT t,length(body)+length(projection) FROM ticks JOIN pages USING(t)
               WHERE t>? ORDER BY t"""
    for tick, size in store.db.execute(query, (start,)):
        group = "high" if len(store.projection(tick)["secondary"]) >= 3 else "ordinary"
        totals[group][0] += 1
        totals[group][1] += size
        if tick % store.config["rollout"] == 0:
            agents = store.read(tick)["training"].get("agents", {})
            for row in agents.values():
                norms.append(row["grad_norm"])
                losses.append(row["critic"])
    result = {k: dict(ticks=n, bytes_per_tick=size / n if n else None)
              for k, (n, size) in totals.items()}
    if norms:
        result.update(mean_grad_norm=sum(norms) / len(norms), mean_critic_loss=sum(losses) / len(losses),
                      clipped_fraction=sum(x > 1 for x in norms) / len(norms))
    return result


def measure(store, ticks, deadline):
    before = store.sizes()
    with Monitor(store.config["device"]) as monitor:
        result = advance(store, ticks, deadline=deadline)
    sizes = result["sizes"]
    elapsed = monitor.seconds
    log_bytes = sizes["tick_bytes"] - before["tick_bytes"]
    growth = sizes["directory_bytes"] - before["directory_bytes"]
    result.update(monitor.result, parameters_per_agent=store.meta["parameters_per_agent"],
                  ticks_per_second=result["ticks"] / elapsed, updates_per_second=result["updates"] / elapsed,
                  directory_growth=growth, payload_bytes_per_second=log_bytes / elapsed,
                  growth_per_second=growth / elapsed, activity=activity(store, result["start"]))
    print(f"{store.name}  {result['ticks']} ticks  {result['ticks_per_second']:.2f} ticks/s  "
          f"{growth:,} bytes added", file=sys.stderr, flush=True)
    return result


def calibrate(root, prefix, ticks, pilot, limits):
    import torch
    if ticks > 2048:
        raise ValueError("Calibration comparison is limited to 2048 ticks per case")
    started = time.perf_counter()
    deadline = started + 570
    report = dict(started=now(), environment=environment(root), cases=[],
                  installed_bytes=directory_size(Path(sys.prefix)), root_before=directory_size(root))
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
        for hidden in (128, 192):
            if time.perf_counter() > deadline - 30:
                break
            name = f"{prefix}-{device}-{hidden}"
            config = configuration(device=device, hidden=hidden, **limits)
            initialize(root, name, config)
            with Store(root, name, writable=True) as store:
                warmup = advance(store, 64, deadline=deadline)
                if warmup["ticks"] < 64:
                    report["stopped"] = warmup
                    return report
                case = measure(store, ticks, deadline)
                report["cases"].append(case)
                if case["ticks"] < ticks:
                    return report
                if time.perf_counter() < deadline - 15:
                    case["verification"] = replay(store, start=0, end=min(store.latest(), 384))
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    compact = [case for case in report["cases"] if case["name"].endswith("-128")]
    if pilot and compact and time.perf_counter() < deadline - 15:
        fastest = max(compact, key=lambda case: case["ticks_per_second"])
        device = fastest["name"].split("-")[-2]
        name = prefix + "-pilot"
        initialize(root, name, configuration(device=device, hidden=128, **limits))
        with Store(root, name, writable=True) as store:
            report["pilot_device"] = device
            report["pilot"] = measure(store, pilot, deadline)
            duration = report["pilot"]["seconds"]
            if time.perf_counter() + duration * 1.6 + 15 < deadline:
                report["pilot"]["verification"] = replay(store)
    report["root_after"] = directory_size(root)
    report["total_seconds"] = time.perf_counter() - started
    return report
