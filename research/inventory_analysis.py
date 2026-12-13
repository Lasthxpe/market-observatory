"""Recompute the seed-917 inventory comparison using only the two completed histories."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from observatory.analysis import summarize
from observatory.dashboard import Replay
from observatory.inventory import ARMS, TARGET, arm, settings
from observatory.storage import Store, data_root
from .inventory_metrics import check, compare, markdown, measure


PRIVATE = {"tick", "cash", "units", "reserved_cash", "reserved_units", "free_units",
           "free_cash", "notices", "orders"}
ORDER = {"order", "side", "price", "tick", "quantity"}
PUBLIC = {"cancel": {"type", "order"}, "post": {"type", *ORDER},
          "trade": {"type", "order", "resting", "side", "price"}}
VIEWS = {"secondary": {"last"}, "secondary_history": {"as_of", "start"}, "wait": set()}


def audit_tick(store, rec):
    """Check the compact archive, policy inputs, learning clock and reward protocol."""
    t = rec["tick"]
    page = store.projection(t)
    check(page["auction"] == [], "Auction page", t)
    check(all(set(row) == PUBLIC[row["type"]] for row in page["secondary"]),
          "Nonanonymous public event", t)
    check(all(set(row) == ORDER for row in rec["shared_book"] or ()), "Nonanonymous live book", t)
    check(rec["rewards"] == {i: v["cash"] / 1_000_000 for i, v in enumerate(rec["balances"])},
          "Reward diverged from cash share", t)
    due = [t - age for age in (1, 8, 64, 512) if t > age]
    for agent in rec["agents"].values():
        own = agent["private"]
        check(set(own) == PRIVATE and all(set(o) == ORDER for o in own["orders"]),
              "Unrecognized private fields", t)
        check(all(n["type"] in {"drop", "post", "cancel", "fill", "reject"}
                  and not n.keys() & {"buyer", "seller", "owner", "slot", "schedule", "entitlement"}
                  for n in own["notices"]), "Nonanonymous notice", t)
        focus = agent["decision"]["focus"]
        check(set(agent["view"]) == VIEWS[focus] and agent["retrieved"] == due,
              "Unexpected view or memory", t)
        if focus == "secondary_history":
            check(agent["view"]["as_of"] == t - 1, "Archive has future data", t)
        if t == 1 and focus == "secondary":
            masks = [h["mask"] for h in agent["trace"]["heads"] if h["name"] == "action"]
            check(masks == [[0, 1, 2] if own["free_units"] else [0, 1]], "Opening sell mask", t)
    training = rec["training"]
    check(bool(training) == (t % 32 == 0), "Update cadence", t)
    if training:
        check(training["start"] == t - 31 and training["end"] == t, "Update window", t)
        check(len(training["agents"]) == 10 and
              all(s["step"] == t // 32 for s in training["agents"].values()),
              "Unexpected optimizer step", t)


def audit_pair(a, b):
    rng = Random("market/1/917/shuffle")
    dig = sha256()
    counts = [Counter(), Counter()]
    for t, pair in enumerate(zip(a.compact_records(1), b.compact_records(1), strict=True), 1):
        order = list(range(10))
        rng.shuffle(order)
        check(pair[0]["shuffle"] == pair[1]["shuffle"] == order, "Execution shuffle mismatch", t)
        dig.update(bytes(order))
        for store, rec, counter in zip((a, b), pair, counts, strict=True):
            audit_tick(store, rec)
            counter.update(e["type"] for e in rec["events"])
    check(t == TARGET, "Pair incomplete")
    return dict(shuffle_ticks_compared_directly=t, matches_independent_rng=True,
                shuffle_bytes_sha256=dig.hexdigest(), events=dict(zip(ARMS, counts, strict=True)),
                privacy_and_memory_slot_ticks_per_arm=10*t, rewards_per_arm=10*t,
                optimizer_steps_per_slot=t//32, auction_public_events=0)


def crosscheck(store, arm_data):
    """Reconcile independent measurements against the existing summary and playback code."""
    report = summarize(store)
    summary, full = report["market"], arm_data["full"]
    for key, metric in (("turnover", "turnover_cents"), ("volume", "trades"),
                        ("two_sided_ticks", "two_sided_ticks"), ("drops", "deliveries")):
        check(summary[key] == full[metric], f"Summary mismatch in {key}")
    check(summary["cash"] == 1_000_000 and summary["issued"] == 1000, "Summary balance")
    check(summary["opening_units"] == arm_data["allocation"]["initial_units"], "Summary opening")
    check(summary["auction_sales"] == summary["auction_payments"] == summary["rebates"] == 0,
          "Summary auction events")
    ticks = [1, 10_000, 10_001, 20_000]
    dashboard = Replay(store)
    check(dashboard.info()["latest"] == TARGET, "Playback endpoint")
    for t in ticks:
        result = dashboard.seek(t)
        check(result["source"] == store.name and result["frames"][-1]["tick"] == t,
              "Playback seek", t)
        if t in (10_000, 20_000):
            row = arm_data["checkpoints"][str(t)]
            frame = result["frames"][-1]
            check(row["cash_cents"] == frame["cash"] and row["units"] == frame["units"],
                  "Playback ledger", t)
        json.dumps(result, allow_nan=False)
    return dict(standard_summary_matched=True, dashboard_seeks=ticks)


def analyze(base):
    with Store(*arm(base, "A")) as a, Store(*arm(base, "B")) as b:
        for k, store in zip(ARMS, (a, b), strict=True):
            store.db.execute("BEGIN")
            check(store.latest() == TARGET and TARGET in store.snapshots(), "Incomplete pair")
            check(store.config == settings(k) and store.parent is None, "Unexpected configuration")
            plan = store.meta["allocation"]
            canonical = json.dumps(plan["schedule"], separators=(",", ":")).encode("ascii")
            check(sha256(canonical).hexdigest() == plan["sha256"], "Plan hash")
            check(plan == json.loads((store.path.parent / "schedule.json").read_text()), "Plan file")
        print("Checking paired execution and observation records", flush=True)
        audit = audit_pair(a, b)
        arms = {}
        for k, store in zip(ARMS, (a, b), strict=True):
            print("Measuring", store.name, flush=True)
            row = arms[k] = measure(store)
            check(row["checks"]["shuffle_bytes_sha256"] == audit["shuffle_bytes_sha256"],
                  "Shuffle hashing mismatch")
            row["checks"].update(crosscheck(store, row))
            row["checks"]["chain_sha256"] = store.chain(TARGET).hex()
            row["allocation"]["sha256"] = store.meta["allocation"]["sha256"]
    return dict(arms=arms, comparison=compare(arms["A"], arms["B"]), paired_audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, default=data_root() / "inventory-917")
    parser.add_argument("--out", type=Path, required=True, help="New directory for tables and JSON")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = analyze(args.pair.resolve())
    tables = markdown(result["arms"]["A"], result["arms"]["B"], result["comparison"])
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "metrics.json").write_text(payload + "\n", encoding="utf-8")
    (args.out / "tables.md").write_text(tables + "\n", encoding="utf-8")
    print("Wrote metrics and tables in", args.out)


if __name__ == "__main__":
    main()
