"""Single-pass EXP-003 accounting over a read-only Store.

The first 10,000 ticks build the FIFO opening state. The next 10,000 are
the baseline. Every subsequent interval is a continuation of that same ledger.
No checkpoints are deserialized and no simulator or learner steps are taken.
"""

from collections import Counter, deque
from hashlib import sha256
import json
from random import Random

from .inventory_analysis import audit_tick
from .inventory_metrics import (
    EACH, HALF, MONEY, N, SLOT_IDS, SLOTS, WINDOW, Period, _late, _read_focus,
    check, fraction, sampled_ledger,
)

INTERVAL = HALF                 # 10,000 ticks
RESUME = N                      # 20,000 ticks
TARGET = 100_000
TOTAL_UNITS = EACH * SLOTS
EVENTS = frozenset({"drop", "trade", "post", "cancel", "reject", "dominance", "loss"})
A04 = 4


def agent(i):
    return f"A{i:02d}"


def cash_leaders(cash):
    top = max(cash)
    return [agent(i) for i in SLOT_IDS if cash[i] == top]


class Ledger:
    """Each unit carries (acquisition tick, purchase price or None for free)."""

    def __init__(self, store):
        self.cash = [MONEY // SLOTS] * SLOTS
        starting = store.config["supply"] == "starting"
        self.initial = TOTAL_UNITS if starting else 0
        self.issued = self.initial
        self.inventory = [deque([(0, None)] * (EACH if starting else 0)) for _ in SLOT_IDS]
        plan = store.meta["allocation"]
        schedule = plan["schedule"]
        encoded = json.dumps(schedule, separators=(",", ":")).encode("ascii")
        check(sha256(encoded).hexdigest() == plan["sha256"], "Schedule hash mismatch")
        check(Counter(i for _, i in schedule) == dict.fromkeys(SLOT_IDS, EACH),
              "Unexpected free allocations")
        if starting:
            check(schedule == [[0, i] for i in SLOT_IDS for _ in range(EACH)],
                  "Incorrect tick-zero allocation")
            self.drops = {}
        else:
            ticks = [t for t, _ in schedule]
            check(ticks == sorted(set(ticks)) and 1 <= min(ticks) <= max(ticks) <= INTERVAL,
                  "Invalid staggered schedule")
            self.drops = dict(schedule)

    def snapshot(self):
        state = sampled_ledger(self.cash, self.inventory)
        state["free_units_remaining"] = [sum(cost is None for _, cost in q) for q in self.inventory]
        state["carried_cost_cents"] = [sum(cost or 0 for _, cost in q) for q in self.inventory]
        return state

    def open_tick(self, record):
        t = record["tick"]
        recipient = self.drops.get(t)
        drops = [e["slot"] for e in record["events"] if e["type"] == "drop"]
        check(drops == ([] if recipient is None else [recipient]), "Off-schedule delivery", t)
        if recipient is not None:
            check(record["events"][0]["type"] == "drop", "Late delivery", t)
            self.inventory[recipient].append((t, None))
            self.issued += 1
        return _read_focus(record, self.cash, self.inventory, recipient)

    def settle(self, record, period):
        t = record["tick"]
        trades = 0
        for event in record["events"]:
            kind = event["type"]
            check(kind in EVENTS, f"Unexpected event {kind}", t)
            if kind == "drop":
                period.slots[event["slot"]].deliveries += 1
            if kind != "trade":
                continue
            i, j, price = event["buyer"], event["seller"], event["price"]
            check(i in SLOT_IDS and j in SLOT_IDS and i != j and self.inventory[j]
                  and type(price) is int and 0 < price <= self.cash[i], "Invalid trade", t)
            acquired, cost = self.inventory[j].popleft()
            check(event["holding"] == t - acquired, "FIFO age mismatch", t)
            self.inventory[i].append((t, price))
            self.cash[j] += price
            self.cash[i] -= price
            period.trade(i, j, price, cost)
            trades += 1
        check(sum(self.cash) == MONEY and len(record["balances"]) == SLOTS, "Cash imbalance", t)
        check(sum(map(len, self.inventory)) == self.issued == record["issued"]
              == TOTAL_UNITS - record["unissued"], "Units differ from issuance", t)
        check(record["drops"] == self.issued - self.initial, "Cumulative drops mismatch", t)
        if t >= INTERVAL:
            check(self.issued == TOTAL_UNITS, "Supply not complete", t)
        for i, balance in enumerate(record["balances"]):
            check((balance["cash"], balance["units"], balance["active"])
                  == (self.cash[i], len(self.inventory[i]), True), f"Balance mismatch {agent(i)}", t)
            for field in ("cash", "units"):
                check(0 <= balance["free_" + field] <= balance[field]
                      and balance["free_" + field] + balance["reserved_" + field] == balance[field],
                      f"Invalid {field} reserves {agent(i)}", t)
        return trades


def reconcile_slot(i, row, start, end, tick):
    """Bridge cash flows, the free-unit queue and unexpired cost basis."""
    def delta(field):
        return end[field][i] - start[field][i]

    check(delta("cash_cents") == row["net_cash_cents"], f"Cash change {agent(i)}", tick)
    check(delta("units") == row["deliveries"] + row["buys"] - row["sales"],
          f"Inventory change {agent(i)}", tick)
    check(delta("free_units_remaining") == row["deliveries"] - row["free_sales"],
          f"Free sales {agent(i)}", tick)
    check(delta("carried_cost_cents") == row["spent_cents"] - row["resale_cost_cents"],
          f"Unrealized cost {agent(i)}", tick)
    check(row["net_cash_cents"] == row["free_proceeds_cents"] + row["resale_margin_cents"]
          - delta("carried_cost_cents"), f"Resale bridge {agent(i)}", tick)


class Window:
    """Hold prices and spreads only for the current interval."""

    def __init__(self, start_tick, start):
        self.period = Period(start_tick)
        self.start = start
        self.trades = [0] * (INTERVAL // WINDOW)
        self.leaders = [0] * SLOTS
        self.cash_totals = [0] * SLOTS
        self.sole = [0] * SLOTS
        self.first_behind = None
        self.last_lead = None

    def close_tick(self, record, cash, focus, trades):
        t = record["tick"]
        self.trades[(t - self.period.first_tick) // WINDOW] += trades
        top = max(cash)
        for i in SLOT_IDS:
            self.cash_totals[i] += cash[i]
            if cash[i] == top:
                self.leaders[i] += 1
        if cash.count(top) == 1:
            self.sole[cash.index(top)] += 1
        if cash[A04] == top:
            self.last_lead = t
        elif self.first_behind is None:
            self.first_behind = t
        bid = max((o["price"] for o in record["book"] if o["side"] == "bid"), default=None)
        ask = min((o["price"] for o in record["book"] if o["side"] == "ask"), default=None)
        spread = ask - bid if ask is not None and bid is not None else None
        check(spread is None or spread > 0, "Crossed book", t)
        self.period.close_tick(t, focus, spread, trades > 0, cash)

    def report(self, tick, end):
        result = self.period.report(tick, end)
        check(sum(self.trades) == result["trades"] and result["ticks"] == INTERVAL,
              "Incomplete window", tick)
        cash = end["cash_cents"]
        result.update(
            mean_cash_ranking=[agent(i) for i in sorted(SLOT_IDS, key=self.cash_totals.__getitem__, reverse=True)],
            trades_by_1000=self.trades,
            late=_late([{"trades": n} for n in self.trades]),
            cash_leaders=cash_leaders(cash),
            a04_first_tick_behind=self.first_behind,
            a04_last_tick_in_lead=self.last_lead,
        )
        for i, row in enumerate(result["slots"]):
            reconcile_slot(i, row, self.start, end, tick)
            row.update(
                slot=i, agent=agent(i), cash_cents=cash[i], units=end["units"][i],
                mean_cash_share=self.cash_totals[i] / (MONEY * INTERVAL),
                free_units_remaining=end["free_units_remaining"][i],
                carried_cost_cents=end["carried_cost_cents"][i],
                cash_rank=1 + sum(c > cash[i] for c in cash),
                cash_gap_to_best_other_cents=cash[i] - max(cash[j] for j in SLOT_IDS if j != i),
                cash_lead_ticks=self.leaders[i], cash_sole_lead_ticks=self.sole[i],
                cash_lead_share=fraction(self.leaders[i], INTERVAL),
            )
        return result


def a04_continuation(windows):
    """Use only new ticks for persistence, giving ties credit in inclusive counts."""
    if not windows:
        return None
    rows = [w["slots"][A04] for w in windows]
    ticks = sum(w["ticks"] for w in windows)
    leads = sum(row["cash_lead_ticks"] for row in rows)
    return dict(
        ticks=ticks, cash_lead_ticks=leads, cash_lead_share=fraction(leads, ticks),
        cash_sole_lead_ticks=sum(row["cash_sole_lead_ticks"] for row in rows),
        first_tick_behind=next((w["a04_first_tick_behind"] for w in windows
                                if w["a04_first_tick_behind"] is not None), None),
        last_tick_in_lead=next((w["a04_last_tick_in_lead"] for w in reversed(windows)
                               if w["a04_last_tick_in_lead"] is not None), None),
        leading_window_ends=sum(row["cash_rank"] == 1 for row in rows),
        end_cash_rank=rows[-1]["cash_rank"], end_cash_cents=rows[-1]["cash_cents"],
        end_cash_gap_to_best_other_cents=rows[-1]["cash_gap_to_best_other_cents"],
    )


def analyze(store, *, end_tick=TARGET, wait_for_checkpoint=None, on_window=None):
    """Return serializable measurements. Pass end_tick=20000 to check the baseline alone.

    For a complete study the source must end at 100,000. Read-only callers may
    start a SQLite read transaction around the scan once the writer is closed.
    Monetary fields use cents, inventories are end-of-window quantities, and
    realized margin is booked when a previously purchased unit is resold.
    """
    check(store.config["supply"] in {"staggered", "starting"}
          and store.config["seed"] == 917 and store.config["rollout"] == 32,
          "Unexpected EXP-003 configuration")
    check(store.start == 0 and store.meta["origin"] is None, "Expected a full, parent-free history")
    check(RESUME <= end_tick <= TARGET and end_tick % INTERVAL == 0, "Unexpected history bounds")
    if wait_for_checkpoint is None:
        check(store.latest() >= end_tick and (end_tick < TARGET or store.latest() == TARGET),
              "Unexpected history bounds")

    def records():
        # Each range was committed in full before it was requested. Never hold
        # a read transaction while the independent writer advances.
        for last in range(INTERVAL, end_tick + 1, INTERVAL):
            if wait_for_checkpoint:
                wait_for_checkpoint(store, last)
            yield from store.compact_records(last - INTERVAL + 1, last)
    ledger = Ledger(store)
    snapshots = {"0": ledger.snapshot()}
    current = Window(1, snapshots["0"])
    windows = []
    matched = 0
    shuffles = sha256()
    rng = Random(f"market/1/{store.config['seed']}/shuffle")
    for t, record in zip(range(1, end_tick + 1), records(), strict=True):
        check(t == record["tick"], "Non-contiguous history", t)
        order = list(SLOT_IDS)
        rng.shuffle(order)
        check(record["shuffle"] == order, "Shuffle differs from seed", t)
        shuffles.update(bytes(order))
        check(record["auction"] is None and
              all(record[k] == 0 for k in ("sold", "attempts", "completed", "pending")),
              "Auction activity", t)
        audit_tick(store, record)
        focus = ledger.open_tick(record)
        trades = ledger.settle(record, current.period)
        matched += trades
        current.close_tick(record, ledger.cash, focus, trades)
        if t % INTERVAL == 0:
            end = snapshots[str(t)] = ledger.snapshot()
            row = current.report(t, end)
            if t == INTERVAL:
                opening = row
            else:
                windows.append(row)
                if on_window:
                    on_window(row)
            if t < end_tick:
                current = Window(t + 1, end)
    check(end_tick < TARGET or store.latest() == TARGET, "Unexpected final history length")
    return dict(
        supply=store.config["supply"], opening=opening, windows=windows, checkpoints=snapshots,
        a04_continuation=a04_continuation(windows[1:]),
        checks=dict(
            ticks_reconciled=end_tick, slot_ticks_checked=end_tick * SLOTS,
            fifo_ages_matched=matched, cash_and_units_matched=True,
            end_cash_cents=sum(ledger.cash), end_units=sum(map(len, ledger.inventory)),
            deliveries_matched=True, units_issued_after_20000=0, auction_free=True,
            shuffle_bytes_sha256=shuffles.hexdigest(), shuffles_matched_seed=True,
            optimizer_steps_per_slot=end_tick // store.config["rollout"],
            memory_ages_and_masks_checked=True, cost_basis_reconciled=True,
        ),
    )

def main():
    """Read committed records only, without loading serialized model state."""
    import argparse
    from pathlib import Path
    from observatory.storage import Store
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("name")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    with Store(args.root.resolve(), args.name) as store:
        store.db.execute("BEGIN")
        data = analyze(store)
    output = json.dumps(data, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as f:
        print(output, file=f)


if __name__ == "__main__":
    main()
