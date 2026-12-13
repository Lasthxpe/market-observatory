"""Research-only, single-pass measurements for the 20,000 tick inventory pair.

Call measure on both read-only Store instances, then compare and markdown.
No checkpoint deserialization, random draws or simulator steps.
"""

from collections import deque
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from heapq import nlargest
from statistics import correlation, median

N = 20_000
HALF = 10_000
WINDOW = 1_000
SLOTS = 10
EACH = 100
MONEY = 1_000_000
SLOT_IDS = range(SLOTS)
FOCUS_KEYS = {"wait": "wait", "secondary": "book", "secondary_history": "history"}


def check(condition, message, tick=None):
    if not condition:
        raise ValueError(message + (f" at tick {tick}" if tick is not None else ""))


def fraction(num, den):
    return round(num / den, 9) if den else None


def center(values):
    return median(values) if values else None


def hhi(cash):
    return sum(c * c for c in cash) / MONEY**2


def sampled_ledger(cash, inventory):
    check(sum(cash) == MONEY, "Cash is not conserved")
    return {
        "cash_cents": cash.copy(),
        "units": [len(q) for q in inventory],
        "cash_hhi": hhi(cash),
        "top_cash_share": max(cash) / MONEY,
        "top_four_cash_share": sum(sorted(cash)[-4:]) / MONEY,
        "cash_range_cents": max(cash) - min(cash),
    }


@dataclass
class Flow:
    wait: int = 0
    action_wait: int = 0
    book: int = 0
    history: int = 0
    deliveries: int = 0
    buys: int = 0
    spent_cents: int = 0
    sales: int = 0
    received_cents: int = 0
    free_sales: int = 0
    free_proceeds_cents: int = 0
    purchased_sales: int = 0
    resale_proceeds_cents: int = 0
    resale_cost_cents: int = 0

    def sell(self, value, cost):
        self.sales += 1
        self.received_cents += value
        if cost is None:
            self.free_sales += 1
            self.free_proceeds_cents += value
        else:
            self.purchased_sales += 1
            self.resale_proceeds_cents += value
            self.resale_cost_cents += cost

    def report(self, ticks):
        check(self.wait + self.book + self.history == ticks, "Unexpected attention count")
        check(self.free_sales + self.purchased_sales == self.sales, "FIFO count mismatch")
        check(self.free_proceeds_cents + self.resale_proceeds_cents == self.received_cents,
              "FIFO proceeds mismatch")
        return dict(
            **asdict(self),
            fills=self.buys + self.sales,
            net_cash_cents=self.received_cents - self.spent_cents,
            resale_margin_cents=self.resale_proceeds_cents - self.resale_cost_cents,
            wait_rate=fraction(self.wait, ticks),
            action_wait_rate=fraction(self.action_wait, ticks),
            book_rate=fraction(self.book, ticks),
            history_rate=fraction(self.history, ticks),
        )


@dataclass
class Period:
    first_tick: int
    prices: list = field(default_factory=list)
    spreads: list = field(default_factory=list)
    slots: list = field(default_factory=lambda: [Flow() for _ in SLOT_IDS])
    trading_ticks: int = 0
    cash_square_sum: int = 0
    top_cash_sum: int = 0
    first_trade: int | None = None
    last_trade: int | None = None

    def close_tick(self, tick, focus, spread, traded, cash):
        self.cash_square_sum += sum(c * c for c in cash)
        self.top_cash_sum += max(cash)
        if traded:
            self.trading_ticks += 1
            self.first_trade = self.first_trade or tick
            self.last_trade = tick
        if spread is not None:
            self.spreads.append(spread)
        for row, (name, waits) in zip(self.slots, focus, strict=True):
            row.action_wait += int(waits)
            setattr(row, name, getattr(row, name) + 1)

    def trade(self, buyer, seller, price, cost):
        self.prices.append(price)
        self.slots[buyer].buys += 1
        self.slots[buyer].spent_cents += price
        self.slots[seller].sell(price, cost)

    def report(self, tick, ledger, *, compact=False):
        ticks = tick + 1 - self.first_tick
        rows = [s.report(ticks) for s in self.slots]
        trades, turnover = len(self.prices), sum(self.prices)
        tail_count = (trades + 99) // 100
        tail_cents = sum(nlargest(tail_count, self.prices))
        check(sum(s.buys for s in self.slots) == trades == sum(s.sales for s in self.slots),
              "Trade totals differ", tick)
        check(sum(s.spent_cents for s in self.slots) == turnover == sum(s.received_cents for s in self.slots),
              "Cash flow imbalance", tick)
        spread_count = len(self.spreads)
        result = dict(
            first_tick=self.first_tick, last_tick=tick, ticks=ticks,
            trades=trades, trading_ticks=self.trading_ticks, turnover_cents=turnover,
            first_trade_tick=self.first_trade, last_trade_tick=self.last_trade,
            median_price_cents=center(self.prices),
            highest_price_cents=max(self.prices, default=None),
            top_percent_count=tail_count, top_percent_turnover_cents=tail_cents,
            top_percent_turnover_share=fraction(tail_cents, turnover),
            two_sided_ticks=spread_count, two_sided_rate=fraction(spread_count, ticks),
            mean_spread_cents=fraction(sum(self.spreads), spread_count),
            median_spread_cents=center(self.spreads),
            end_cash_hhi=ledger["cash_hhi"], end_top_cash_share=ledger["top_cash_share"],
            mean_cash_hhi=fraction(self.cash_square_sum, ticks * MONEY**2),
            mean_top_cash_share=fraction(self.top_cash_sum, ticks * MONEY),
            attention_denominator=ticks * SLOTS,
        )
        for item in ("wait", "book", "history", "action_wait", "deliveries", "free_sales", "free_proceeds_cents",
                     "purchased_sales", "resale_proceeds_cents", "resale_cost_cents", "resale_margin_cents"):
            result[item] = sum(row[item] for row in rows)
        for item in ("wait", "book", "history", "action_wait"):
            result[item + "_rate"] = fraction(result[item], result["attention_denominator"])
        if compact:
            result["cash_cents"] = ledger["cash_cents"]
            result["units"] = ledger["units"]
            result["buys"] = [s.buys for s in self.slots]
            result["sales"] = [s.sales for s in self.slots]
        else:
            result["slots"] = rows
        return result


def _late(windows):
    """Compare the last 1,000 ticks to the preceding nine equal-length windows."""
    check(len(windows) == 9 + 1, "Incomplete phase")
    early, late = sum(w["trades"] for w in windows[:-1]), windows[-1]["trades"]
    return {
        "first_1000_trades": windows[0]["trades"],
        "preceding_9000_trades": early,
        "preceding_mean_per_1000": round(early / 9, 6),
        "last_1000_trades": late,
        "relative_change": fraction(9 * late - early, early),
        "at_least_20pct_fewer": 45 * late <= 4 * early if early else None,
    }


def _read_focus(record, cash, inventory, recipient):
    t = record["tick"]
    requested = []
    valid = [0, 4] if t == 1 else [0, 2, 4]
    check(set(record["agents"]) == set(SLOT_IDS), "Unexpected slot set", t)
    for i in SLOT_IDS:
        row = record["agents"][i]
        private = row["private"]
        check((private["cash"], private["units"]) == (cash[i], len(inventory[i])),
              f"Opening ledger differs for slot {i}", t)
        check(sum(n["type"] == "drop" for n in private["notices"]) == int(i == recipient),
              f"Private delivery receipt differs for slot {i}", t)
        check("auction" not in private and "auction" not in row["view"], "Auction view", t)
        decision = row["decision"]
        check(decision["focus"] in FOCUS_KEYS and decision["action"] != "raise", "Auction action", t)
        check(row["attention_cost"] == 1, "Changed attention cost", t)
        heads = row["trace"]["heads"]
        check(heads[0]["name"] == "focus" and heads[0]["mask"] == valid, "Unexpected focus mask", t)
        check(all(h["name"] != "action" or 4 not in h["mask"] for h in heads), "Raise available", t)
        requested.append((FOCUS_KEYS[decision["focus"]], decision["action"] == "wait"))
    return requested


def measure(store):
    """Aggregate one arm directly from compact records, reconstructing each slot's FIFO ledger."""
    mode = store.config["supply"]
    check(mode in ("staggered", "starting"), "Unexpected supply mode")
    check(store.latest() == N and store.start == 0 and not store.meta.get("origin"), "Wrong run bounds")
    opening_qty = EACH if mode == "starting" else 0
    cash = [MONEY // SLOTS] * SLOTS
    inventory = [deque([(0, None)] * opening_qty) for _ in SLOT_IDS]
    arrivals = [[0] * opening_qty for _ in SLOT_IDS]
    ledgers = {"0": sampled_ledger(cash, inventory)}
    phases, windows = [], []
    issued = SLOTS * opening_qty
    deliveries = [[0, i] for i in SLOT_IDS for _ in range(opening_qty)]
    shuffles = sha256()
    full, phase, window = Period(1), Period(1), Period(1)
    for t, rec in zip(range(1, N + 1), store.compact_records(1, N), strict=True):
        check(rec["tick"] == t, "Wrong record", t)
        check(sorted(rec["shuffle"]) == list(SLOT_IDS), "Invalid execution permutation", t)
        shuffles.update(bytes(rec["shuffle"]))
        check(not any(rec.get(k) for k in ("auction", "sold", "attempts", "completed", "pending")),
              "Auction activity", t)
        periods = (full, phase, window)
        delivered = [e["slot"] for e in rec["events"] if e["type"] == "drop"]
        recipient = None
        if delivered:
            check(len(delivered) == 1 and mode == "staggered" and t <= HALF, "Invalid delivery", t)
            recipient = delivered[0]
            check(recipient in SLOT_IDS and len(arrivals[recipient]) < EACH, "Excess entitlement", t)
            inventory[recipient].append((t, None))
            arrivals[recipient].append(t)
            deliveries.append([t, recipient])
            issued += 1
            for stats in periods:
                stats.slots[recipient].deliveries += 1
        choices = _read_focus(rec, cash, inventory, recipient)
        traded = False
        for e in rec["events"]:
            kind = e["type"]
            check(kind in {"drop", "trade", "post", "reject", "cancel", "dominance", "loss"},
                  f"Unexpected event {kind}", t)
            if kind != "trade":
                continue
            traded = True
            i, j, price = e["buyer"], e["seller"], e["price"]
            check(i != j and type(price) is int and 0 < price <= cash[i] and inventory[j],
                  "Invalid fill", t)
            acquired, cost = inventory[j].popleft()
            check(t - acquired == e["holding"], "FIFO age mismatch", t)
            inventory[i].append((t, price))
            cash[i] -= price
            cash[j] += price
            for stats in periods:
                stats.trade(i, j, price, cost)
        check(sum(cash) == MONEY and len(rec["balances"]) == SLOTS, "Cash imbalance", t)
        check(rec["drops"] == issued - SLOTS * opening_qty, "Drop count differs", t)
        check(sum(map(len, inventory)) == issued == rec["issued"] == EACH * SLOTS - rec["unissued"],
              "Stock imbalance", t)
        for i, balance in enumerate(rec["balances"]):
            check((balance["cash"], balance["units"]) == (cash[i], len(inventory[i])),
                  f"Closing ledger differs for slot {i}", t)
        bid = max((o["price"] for o in rec["book"] if o["side"] == "bid"), default=None)
        ask = min((o["price"] for o in rec["book"] if o["side"] == "ask"), default=None)
        spread = ask - bid if bid is not None and ask is not None else None
        check(spread is None or spread > 0, "Crossed book", t)
        for stats in periods:
            stats.close_tick(t, choices, spread, traded, cash)
        if t % WINDOW == 0:
            ledger = sampled_ledger(cash, inventory)
            windows.append(window.report(t, ledger, compact=True))
            window = Period(t + 1)
            if t % HALF == 0:
                ledgers[str(t)] = ledger
                result = phase.report(t, ledger)
                result["late"] = _late(windows[-10:])
                phases.append(result)
                phase = Period(t + 1)
    check(all(len(a) == EACH for a in arrivals) and issued == 1000, "Entitlements incomplete")
    check(store.meta["allocation"]["schedule"] == deliveries, "Recorded allocation differs from the saved plan")
    allocation = dict(
        total_units=issued, initial_units=SLOTS * opening_qty,
        first_delivery=min(a[0] for a in arrivals), last_delivery=max(a[-1] for a in arrivals),
        slots=[dict(
            units=len(row), first_delivery=row[0], last_delivery=row[-1],
            delivered_by_1000=sum(t <= WINDOW for t in row),
            exposure_unit_ticks_1000=sum(max(0, WINDOW + 1 - max(t, 1)) for t in row),
        ) for row in arrivals],
    )
    totals = full.report(N, ledgers[str(N)])
    for i, flow in enumerate(totals["slots"]):
        check(EACH + flow["buys"] - flow["sales"] == len(inventory[i]),
              f"Entitlement ledger mismatch for slot {i}")
        check(MONEY // SLOTS + flow["net_cash_cents"] == cash[i], f"Net cash mismatch for slot {i}")
        check(flow["free_sales"] + sum(c is None for _, c in inventory[i]) == EACH,
              f"Free FIFO mismatch for slot {i}")
        check(flow["resale_cost_cents"] + sum(c or 0 for _, c in inventory[i]) == flow["spent_cents"],
              f"Purchase cost mismatch for slot {i}")
    return dict(
        allocation=allocation, checkpoints=ledgers, phases=phases, full=totals, windows=windows,
        checks=dict(ticks_reconciled=N, slot_ticks_checked=SLOTS * N,
                    fifo_ages_matched=totals["trades"], shuffle_bytes_sha256=shuffles.hexdigest(),
                    deliveries_matched=True, cash_and_units_matched=True, auction_free=True),
    )


def rank(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return round(correlation(x, y, method="ranked"), 6)


def _timing(arm):
    allocation = arm["allocation"]["slots"]
    first = arm["windows"][0]
    middle = arm["checkpoints"]["10000"]
    last = arm["checkpoints"]["20000"]
    early_fills = [s + b for s, b in zip(first["sales"], first["buys"], strict=True)]
    outcomes = {
        "cash_1000": first["cash_cents"],
        "sales_1_1000": first["sales"],
        "fills_1_1000": early_fills,
        "cash_10000": middle["cash_cents"],
        "cash_20000": last["cash_cents"],
    }
    for phase in arm["phases"]:
        for name in ("sales", "fills", "net_cash_cents"):
            outcomes[f"{name}_{phase['first_tick']}_{phase['last_tick']}"] = [
                s[name] for s in phase["slots"]
            ]
    scores = {
        "exposure": [s["exposure_unit_ticks_1000"] for s in allocation],
        "earlier_first": [-s["first_delivery"] for s in allocation],
        "delivered_by_1000": [s["delivered_by_1000"] for s in allocation],
    }
    return dict(
        supply_rank={
            score: {name: rank(x, y) for name, y in outcomes.items()} for score, x in scores.items()
        },
        persistence_rank={
            "cash_1000_to_10000": rank(first["cash_cents"], middle["cash_cents"]),
            "cash_1000_to_20000": rank(first["cash_cents"], last["cash_cents"]),
            "cash_10000_to_20000": rank(middle["cash_cents"], last["cash_cents"]),
            "sales_1_1000_vs_10001_20000": rank(first["sales"], outcomes["sales_10001_20000"]),
            "fills_1_1000_vs_10001_20000": rank(early_fills, outcomes["fills_10001_20000"]),
        },
        early_cash_range_cents=max(first["cash_cents"]) - min(first["cash_cents"]),
        early_cash_hhi=first["end_cash_hhi"],
        early_sales_range=max(first["sales"]) - min(first["sales"]),
        early_fills_range=max(early_fills) - min(early_fills),
    )


def _difference(a, b):
    check(a["first_tick"] == b["first_tick"] and a["last_tick"] == b["last_tick"], "Unpaired periods")
    fields = ("trades", "turnover_cents", "median_price_cents", "two_sided_ticks", "two_sided_rate",
              "mean_spread_cents", "median_spread_cents", "end_cash_hhi", "end_top_cash_share",
              "mean_cash_hhi", "mean_top_cash_share",
              "wait_rate", "action_wait_rate", "book_rate", "history_rate", "free_sales",
              "purchased_sales", "resale_margin_cents")
    return {
        k: (round(a[k] - b[k], 12) if a[k] is not None and b[k] is not None else None)
        for k in fields
    }


def compare(a, b):
    """Descriptive contrasts. B's constant allocation timing has no definable rank association."""
    check(a["allocation"]["initial_units"] == 0 and b["allocation"]["initial_units"] == 1000,
          "Wrong arm order")
    check(a["checks"]["shuffle_bytes_sha256"] == b["checks"]["shuffle_bytes_sha256"],
          "Execution permutations differ")
    return dict(
        matching_shuffles=True,
        a_minus_b=dict(
            full=_difference(a["full"], b["full"]),
            phases=[_difference(pa, pb) for pa, pb in zip(a["phases"], b["phases"], strict=True)],
        ),
        timing={"A": _timing(a), "B": _timing(b)},
        methods=dict(
            units="Cash and prices in cents. One unit per trade. Slot arrays run from 0 to 9.",
            periods="Inclusive endpoints. Balances include reserves. Tick zero precedes play.",
            allocation="Includes free opening stock. Period deliveries count in-play drops only.",
            prices="Median of executions. A missing sample or a zero denominator gives null.",
            tail="Highest-priced 1% of trades by count (rounded up), selected separately per period.",
            quotes="Tick-end best ask less best bid, conditional on simultaneous quotes. "
                   "Frequency uses every tick as its denominator.",
            late="Trade count in final 1000 ticks vs prior 9000 ticks normalized to 1000 ticks. "
                 "Flag at least 20% lower if baseline is positive. Descriptive threshold.",
            hhi="Sum of squared cash shares across ten slots. Equal shares give 0.1. "
                "Means average the tick-end statistic over every tick in the period.",
            attention="wait, book and history count mutually exclusive focus choices per slot-tick. "
                      "action_wait counts wait actions, including those after requesting a view.",
            fifo="Per-slot FIFO by acquisition tick then event order, with in-play grants first. "
                 "Purchased resale margin = proceeds on those sales minus matched purchase cost. "
                 "Opening and granted stock have no purchase cost. No unsold stock valuation.",
            timing="Exposure counts cumulative free units delivered by each tick, summed over "
                   "ticks 1-1000, irrespective of later trading. Earlier first = negative delivery tick. "
                   "Fills = buys + sales. Spearman correlations use ten interacting slots, "
                   "average ranks for ties and null for constant series. One paired seed.",
            shuffle_bytes_sha256="Concatenate ten single-byte slot IDs in execution order for each "
                                 "tick 1 to 20000 and hash once.",
        ),
    )


def _usd(cents):
    if cents is None:
        return "—"
    return f"{cents / 100:,.2f}" if cents == int(cents) else f"{cents / 100:,.3f}"


def _pct(value):
    return "—" if value is None else f"{value:.1%}"


def _rho(value):
    return "—" if value is None else f"{value:+.2f}"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        check(len(row) == len(header), "Table dimensions differ")
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def markdown(a, b, comparison):
    """Markdown sections for insertion in the paired report."""
    arms = [("A", a), ("B", b)]
    phases = [(label, arm["phases"][i]) for i in range(2) for label, arm in arms]
    periods = phases + [(label, arm["full"]) for label, arm in arms]
    timing = comparison["timing"]

    def period(p):
        return f'{p["first_tick"]:,}–{p["last_tick"]:,}'

    def quotes(p):
        return f'{p["two_sided_ticks"]:,}/{p["ticks"]:,} ({_pct(p["two_sided_rate"])})'

    def account(arm, i, t):
        ledger = arm["checkpoints"][str(t)]
        return f'{_usd(ledger["cash_cents"][i])} / {ledger["units"][i]}'

    def activity(arm, i):
        w = arm["windows"][0]
        return f'{_usd(w["cash_cents"][i])} / {w["sales"][i]} / {w["sales"][i] + w["buys"][i]}'

    def concentration(label, arm, t):
        if t == WINDOW:
            w = arm["windows"][0]
            stats = (w["end_cash_hhi"], w["end_top_cash_share"], timing[label]["early_cash_range_cents"])
        else:
            lgr = arm["checkpoints"][str(t)]
            stats = (lgr["cash_hhi"], lgr["top_cash_share"], lgr["cash_range_cents"])
        return (f'{t:,}', label, f'{stats[0]:.5f}', _pct(stats[1]), _usd(stats[2]))

    def late_row(label, p):
        d = p["late"]
        flag = {True: "Yes", False: "No", None: "—"}[d["at_least_20pct_fewer"]]
        return (label, period(p), d["first_1000_trades"], d["preceding_9000_trades"],
                f'{d["preceding_mean_per_1000"]:.1f}', d["last_1000_trades"],
                _pct(d["relative_change"]), flag)

    parts = [
        "## Market activity",
        "Each trade moves one unit. Turnover counts its price once. Prices and turnover are in USD. "
        "The spread is the best ask less the best bid at tick end, measured only on two-sided ticks. "
        "A dash means the statistic is undefined, including a median with no executions.",
        _table(("Arm", "Ticks", "Trades", "Ticks with trades", "Turnover", "Median price",
                "Two-sided ticks", "Mean spread", "Median spread"),
               [(label, period(p), f'{p["trades"]:,}', f'{p["trading_ticks"]:,}/{p["ticks"]:,}',
                 _usd(p["turnover_cents"]), _usd(p["median_price_cents"]), quotes(p),
                 _usd(p["mean_spread_cents"]), _usd(p["median_spread_cents"])) for label, p in periods]),
        "### Did trading slow late in each phase?",
        "The flag marks at least 20% fewer trades in the last 1,000 ticks than the mean per 1,000 "
        "over the preceding 9,000 ticks in that phase. This is a descriptive cutoff. The first "
        "1,000 ticks are also shown. The JSON gives all 20 windows per arm.",
        _table(("Arm", "Ticks", "First 1k", "First 9k", "Mean per 1k in first 9k", "Last 1k", "Change", "Flag"),
               [late_row(label, p) for label, p in phases]),
        "## Free supply and balances",
        f'A began empty. It delivered 100 free units to each slot from tick {a["allocation"]["first_delivery"]:,} '
        f'through {a["allocation"]["last_delivery"]:,}. B gave each slot 100 free units at tick zero. '
        "Each ledger cell shows **cash in USD / units held**, including reserves. Both arms began "
        "with USD 1,000 per slot.",
        _table(("Slot", "A opening", "B opening", "A 10,000", "B 10,000", "A 20,000", "B 20,000"),
               [(i, *(account(arm, i, t) for t in (0, HALF, N) for _, arm in arms)) for i in SLOT_IDS]),
        "Cash HHI is the sum of squared shares of the USD 10,000 cash total. Ten equal balances yield "
        "0.1 and a single holder yields 1. The range is the largest balance less the smallest.",
        _table(("Tick", "Arm", "Cash HHI", "Largest share", "Cash range (USD)"),
               [concentration(label, arm, t) for t in (0, WINDOW, HALF, N) for label, arm in arms]),
        "To check how representative those snapshots are, the next table averages the HHI and "
        "the largest slot’s share at each tick end. The leading slot can change.",
        _table(("Arm", "Ticks", "Mean HHI", "Mean largest share", "Final HHI", "Final largest share"),
               [(label, period(p), f'{p["mean_cash_hhi"]:.5f}', _pct(p["mean_top_cash_share"]),
                 f'{p["end_cash_hhi"]:.5f}', _pct(p["end_top_cash_share"])) for label, p in periods]),
        "## Actions and attention",
        "Each slot chooses one focus per tick. Live book and secondary history together measure "
        "requested market attention. A wait action can follow a market observation. "
        "The action column therefore overlaps the three focus columns.",
        _table(("Arm", "Ticks", "Slot-ticks", "Wait action", "Wait focus", "Live book", "History"),
               [(label, period(p), f'{p["attention_denominator"]:,}', _pct(p["action_wait_rate"]),
                 _pct(p["wait_rate"]), _pct(p["book_rate"]), _pct(p["history_rate"])) for label, p in periods]),
        "### Activity by slot over 20,000 ticks",
        "Buys and sales count executions, including fills on resting orders. Net cash is sales "
        "receipts less purchases in USD. Each percentage uses 20,000 decisions. The JSON also "
        "gives each slot’s activity by phase.",
        _table(("Arm", "Slot", "Buys", "Sales", "Free sales", "Resales", "Net cash", "Wait action",
                "Wait focus", "Live book", "History"),
               [(label, i, f'{s["buys"]:,}', f'{s["sales"]:,}', s["free_sales"], s["purchased_sales"],
                 _usd(s["net_cash_cents"]), _pct(s["action_wait_rate"]), _pct(s["wait_rate"]),
                 _pct(s["book_rate"]), _pct(s["history_rate"]))
                for label, arm in arms for i, s in enumerate(arm["full"]["slots"])]),
        "### Source of sold units",
        "First in, first out (FIFO) assigns each sale to the seller’s oldest unit. Grants precede "
        "trades within a tick. Purchases follow execution order. The reconstructed age matched "
        "every recorded holding time. Resale margin deducts matched purchase cost from resale "
        "receipts only. Free-unit proceeds are separate. Net cash also includes purchases still "
        "held at the boundary, where no valuation or liquidation is applied. Amounts in USD.",
        _table(("Arm", "Ticks", "Free sales", "Free proceeds", "Resales", "Resale proceeds",
                "Matched cost", "Resale margin"),
               [(label, period(p), p["free_sales"], _usd(p["free_proceeds_cents"]), p["purchased_sales"],
                 _usd(p["resale_proceeds_cents"]), _usd(p["resale_cost_cents"]), _usd(p["resale_margin_cents"]))
                for label, p in periods]),
        "## Early delivery and persistence",
        "Early means ticks 1–1,000. Exposure sums each slot’s cumulative free deliveries on each "
        "of those ticks, even if sold. An earlier delivery contributes more unit-ticks. In B every "
        "slot has 100,000 unit-ticks. The final two columns give **cash at 1,000 in USD / sales / "
        "fills**. Fills include both buys and sales.",
        _table(("Slot", "A first drop", "A last drop", "A drops by 1,000", "A unit-ticks",
                "A cash / sales / fills", "B cash / sales / fills"),
               [(i, s["first_delivery"], s["last_delivery"], s["delivered_by_1000"],
                 f'{s["exposure_unit_ticks_1000"]:,}', activity(a, i), activity(b, i))
                for i, s in enumerate(a["allocation"]["slots"])]),
        "The table gives Spearman rank correlations across the ten interacting slots in A. "
        "Positive values indicate larger outcomes with greater exposure, an earlier first drop "
        "(negative tick), or more units received by tick 1,000. Ties use average ranks. B has "
        "constant timing, so those correlations are undefined. These comparisons are descriptive.",
        _table(("Outcome in A", "Exposure", "Earlier first", "Count by 1,000"),
               [(name, *(_rho(timing["A"]["supply_rank"][x][key])
                         for x in ("exposure", "earlier_first", "delivered_by_1000")))
                for key, name in [
                    ("cash_1000", "Cash at 1,000"), ("sales_1_1000", "Sales in 1–1,000"),
                    ("fills_1_1000", "Fills in 1–1,000"), ("cash_10000", "Cash at 10,000"),
                    ("cash_20000", "Cash at 20,000"),
                    ("net_cash_cents_10001_20000", "Cash change in 10,001–20,000"),
                    ("sales_10001_20000", "Sales in 10,001–20,000"),
                    ("fills_10001_20000", "Fills in 10,001–20,000")]]),
        "Positive values below mean the same slots tended to rank high at both times in the same "
        "arm. Cash levels carry earlier gains forward. Sales and fills compare disjoint periods.",
        _table(("Rank persistence", "A", "B"),
               [(name, *(_rho(timing[label]["persistence_rank"][key]) for label, _ in arms))
                for key, name in [
                    ("cash_1000_to_10000", "Cash at 1,000 and 10,000"),
                    ("cash_1000_to_20000", "Cash at 1,000 and 20,000"),
                    ("cash_10000_to_20000", "Cash at 10,000 and 20,000"),
                    ("sales_1_1000_vs_10001_20000", "Sales in 1–1,000 and 10,001–20,000"),
                    ("fills_1_1000_vs_10001_20000", "Fills in 1–1,000 and 10,001–20,000")]]),
    ]
    return "\n\n".join(parts)
