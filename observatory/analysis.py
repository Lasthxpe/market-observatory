"""Streaming, researcher-only measurements over a fixed prefix of a run."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field


def _ratio(total, count):
    return total / count if count else None


def _overlap(left, right):
    """One minus total variation distance between two categorical profiles."""
    n, m = left.total(), right.total()
    return sum(min(left[k] / n, right[k] / m) for k in sorted(left.keys() & right.keys()))


class Persistence:
    """Compare adjacent complete windows. Keep just two windows in memory."""

    def __init__(self, width):
        if width < 1:
            raise ValueError("window must be positive")
        self.width = width
        self.windows = 0
        self.previous = {}
        self.current = defaultdict(Counter)
        self.totals = defaultdict(Counter)

    def add(self, slot, observation, book_sides, auction_open):
        account = observation["private"]
        cash = account["free_cash"]
        cash_bin = 0 if not cash else 1 if cash < 50_000 else 2 if cash < 150_000 else 3
        context = cash_bin, min(2, account["free_units"]), book_sides, auction_open
        decision = observation["decision"]
        self.current[slot, "attention", context][decision["focus"]] += 1
        if decision["action"] != "wait":
            self.current[slot, "orders", context][decision["action"]] += 1

    def end_tick(self, elapsed):
        if elapsed % self.width:
            return
        self.windows += 1
        for key, left in self.previous.items():
            right = self.current.get(key)
            if not right or min(left.total(), right.total()) < 10:
                continue
            slot, metric, context = key
            totals = self.totals[slot, metric]
            support = min(left.total(), right.total())
            similarity = _overlap(left, right)
            totals["weight"] += support
            totals["same"] += support * similarity
            others = [
                _overlap(left, peer)
                for other in range(10) if other != slot
                if (peer := self.current.get((other, metric, context))) and peer.total() >= 10
            ]
            if others:
                totals["peer_weight"] += support
                totals["excess"] += support * (similarity - sum(others) / len(others))
        self.previous, self.current = self.current, defaultdict(Counter)

    def result(self):
        slots = {}
        for slot in range(10):
            slots[slot] = {}
            for metric in ("attention", "orders"):
                t = self.totals[slot, metric]
                slots[slot][metric] = {
                    "status": "estimated" if t["weight"] else "insufficient activity",
                    "matched_weight": t["weight"],
                    "similarity": _ratio(t["same"], t["weight"]),
                    "peer_matched_weight": t["peer_weight"],
                    "same_minus_other": _ratio(t["excess"], t["peer_weight"]),
                }
        return {
            "window_ticks": self.width,
            "complete_windows": self.windows,
            "minimum_per_cell": 10,
            "agents": slots,
        }


@dataclass
class Agent:
    opening_cash: int
    opening_units: int
    inherited_orders: int
    attention: Counter = field(default_factory=Counter)
    actions: Counter = field(default_factory=Counter)
    flows: Counter = field(default_factory=Counter)
    elimination: int | None = None
    dominance: int | None = None
    loss: int | None = None
    last_participation: str | None = None
    share_sum: float = 0
    discounted_sum: float = 0
    loss_sum: float = 0

    def observe(self, record, update, slot, discount):
        balance = record["balances"][slot]
        share = balance["cash"] / 1_000_000
        self.share_sum += share
        self.discounted_sum += share * discount
        self.flows["cashless_ticks"] += int(balance["active"] and not balance["cash"])
        if slot in record["agents"]:
            decision = record["agents"][slot]["decision"]
            self.attention[decision["focus"]] += 1
            self.actions[decision["action"]] += 1
        if slot in update:
            self.flows["updates"] += 1
            self.loss_sum += update[slot]["loss"]

    def report(self, end, elapsed, weights, last):
        flows = self.flows
        accepted = self.inherited_orders + flows["post"] + flows["aggressive"]
        fills = flows["buys"] + flows["sales"]
        return {
            **end,
            "opening_cash": self.opening_cash,
            "opening_units": self.opening_units,
            "cash_share": end["cash"] / 1_000_000,
            "mean_cash_share": _ratio(self.share_sum, elapsed),
            "discounted_cash_share": _ratio(self.discounted_sum, weights),
            "marked_value": None if last is None else end["cash"] + end["units"] * last,
            "first_dominance_tick": self.dominance,
            "first_loss_tick": self.loss,
            "elimination_tick": self.elimination,
            "attention": dict(self.attention),
            "actions": dict(self.actions),
            "active_without_order_action": end["active"] and self.actions.total() == self.actions["wait"],
            "archive_requests": self.attention["secondary_history"] + self.attention["auction_history"],
            "inherited_orders": self.inherited_orders,
            "fill_rate": _ratio(fills, accepted),
            "fills_per_active_tick": _ratio(fills, self.attention.total()),
            "mean_holding_ticks": _ratio(flows["holding_ticks"], flows["sales"]),
            "mean_update_loss": _ratio(self.loss_sum, flows["updates"]),
            **{name: flows[name] for name in (
                "cashless_ticks", "post", "cancel", "reject", "buys", "sales", "paid", "received",
                "passive", "aggressive", "passive_buys", "aggressive_buys", "passive_sales",
                "aggressive_sales", "drops", "accepted_raises", "attempts_bid", "auction_wins",
                "auction_paid", "rebates", "updates", "dominance", "loss",
            )},
        }


def _measure_event(agents, event, tick):
    kind = event["type"]
    if kind == "trade":
        for role in ("passive", "aggressive"):
            flows = agents[event[role]].flows
            buying = event[role] == event["buyer"]
            side = "buys" if buying else "sales"
            flows[role] += 1
            flows[side] += 1
            flows[f"{role}_{side}"] += 1
            flows["paid" if buying else "received"] += event["price"]
            if not buying:
                flows["holding_ticks"] += event["holding"]
    elif kind == "close" and event["leader"] is not None:
        flows = agents[event["leader"]].flows
        flows["auction_wins"] += 1
        flows["auction_paid"] += event["high"]
    elif "slot" in event:
        agent = agents[event["slot"]]
        if kind == "raise":
            agent.flows["accepted_raises"] += 1
            if agent.last_participation != event["attempt"]:
                agent.flows["attempts_bid"] += 1
                agent.last_participation = event["attempt"]
        elif kind == "drop":
            agent.flows["drops"] += 1
        elif kind == "rebate":
            agent.flows["rebates"] += event["amount"]
        elif kind in ("post", "cancel", "reject"):
            agent.flows[kind] += 1
        elif kind in ("elimination", "dominance", "loss"):
            if getattr(agent, kind) is None:
                setattr(agent, kind, tick)
            agent.flows[kind] += 1


def _book_stats(book, totals):
    bids = [o["price"] for o in book if o["side"] == "bid"]
    asks = [o["price"] for o in book if o["side"] == "ask"]
    totals["bid_depth"] += len(bids)
    totals["ask_depth"] += len(asks)
    if bids and asks:
        totals["two_sided_ticks"] += 1
        totals["spread"] += min(asks) - max(bids)
    return bool(bids), bool(asks)


def _opening_ledger(store, start, origin):
    if start and not origin.get("reset"):
        return store.read(start)
    # A new or reset economy has no tick-zero record. Deltas are relative
    # to the ledger before the first drop, decisions and executions.
    first = store.read(start + 1)
    balances = [
        {key: balance[key] - delta[key] for key in ("cash", "units")}
        for balance, delta in zip(first["balances"], first["deltas"], strict=True)
    ]
    return {"balances": balances, "book": [], "auction": None, "attempts": 0, "completed": 0}


def summarize(store, window=1000, labels=None):
    """Analyze only ticks after the immediate fork, or the whole original run."""
    origin = store.meta.get("origin")
    start = origin["tick"] if origin else 0
    stop = store.latest()
    if stop <= start:
        raise ValueError("No completed ticks in this evaluation period")
    opening = _opening_ledger(store, start, origin)
    inherited = Counter(order["owner"] for order in opening["book"])
    agents = {
        slot: Agent(account["cash"], account["units"], inherited[slot])
        for slot, account in enumerate(opening["balances"])
    }
    profiles = Persistence(window)
    sides = _book_stats(opening["book"], Counter())
    auction = opening["auction"] is not None
    market = Counter()
    discount, weights = 1.0, 0.0
    gamma = 2 ** (-1 / store.config["half_life"])
    history = store.compact_records(start + 1, stop)
    for tick, record in zip(range(start + 1, stop + 1), history, strict=True):
        if record["tick"] != tick:
            raise ValueError(f"Noncontiguous history at tick {tick}")
        update = record["training"].get("agents", {})
        for event in record["events"]:
            _measure_event(agents, event, tick)
            if event["type"] == "open":
                auction = True
        for slot, agent in agents.items():
            agent.observe(record, update, slot, discount)
            if slot in record["agents"]:
                profiles.add(slot, record["agents"][slot], sides, auction)
        profiles.end_tick(tick - start)
        market["active"] += sum(b["active"] for b in record["balances"])
        market["priced_ticks"] += record["last"] is not None
        sides = _book_stats(record["book"], market)
        auction = record["auction"] is not None
        weights += discount
        discount *= gamma

    elapsed = stop - start
    last = record["last"]
    reports = {slot: a.report(record["balances"][slot], elapsed, weights, last)
               for slot, a in agents.items()}
    flows = sum((a.flows for a in agents.values()), Counter())
    closes = record["completed"] - opening["completed"]
    active = sum(a["active"] for a in reports.values())
    accepted = inherited.total() + flows["post"] + flows["aggressive"]
    return {
        "config": store.config, "origin": origin,
        "first_tick": start + 1, "last_tick": stop, "ticks": elapsed,
        "market": {
            "end_active": active,
            "end_inactive": len(agents) - active,
            "end_cashless_active": sum(a["active"] and a["cash"] == 0 for a in reports.values()),
            "active_without_order_action": sum(a["active_without_order_action"] for a in reports.values()),
            "eliminations": flows["elimination"],
            "mean_active": market["active"] / elapsed,
            "cash": sum(a["cash"] for a in reports.values()),
            "opening_units": sum(a.opening_units for a in agents.values()),
            "issued": record["issued"], "unissued": record["unissued"],
            "drops": flows["drops"], "auction_sales": flows["auction_wins"],
            "attempts_opened": record["attempts"] - opening["attempts"],
            "completed": closes, "unsold": closes - flows["auction_wins"], "pending": record["pending"],
            "auction_payments": flows["auction_paid"], "rebates": flows["rebates"],
            "mean_sale_price": _ratio(flows["auction_paid"], flows["auction_wins"]),
            "volume": flows["buys"], "turnover": flows["paid"],
            "fill_rate": _ratio(2 * flows["buys"], accepted),
            "mean_holding_ticks": _ratio(flows["holding_ticks"], flows["sales"]),
            "last": last, "priced_ticks": market["priced_ticks"],
            "two_sided_ticks": market["two_sided_ticks"],
            "mean_spread": _ratio(market["spread"], market["two_sided_ticks"]),
            "mean_bid_depth": market["bid_depth"] / elapsed,
            "mean_ask_depth": market["ask_depth"] / elapsed,
        },
        "agents": reports, "persistence": profiles.result(), "analyst_labels": labels or {},
        "interpretation": [
            ("Private balance changes can reveal settlement timing and approximate rebate amounts."
             if store.config.get("supply", "legacy") == "legacy"
             else "Opening units precede this period. Drops count only free receipts during the period."),
            "Zero natural eliminations are expected under positive minimum prices and no fees.",
            "Null rates indicate insufficient observations. Fill frequency and persistence alone cannot establish skill.",
            "Use independent seeds as replicates. Short checks cannot establish role emergence or real-market predictions.",
        ],
    }
