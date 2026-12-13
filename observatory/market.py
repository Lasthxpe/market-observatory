"""Deterministic, integer-only exchange. No policy, disk or wall clock access."""

import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from random import Random

from .config import SUPPLIES

SLOTS = 10
MONEY = 1_000_000
WINDOW = 10_000
LOTS = 500
DROP_COUNT = 500
SUPPLY = LOTS + DROP_COUNT
PER_SLOT = SUPPLY // SLOTS
FOCI = ("secondary", "auction", "secondary_history", "auction_history", "wait")


@dataclass
class Account:
    cash: int = MONEY // SLOTS
    reserved_cash: int = 0
    reserved_units: int = 0
    held: deque[int] = field(default_factory=deque)  # FIFO ages for research only
    notices: list[dict] = field(default_factory=list)
    active: bool = True

    @property
    def units(self):
        return len(self.held)

    @property
    def free_cash(self):
        return self.cash - self.reserved_cash

    @property
    def free_units(self):
        return self.units - self.reserved_units

    def balance(self):
        return dict(cash=self.cash, reserved_cash=self.reserved_cash, free_cash=self.free_cash,
                    units=self.units, reserved_units=self.reserved_units, free_units=self.free_units)

    def notify(self, kind, **fields):
        self.notices.append(dict(type=kind, **fields))

    def reserve(self, side, price, direction):
        if side == "bid":
            self.reserved_cash += direction * price
        else:
            self.reserved_units += direction


@dataclass(frozen=True)
class Order:
    order: str
    owner: int
    side: str
    price: int
    tick: int

    def public(self):
        return dict(order=self.order, side=self.side, price=self.price, tick=self.tick, quantity=1)


def first_offerings(rng, minimum, maximum):
    """Allocate slack via a uniformly sampled weak composition (stars and bars)."""
    durations = []
    spare = WINDOW - LOTS * minimum
    for _ in range(LOTS):
        duration = rng.randint(minimum, min(maximum, minimum + spare))
        durations.append(duration)
        spare -= duration - minimum
    bars = sorted(rng.sample(range(spare + LOTS), LOTS))
    openings = {}
    elapsed = 0
    for index, (bar, duration) in enumerate(zip(bars, durations)):
        start = 1 + elapsed + bar - index
        openings[start] = (f"L{index + 1}", duration)
        elapsed += duration
    return openings


class Market:
    """Call begin, collect all private choices, then finish once per tick.

    Snapshots are detached values. The coordinator retains the attention commitments
    and supplies venue views only to the slots that selected those venues.
    """

    # Existing V1.1 pickles have no offset. Public timestamps, holdings,
    # order IDs and deadlines all use the continuous experience clock.
    clock_offset = 0
    # Class defaults also apply to archived markets predating inventory treatments.
    supply = "legacy"
    initial_units = 0

    @property
    def auction_enabled(self):
        return self.supply == "legacy"

    @property
    def issued(self):
        return SLOTS * self.initial_units + self.drops + len(self.sold_lots)

    def allocation_plan(self):
        """Research record only. Each pair is [acquisition tick, slot] for one free unit."""
        if self.auction_enabled:
            raise ValueError("The legacy economy allocates drops at runtime")
        schedule = ([[0, i] for i in range(SLOTS) for _ in range(self.initial_units)]
                    if self.initial_units else [[t, i] for t, i in sorted(self.drop_schedule.items())])
        digest = hashlib.sha256(json.dumps(schedule, separators=(",", ":")).encode("ascii"))
        return {"schedule": schedule, "sha256": digest.hexdigest()}

    @property
    def local_tick(self):
        return self.tick - self.clock_offset

    def start_at(self, experience):
        """Attach an untouched opening to a pre-existing observation history."""
        if self.tick or self.clock_offset or experience <= 0:
            raise ValueError("An experienced opening requires a tick-zero market")
        self.clock_offset = self.tick = experience

    def __init__(self, config):
        self.tick = 0
        self.accounts = [Account() for _ in range(SLOTS)]
        self.free_visibility = config.get("free_visibility", False)
        self.duration = config.get("duration_min", 5), config.get("duration_max", 15)
        self.gap = config.get("gap_min", 5), config.get("gap_max", 20)
        self.ask_cap = config.get("ask_cap", 10_000_000)
        self.order_cap = config.get("order_cap", 32)
        if (any(type(v) is not int for v in (*self.duration, *self.gap, self.ask_cap, self.order_cap))
                or not 1 <= self.duration[0] <= self.duration[1] or LOTS * self.duration[0] > WINDOW
                or not 0 <= self.gap[0] <= self.gap[1] or min(self.ask_cap, self.order_cap) < 1):
            raise ValueError("Invalid duration, retry gap or order limits")

        def stream(name):
            return Random(f"market/1/{config['seed']}/{name}")

        self.supply = config.get("supply", "legacy")
        if self.supply not in SUPPLIES:
            raise ValueError("Invalid supply")
        self.drop_schedule = {}
        if self.auction_enabled:
            self.drop_ticks = set(stream("drops").sample(range(1, WINDOW + 1), DROP_COUNT))
            self.openings = first_offerings(stream("openings"), *self.duration)
        else:
            self.openings = {}
            if self.supply == "staggered":
                # Draw all exogenous allocations before play. This stream is
                # independent of both order IDs and execution permutations.
                supply_rng = stream("inventory")
                ticks = sorted(supply_rng.sample(range(1, WINDOW + 1), SUPPLY))
                recipients = list(range(SLOTS)) * PER_SLOT
                supply_rng.shuffle(recipients)
                self.drop_schedule = dict(zip(ticks, recipients, strict=True))
            else:
                self.initial_units = PER_SLOT
                for account in self.accounts:
                    account.held.extend([0] * self.initial_units)
            self.drop_ticks = set(self.drop_schedule)
        self.recipient_rng = stream("recipient")
        self.retry_rng = stream("retry")
        self.rebate_rng = stream("remainder")
        self.shuffle_rng = stream("shuffle")
        self.id_rng = stream("orders")
        self.drops = 0
        self.sold_lots = set()
        self.attempts = 0
        self.completed = 0
        self.retry_queue = deque()
        self.retry_at = None
        self.auction = None
        self.orders: dict[str, Order] = {}  # insertion order breaks price ties
        self.last = None
        self.dominant = None
        self._views = None

    @property
    def active(self):
        return [i for i, account in enumerate(self.accounts) if account.active]

    def _event(self, kind, **fields):
        event_id = f"E{self.tick}.{len(self._events)}"
        self._events.append(dict(id=event_id, type=kind, **fields))

    def _open(self, lot, duration):
        self.attempts += 1
        self.auction = dict(lot=lot, attempt=f"A{self.attempts}", open=self.tick,
                            close=self.tick + duration - 1, high=None, leader=None)
        self._event("open", **self.auction)

    def begin(self):
        if self._views is not None:
            raise RuntimeError("Previous tick is still open")
        self.tick += 1
        self._views = {}
        self._events = []
        self._public = {"secondary": [], "auction": []}
        self._before = [account.balance() for account in self.accounts]
        self._ids = []
        if self.auction_enabled:
            if self.local_tick in self.openings:
                self._open(*self.openings[self.local_tick])
            elif self.tick == self.retry_at:
                self._open(self.retry_queue.popleft(), self.retry_rng.randint(*self.duration))
                self.retry_at = None
        if self.local_tick in self.drop_ticks:
            slot = (self.recipient_rng.choice(self.active) if self.auction_enabled
                    else self.drop_schedule[self.local_tick])
            self.accounts[slot].held.append(self.tick)
            self.accounts[slot].notify("drop")
            self.drops += 1
            self._event("drop", slot=slot)

        private = {}
        for slot in self.active:
            account = self.accounts[slot]
            private[slot] = dict(tick=self.tick, **account.balance(), notices=account.notices, orders=[])
            account.notices = []
        for order in self.orders.values():
            private[order.owner]["orders"].append(order.public())
        if self.free_visibility:
            for slot, snapshot in private.items():
                snapshot["secondary"] = self.view(slot, "secondary")
                if self.auction_enabled:
                    snapshot["auction"] = self.view(slot, "auction")
        return private

    def _book(self):
        # Python's stable sort preserves insertion order at a common price.
        return sorted(self.orders.values(), key=lambda o: -o.price if o.side == "bid" else o.price)

    def view(self, slot, focus):
        if self._views is None or not 0 <= slot < SLOTS or not self.accounts[slot].active:
            raise ValueError("No observation available")
        if focus not in ("secondary", "auction"):
            raise ValueError("This attention choice has no current venue view")
        if focus == "auction" and not self.auction_enabled:
            raise ValueError("Auctions are disabled")
        if not self.free_visibility and self._views.setdefault(slot, focus) != focus:
            raise ValueError("Already committed to another venue")
        if focus == "secondary":
            book = [dict(**o.public(), mine=o.owner == slot) for o in self._book()]
            return dict(book=book, last=self.last)
        auction = self.auction
        if auction is None:
            return dict(active=False, remaining=0, close=None, high=None, leading=False)
        return dict(active=True, remaining=auction["close"] - self.tick + 1,
                    close=auction["close"], high=auction["high"], leading=auction["leader"] == slot)

    def _reject(self, slot, reason):
        self._event("reject", slot=slot, reason=reason)
        self.accounts[slot].notify("reject", reason=reason)

    def _raise(self, slot, price):
        auction = self.auction
        if auction is None or price <= (auction["high"] or 0):
            return self._reject(slot, "unavailable")
        leader, old = auction["leader"], auction["high"]
        if price > self.accounts[slot].free_cash + (old if leader == slot else 0):
            return self._reject(slot, "funds")
        if leader is not None:
            self.accounts[leader].reserved_cash -= old
            if leader != slot:
                self.accounts[leader].notify("outbid")
                self.accounts[leader].notify("refund", amount=old)
                self._event("refund", slot=leader, amount=old, attempt=auction["attempt"])
        self.accounts[slot].reserved_cash += price
        self.accounts[slot].notify("leading", price=price)
        auction.update(high=price, leader=slot)
        self._event("raise", slot=slot, price=price, attempt=auction["attempt"])

    def _close(self):
        auction = self.auction
        self.auction = None
        self.completed += 1
        winner, price, lot = auction["leader"], auction["high"], auction["lot"]
        self._public["auction"].append(dict(open=auction["open"], close=self.tick,
                                            duration=self.tick - auction["open"] + 1, price=price))
        if winner is None:
            self.retry_queue.append(lot)
            self._event("close", **auction, net=0)
            return
        if lot in self.sold_lots:
            raise RuntimeError(f"Duplicate issuance of {lot}")
        self.sold_lots.add(lot)
        account = self.accounts[winner]
        account.reserved_cash -= price
        account.cash -= price
        account.held.append(self.tick)
        account.notify("win", price=price)
        eligible = self.active
        base, extra = divmod(price, len(eligible))
        bonus = set(self.rebate_rng.sample(eligible, extra))
        self._event("close", **auction, net=price - base - (winner in bonus))
        for slot in eligible:
            amount = base + (slot in bonus)
            self.accounts[slot].cash += amount
            if amount:
                self.accounts[slot].notify("rebate", amount=amount)
            self._event("rebate", slot=slot, amount=amount, attempt=auction["attempt"])

    def _cancel(self, slot, key):
        order = self.orders.get(key) if isinstance(key, str) else None
        if order is None or order.owner != slot:
            return self._reject(slot, "unavailable")
        del self.orders[key]
        account = self.accounts[slot]
        account.reserve(order.side, order.price, -1)
        account.notify("cancel", **order.public())
        self._event("cancel", slot=slot, **order.public())
        self._public["secondary"].append(dict(type="cancel", order=key))

    def _limit(self, slot, side, price):
        account = self.accounts[slot]
        if side == "bid" and price > account.free_cash:
            return self._reject(slot, "funds")
        if side == "ask" and (price > self.ask_cap or not account.free_units):
            return self._reject(slot, "limit" if price > self.ask_cap else "inventory")
        opposite = (o for o in self.orders.values() if o.side != side)
        best = min if side == "bid" else max
        resting = best(opposite, key=lambda o: o.price, default=None)
        crosses = resting and (price >= resting.price if side == "bid" else price <= resting.price)
        if crosses and resting.owner == slot:
            return self._reject(slot, "self_trade")
        if not crosses and sum(o.owner == slot for o in self.orders.values()) >= self.order_cap:
            return self._reject(slot, "order_cap")

        # Opaque, unique within the tick, allocated only in execution order.
        if not self._ids:
            self._ids = self.id_rng.sample(range(1 << 24), SLOTS)
        key = f"O{self.tick}.{self._ids.pop():06x}"
        order = Order(key, slot, side, price, self.tick)
        if crosses:
            self._trade(order, resting)
        else:
            self.orders[key] = order
            account.reserve(side, price, 1)
            account.notify("post", **order.public())
            self._event("post", slot=slot, **order.public())
            self._public["secondary"].append(dict(type="post", **order.public()))

    def _trade(self, incoming, resting):
        del self.orders[resting.order]
        price = resting.price
        self.accounts[resting.owner].reserve(resting.side, price, -1)
        buy, sell = (incoming, resting) if incoming.side == "bid" else (resting, incoming)
        buyer, seller = self.accounts[buy.owner], self.accounts[sell.owner]
        buyer.cash -= price
        seller.cash += price
        holding = self.tick - seller.held.popleft()
        buyer.held.append(self.tick)
        self.last = price
        for order in (incoming, resting):
            self.accounts[order.owner].notify("fill", side=order.side, order=order.order,
                                              price=price, passive=order is resting)
        tape = dict(order=incoming.order, resting=resting.order, side=incoming.side, price=price)
        self._public["secondary"].append(dict(type="trade", **tape))
        self._event("trade", **tape, buyer=buy.owner, seller=sell.owner, passive=resting.owner,
                    aggressive=incoming.owner, limit=incoming.price, holding=holding)

    def _execute(self, slot, decision):
        focus, action = decision.get("focus"), decision.get("action")
        if not self.auction_enabled and focus in ("auction", "auction_history"):
            return self._reject(slot, "focus")
        if focus not in FOCI or self._views.get(slot, focus) != focus:
            return self._reject(slot, "focus")
        if action == "wait":
            return
        if focus == "secondary" and action == "cancel":
            return self._cancel(slot, decision.get("order"))
        price = decision.get("price")
        if type(price) is not int or price < 1:
            return self._reject(slot, "price")
        if focus == "secondary" and action in ("bid", "ask"):
            return self._limit(slot, action, price)
        if focus == "auction" and action == "raise":
            return self._raise(slot, price)
        return self._reject(slot, "focus")

    def finish(self, decisions):
        if self._views is None:
            raise RuntimeError("No tick open")
        shuffle = list(range(SLOTS))
        self.shuffle_rng.shuffle(shuffle)
        actors = self.active
        for slot in shuffle:
            if slot in actors and slot in decisions:
                self._execute(slot, decisions[slot])
        if self.auction_enabled:
            if self.auction and self.auction["close"] == self.tick:
                self._close()
            if self.local_tick >= WINDOW and self.retry_queue and not self.auction and self.retry_at is None:
                self.retry_at = self.tick + 1 + self.retry_rng.randint(*self.gap)

        dominant = None
        for slot in actors:
            account = self.accounts[slot]
            if account.cash == 0 and account.units == 0:
                account.active = False
                account.notices.clear()
                self._event("elimination", slot=slot)
            if account.cash == MONEY:
                dominant = slot
        if dominant != self.dominant:
            if self.dominant is not None:
                self._event("loss", slot=self.dominant)
            if dominant is not None:
                self._event("dominance", slot=dominant)
            self.dominant = dominant
        self._views = None
        checksum = self.check()
        balances = [dict(**a.balance(), active=a.active) for a in self.accounts]
        delta_fields = ("cash", "units", "reserved_cash", "reserved_units")
        deltas = [{k: after[k] - before[k] for k in delta_fields}
                  for before, after in zip(self._before, balances)]
        sold = len(self.sold_lots)
        issued = self.issued
        record = dict(tick=self.tick, shuffle=shuffle, events=self._events, public=self._public,
                    balances=balances, deltas=deltas, checksum=checksum,
                    rewards={slot: self.accounts[slot].cash / MONEY for slot in actors},
                    book=[dict(**o.public(), owner=o.owner) for o in self._book()], last=self.last,
                    auction=self.auction.copy() if self.auction else None, drops=self.drops,
                    sold=sold, issued=issued, unissued=SUPPLY - issued,
                    attempts=self.attempts, completed=self.completed,
                    pending=len(self.retry_queue) + int(self.local_tick > WINDOW and self.auction is not None))
        if self.clock_offset:
            record["local_tick"] = self.local_tick
        return record

    def check(self):
        """Validate obligations independently from stored reserves, including in optimized Python."""
        cash_locks = [0] * SLOTS
        unit_locks = [0] * SLOTS
        counts = [0] * SLOTS
        best_bid, best_ask = 0, max(MONEY, self.ask_cap) + 1
        for order in self.orders.values():
            counts[order.owner] += 1
            if order.side == "bid":
                cash_locks[order.owner] += order.price
                best_bid = max(best_bid, order.price)
            else:
                unit_locks[order.owner] += 1
                best_ask = min(best_ask, order.price)
        if best_bid >= best_ask or max(counts) > self.order_cap:
            raise RuntimeError("Invalid resting book")
        if self.auction and self.auction["leader"] is not None:
            cash_locks[self.auction["leader"]] += self.auction["high"]
        ledger = []
        for slot, account in enumerate(self.accounts):
            if (account.reserved_cash != cash_locks[slot] or account.reserved_units != unit_locks[slot]
                    or account.free_cash < 0 or account.free_units < 0
                    or type(account.cash) is not int or type(account.reserved_cash) is not int
                    or (not account.active and (account.cash or account.units))):
                raise RuntimeError(f"Invalid ledger for slot {slot}")
            ledger.append((account.cash, account.reserved_cash, account.units,
                           account.reserved_units, account.active))
        sold = len(self.sold_lots)
        if not self.auction_enabled and (self.auction or self.openings or self.retry_queue
                or self.retry_at is not None or self.attempts or self.completed or sold):
            raise RuntimeError("Auction state present in a secondary-only market")
        max_drops = DROP_COUNT if self.auction_enabled else len(self.drop_schedule)
        if (sum(a.cash for a in self.accounts) != MONEY or sold > LOTS
                or not 0 <= self.drops <= max_drops or self.issued > SUPPLY
                or sum(a.units for a in self.accounts) != self.issued):
            raise RuntimeError("Cash or stock conservation failed")
        payload = json.dumps([self.tick, ledger, self.drops, sold], separators=(",", ":"))
        return hashlib.sha256(payload.encode("ascii")).hexdigest()
