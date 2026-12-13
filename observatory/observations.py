"""The only route from exchange state and durable memory into a decision."""

from types import MappingProxyType

MEMORY_AGES = (1, 8, 64, 512)


def policy_view(view):
    """Read-only projection. Book rows and public events contain scalar fields."""
    if "book" in view:
        view = dict(view, book=tuple(map(MappingProxyType, view["book"])))
    if "records" in view:
        pages = tuple(tuple(map(MappingProxyType, page)) for page in view["records"])
        view = dict(view, records=pages)
    return MappingProxyType(view)


def policy_account(account):
    protected = dict(account, orders=tuple(map(MappingProxyType, account["orders"])),
                     notices=tuple(map(MappingProxyType, account["notices"])))
    if "secondary" in account:
        protected["secondary"] = policy_view(account["secondary"])
    if "auction" in account:
        protected["auction"] = policy_view(account["auction"])
    return MappingProxyType(protected)


def memories(store, private, tick, completed=None):
    # Global ages are fixed ex ante. Only each slot's own received fields cross.
    result = {i: [] for i in private}
    for age in MEMORY_AGES:
        t = tick - age
        if t < 1:
            break
        previous = completed if completed is not None and age == 1 else store.cached(t)
        for slot in private:
            own = previous["agents"][slot]
            result[slot].append(dict(tick=t, private=policy_account(own["private"]),
                                     view=policy_view(own["view"]),
                                     decision=MappingProxyType(own["decision"])))
    return result


def deliver(market, store, private, choices):
    if choices.keys() != private.keys():
        raise ValueError("Attention choices must cover exactly the active slots")
    views = {}
    for slot, choice in choices.items():
        focus = choice["focus"]
        if focus in ("auction", "auction_history") and not market.auction_enabled:
            raise ValueError("Auction observations are disabled")
        if focus in ("secondary", "auction"):
            views[slot] = market.view(slot, focus)
        elif focus in ("secondary_history", "auction_history"):
            views[slot] = store.page(focus.removesuffix("_history"), choice["start"],
                                     choice["length"], market.tick - 1)
        elif focus == "wait":
            views[slot] = {}
        else:
            raise ValueError(f"Unknown focus {focus}")
    return views


def collect(private, memory, views, decisions, traces):
    return {
        slot: dict(private=own, retrieved=[item["tick"] for item in memory[slot]],
                   view=views[slot], decision=decisions[slot], trace=traces[slot], attention_cost=1)
        for slot, own in private.items()
    }


def replay_actions(market, store, end):
    """Exact action replay also checks the inputs that preceded those actions."""
    start = market.tick
    for record in store.records(start + 1, end):
        private = market.begin()
        agents = record["agents"]
        decisions = {i: agent["decision"] for i, agent in agents.items()}
        views = deliver(market, store, private, decisions)
        memory = memories(store, private, market.tick)
        expected = collect(private, memory, views, decisions, {i: a["trace"] for i, a in agents.items()})
        if expected != agents:
            raise ValueError(f"Observation mismatch at tick {market.tick}")
        actual = market.finish(decisions)
        for key, value in actual.items():
            if record[key] != value:
                raise ValueError(f"Market mismatch at tick {market.tick}, field {key}")
    return dict(start=start, end=end, ticks=end - start, exact=True, checksum=market.check())
