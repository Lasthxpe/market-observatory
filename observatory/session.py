"""Tick coordination, deterministic continuation and offline interventions."""

import copy
import io
import pickle
import signal
import time
from contextlib import contextmanager
from uuid import uuid4

from .market import Market
from .observations import collect, deliver, memories, policy_account, policy_view, replay_actions
from .runtime import Resources, environment, prepare
from .storage import Budget, LimitReached, MB, SCHEMA, Store, now, run_path


class Simulation:
    def __init__(self, store, market, population):
        self.store = store
        self.market = market
        self.population = population

    def step(self):
        market, population = self.market, self.population
        private = market.begin()
        memory = memories(self.store, private, market.tick)
        accounts = {i: policy_account(snapshot) for i, snapshot in private.items()}
        attention = population.attend(accounts, memory)
        views = deliver(market, self.store, private, attention)
        decisions, traces = population.act({i: policy_view(v) for i, v in views.items()})
        if any(decisions[i]["focus"] != choice["focus"] for i, choice in attention.items()):
            raise ValueError("Committed attention changed during action selection")
        record = market.finish(decisions)
        record["agents"] = collect(private, memory, views, decisions, traces)

        def bootstrap():
            # Preview only the next legitimate pre-attention inputs. The copy
            # isolates all RNGs, notices and queues from the ongoing trajectory.
            preview = copy.deepcopy(market)
            next_private = preview.begin()
            future = {i: policy_account(snapshot) for i, snapshot in next_private.items()}
            return future, memories(self.store, next_private, preview.tick, record)

        eliminated = [i for i in private if not record["balances"][i]["active"]]
        record["training"] = population.learn(record["rewards"], eliminated, market.tick, bootstrap)
        return record

    def checkpoint(self):
        import torch
        self.market.check()
        state = io.BytesIO()
        torch.save(self.population.state(), state)
        exchange = pickle.dumps(self.market, protocol=5)
        return len(exchange).to_bytes(8, "little") + exchange + state.getvalue()

    def reserve(self):
        # Model, first and second moments, hidden state, all partial rollouts,
        # SQLite overflow pages, journal, and a margin for one normal batch.
        cfg = self.store.config
        parameters = self.population.parameter_count * 10
        rollout_bytes = cfg["rollout"] * (100_000 + cfg["order_cap"] * 200)
        return parameters * 16 + rollout_bytes + 12 * MB

    def save(self, budget):
        t = self.market.tick
        if t in self.store.snapshots():
            return
        blob = self.checkpoint()
        budget.require(int(len(blob) * 1.10) + 4 * MB)
        self.store.snapshot(t, blob, self.population.digest())


def experienced_opening(source, tick, population):
    """Join the saved initial economy to the learners at a rollout boundary."""
    import torch
    if population.mode != "adaptive" or population.rollout:
        raise ValueError("Round 2 requires adaptive learners at a complete rollout boundary")
    if not torch.equal(population.initial, population.hidden):
        raise ValueError("Unexpected recurrent starting state at rollout boundary")
    if tick <= 0 or 0 not in source.snapshots() or not all(a["active"] for a in source.read(tick)["balances"]):
        raise ValueError("Round 2 requires the original opening and all ten active slots")
    market, _ = decode(source, 0)
    market.start_at(tick)
    return market


def initialize(root, name, config, source=None, tick=None, intervention=None, *, reset=False,
               fresh_state=None):
    from .learner import Population
    if run_path(root, name).exists():
        raise FileExistsError(f"Run {name} exists. Use resume or a new name.")
    if reset and (source is None or intervention or config != source.config):
        raise ValueError("Round 2 requires an unmodified parent configuration")
    if fresh_state is not None and source is not None:
        raise ValueError("A fresh pair cannot inherit a parent")
    budget = Budget(root, config)
    budget.require(5 * MB)
    resources = Resources(config)
    prepare(config)
    origin = None
    if source is None:
        market, population = Market(config), Population(config)
        if fresh_state is not None:
            # Copy the twin's state only if it is exactly the fresh seeded
            # population. No optimizer history or experience can enter here.
            expected = population.digest()
            population.load(copy.deepcopy(fresh_state))
            if population.digest() != expected:
                raise ValueError("Twin must be an identical fresh learner population")
    else:
        tick = source.latest() if tick is None else tick
        if tick not in source.snapshots():
            raise ValueError(f"Choose a saved tick: {list(source.snapshots())}")
        parent = restore(source, tick, config)
        market, population = parent.market, parent.population
        if reset:
            market = experienced_opening(source, tick, population)
        if intervention:
            if population.mode not in ("adaptive", "frozen"):
                raise ValueError("An intervention requires a neural source policy")
            pair = intervention["slots"]
            if not set(pair).issubset(market.active):
                raise ValueError("Select two active slots")
            population.freeze(pair, intervention["swap"], intervention["seed"])
            config = dict(config, mode="frozen")
        origin = dict(parent=source.name, tick=tick, chain=source.chain(tick).hex(),
                      parent_digest=source.snapshots()[tick], intervention=intervention)
        if market.clock_offset and market.local_tick == 0:
            origin["reset"] = dict(version="round2-full-memory-v1", offset=tick,
                                   opening_checksum=market.check(),
                                   parent_code_sha256=source.meta["environment"]["code_sha256"])
    metadata = dict(schema=SCHEMA, created=now(), config=config, origin=origin,
                    environment=environment(root), parameters_per_agent=population.parameter_count)
    if not market.auction_enabled:
        metadata["allocation"] = market.allocation_plan()
    resources.check()
    # A power loss while creating a run must not publish a half-created run.
    blob = Simulation(None, market, population).checkpoint()
    budget.require(int(len(blob) * 1.10) + 4 * MB)
    temporary = f"pending-{uuid4().hex}"
    with Store(root, temporary, create=metadata) as store:
        store.snapshot(market.tick, blob, population.digest())
        store.db.commit()
    store.path.rename(run_path(root, name))
    return metadata


def decode(store, tick):
    # Only load local, trusted experiment files. Checksums detect corruption.
    blob = store.load_snapshot(tick)
    offset = 8 + int.from_bytes(blob[:8], "little")
    market = pickle.loads(blob[8:offset])
    if market.tick != tick:
        raise ValueError("Wrong tick in checkpoint")
    if market.supply != store.config.get("supply", "legacy"):
        raise ValueError("Checkpoint supply mode mismatch")
    if not market.auction_enabled and market.allocation_plan() != store.meta.get("allocation"):
        raise ValueError("Checkpoint allocation plan mismatch")
    checksum = market.check()
    reset = (store.meta["origin"] or {}).get("reset")
    if reset and tick == store.start:
        # The parent's same-numbered record remains the last *memory* entry.
        # Only the child's opening checkpoint represents the new economy.
        if market.clock_offset != tick or reset["offset"] != tick or checksum != reset["opening_checksum"]:
            raise ValueError("Round 2 opening checkpoint mismatch")
    elif tick and checksum != store.read(tick)["checksum"]:
        raise ValueError("Checkpoint ledger mismatch")
    return market, blob[offset:]


def restore(store, tick, config=None):
    from .learner import Population
    torch = prepare(config or store.config)
    market, blob = decode(store, tick)
    population = Population(store.config)
    population.load(torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False))
    if population.digest() != store.snapshots()[tick]:
        raise ValueError(f"Policy/optimizer checkpoint mismatch at {tick}")
    return Simulation(store, market, population)


def differences(actual, expected, path=""):
    """Find a first differing field, including the magnitude for a float."""
    if actual == expected:
        return None
    if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
        key = next(k for k in actual if actual[k] != expected[k])
        return differences(actual[key], expected[key], f"{path}/{key}")
    if isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        i = next(i for i in range(len(actual)) if actual[i] != expected[i])
        return differences(actual[i], expected[i], f"{path}/{i}")
    if isinstance(actual, float) and isinstance(expected, float):
        return f"{path}, absolute difference {abs(actual - expected):.9g}"
    return path


def replay_learning(sim, end):
    start = sim.market.tick
    snapshots = sim.store.snapshots()
    updates = 0
    for expected in sim.store.records(start + 1, end):
        actual = sim.step()
        tick = sim.market.tick
        gradients = actual["training"].pop("gradients", None)
        if gradients is not None:
            stored = sim.store.db.execute("SELECT data FROM gradients WHERE t=?", (tick,)).fetchone()
            if not stored or stored[0] != gradients:
                raise ValueError(f"Gradient mismatch at {tick}")
        if actual != expected:
            raise ValueError(f"Learner replay diverged at tick {tick}, {differences(actual, expected)}")
        updates += bool(actual["training"])
        if tick in snapshots and sim.population.digest() != snapshots[tick]:
            raise ValueError(f"State mismatch at tick {tick}")
    return dict(start=start, end=end, exact=True, max_absolute_difference=0,
                updates=updates, checksum=sim.market.check(), digest=sim.population.digest())


def replay(store, kind="both", start=None, end=None):
    start = store.start if start is None else start
    end = store.latest() if end is None else end
    if start not in store.snapshots() or not start <= end <= store.latest():
        raise ValueError("Replay requires a saved starting checkpoint and a valid end")
    store.verify()
    results = {}
    if kind in ("actions", "both"):
        market, _ = decode(store, start)
        results["actions"] = replay_actions(market, store, end)
    if kind in ("learner", "both"):
        results["learner"] = replay_learning(restore(store, start), end)
    return results


@contextmanager
def pause_on_interrupt():
    requested = False

    def pause(*_):
        nonlocal requested
        requested = True

    previous = signal.signal(signal.SIGINT, pause)
    try:
        yield lambda: requested
    finally:
        signal.signal(signal.SIGINT, previous)


def advance(store, ticks, *, limits=None, deadline=None):
    """Recover a committed tail, then append batches. A budget is a session boundary."""
    if ticks < 0:
        raise ValueError("Specify a nonnegative number of ticks")
    cfg = store.config | (limits or {})
    budget = Budget(store.path.parent, cfg)
    resources = Resources(cfg)
    started = time.perf_counter()
    initial = store.latest()
    checkpoint = max(store.snapshots())
    sim = restore(store, checkpoint, cfg)
    if initial > checkpoint:
        store.verify_tail(checkpoint, initial)
        replay_learning(sim, initial)
    target = initial + ticks
    reserve = sim.reserve()
    updates = 0
    steps = 0
    logging_seconds = 0.0
    reason = "session budget"
    running = time.perf_counter()
    with pause_on_interrupt() as paused:
        while sim.market.tick < target:
            try:
                resources.check()
                budget.require(reserve + 4 * MB)
            except LimitReached as exc:
                reason = str(exc)
                break
            batch = min(cfg["commit_interval"], target - sim.market.tick,
                        cfg["checkpoint_interval"] - sim.market.tick % cfg["checkpoint_interval"])
            previous_updates, previous_steps = updates, steps
            try:
                for _ in range(batch):
                    if paused() or (deadline is not None and time.perf_counter() >= deadline):
                        reason = "pause" if paused() else "calibration deadline"
                        break
                    record = sim.step()
                    tick = sim.market.tick
                    begin_log = time.perf_counter()
                    encoded = store.encode(record)
                    payload = sum(len(x) for x in encoded if x)
                    if payload > MB // 4 or tick % 8 == 1:
                        budget.require(reserve + 4 * MB + payload * 2)
                    store.append(tick, encoded)
                    logging_seconds += time.perf_counter() - begin_log
                    updates += bool(record["training"])
                    steps += len(record["training"].get("agents", {}))
                    if cfg["rate"]:
                        due = running + (tick - initial) / cfg["rate"]
                        time.sleep(max(0, due - time.perf_counter()))
                begin_log = time.perf_counter()
                if sim.market.tick % cfg["checkpoint_interval"] == 0:
                    sim.save(budget)
                store.db.commit()
                logging_seconds += time.perf_counter() - begin_log
            except LimitReached as exc:
                store.db.rollback()
                updates, steps = previous_updates, previous_steps
                reason = str(exc)
                sim = restore(store, max(store.snapshots()), cfg)
                replay_learning(sim, store.latest())
                break
            except BaseException:
                store.db.rollback()
                raise
            if reason != "session budget":
                break
        try:
            begin_log = time.perf_counter()
            sim.save(budget)
            store.db.commit()
            logging_seconds += time.perf_counter() - begin_log
        except LimitReached as exc:
            store.db.rollback()
            reason = str(exc)
    seconds = time.perf_counter() - started
    completed = store.latest() - initial
    return dict(name=store.name, start=initial, end=store.latest(), ticks=completed,
                last_checkpoint=max(store.snapshots()), stopped=reason, updates=updates,
                optimizer_steps=steps, checksum=sim.market.check(), seconds=seconds,
                ticks_per_second=completed / seconds, logging_seconds=logging_seconds,
                updates_per_second=updates / seconds, sizes=store.sizes())
