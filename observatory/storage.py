"""Append-only SQLite batches and immutable, history-referencing checkpoints."""

from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3

import msgpack
import zstandard as zstd
from filelock import FileLock

SCHEMA = 1
MB = 1_000_000
GB = 1000 * MB
DATABASE = "history.sqlite"
SCHEMA_SQL = """
CREATE TABLE metadata(info TEXT NOT NULL);
CREATE TABLE ticks(t INTEGER PRIMARY KEY, body BLOB NOT NULL, chain BLOB NOT NULL);
CREATE TABLE pages(t INTEGER PRIMARY KEY, projection BLOB NOT NULL);
CREATE TABLE snapshots(t INTEGER PRIMARY KEY, state BLOB NOT NULL, sha BLOB NOT NULL,
                       chain BLOB NOT NULL, digest TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE gradients(t INTEGER PRIMARY KEY, data BLOB NOT NULL);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


def data_root(path=None):
    return Path(path or os.getenv("OBSERVATORY_RUNS", "runs")).expanduser().resolve()


def run_path(root, name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}", name) or name.endswith("."):
        raise ValueError("Use a simple run name (letters, digits, dot, dash or underscore)")
    path = root / name
    if path.resolve().parent != root:
        raise ValueError("Run must be directly inside the data directory")
    return path


def writer(root):
    root.mkdir(parents=True, exist_ok=True)
    return FileLock(root / ".writer.lock", timeout=0)


def directory_size(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


class LimitReached(RuntimeError):
    """The current commit would consume the protected reserve."""


class Budget:
    def __init__(self, root, config):
        self.root = root
        self.limit = int(config["budget_gb"] * GB)
        self.floor = int(config["floor_gb"] * GB)

    def require(self, additional):
        used = directory_size(self.root)
        free = shutil.disk_usage(self.root).free
        if used + additional > self.limit:
            raise LimitReached(f"Run-data budget {self.limit:,} B, using {used:,} B, "
                               f"need {additional:,} B including reserves. Increase --budget-gb.")
        if free - additional < self.floor:
            raise LimitReached(f"Free-space floor {self.floor:,} B, available {free:,} B, "
                               f"need {additional:,} B including reserves. Free space on this drive.")


def pack(value):
    return msgpack.packb(value, use_bin_type=True)


def unpack(blob):
    return msgpack.unpackb(blob, raw=False, strict_map_key=False)


def compact(record):
    # One shared anonymous pre-execution book. Ownership is the intersection
    # with the private order IDs already present in each account snapshot.
    data = record.copy()
    public = data.pop("public")
    data["agents"] = {}
    training = data["training"].copy()
    gradients = training.pop("gradients", None)
    data["training"] = training
    book = None
    for slot, original in record["agents"].items():
        agent = original.copy()
        private = original["private"].copy()
        view = agent["view"]
        focus = agent["decision"]["focus"]
        current = private.get("secondary", view if focus == "secondary" else None)
        if current is not None and book is None:
            book = [{k: v for k, v in row.items() if k != "mine"} for row in current["book"]]
        if "secondary" in private:
            private["secondary"] = {"last": current["last"]}
        if focus == "secondary":
            agent["view"] = {"last": current["last"]}
        elif focus.endswith("_history"):
            agent["view"] = {k: v for k, v in view.items() if k != "records"}
        agent["private"] = private
        data["agents"][slot] = agent
    data["shared_book"] = book
    return data, public, gradients


def chain_digest(previous, body, public, gradients):
    digest = hashlib.sha256(previous)
    for blob in (body, public, gradients or b""):
        digest.update(len(blob).to_bytes(8, "little"))
        digest.update(blob)
    return digest.digest()


class Store:
    def __init__(self, root, name, *, create=None, writable=False):
        self.name = name
        self.path = run_path(root, name)
        db = self.path / DATABASE
        if create is not None:
            self.path.mkdir()
        elif not db.is_file():
            raise FileNotFoundError(f"Unknown run {name}")
        if writable or create is not None:
            self.db = sqlite3.connect(db, timeout=15)
        else:
            self.db = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)
        self.parent = None
        self.compress = zstd.ZstdCompressor(level=2, write_checksum=True).compress
        self.decompress = zstd.ZstdDecompressor().decompress
        self.projection = lru_cache(maxsize=2048)(self._projection)
        self.cached = lru_cache(maxsize=80)(self.read)
        try:
            self.db.execute("PRAGMA cache_size=-8192")
            self.db.execute("PRAGMA synchronous=EXTRA")
            if create is not None:
                self.db.executescript(SCHEMA_SQL)
                self.db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(create),))
                self.db.commit()
            elif not writable:
                self.db.execute("PRAGMA query_only=ON")
            self.meta = json.loads(self.db.execute("SELECT info FROM metadata").fetchone()[0])
            if self.meta["schema"] != SCHEMA:
                raise ValueError("Unsupported run schema")
            self.config = self.meta["config"]
            origin = self.meta["origin"]
            self.start = origin["tick"] if origin else 0
            if origin:
                self.parent = Store(root, origin["parent"])
                if self.parent.chain(self.start).hex() != origin["chain"]:
                    raise ValueError("Parent history mismatch")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.cached.cache_clear()
        self.projection.cache_clear()
        if self.parent:
            self.parent.close()
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def latest(self):
        return self.db.execute("SELECT max(t) FROM ticks").fetchone()[0] or self.start

    def chain(self, t):
        if t <= self.start:
            return self.parent.chain(t) if self.parent else bytes(32)
        return self.db.execute("SELECT chain FROM ticks WHERE t=?", (t,)).fetchone()[0]

    def _projection(self, tick):
        if tick <= self.start and self.parent:
            return self.parent.projection(tick)
        row = self.db.execute("SELECT projection FROM pages WHERE t=?", (tick,)).fetchone()
        if not row:
            raise KeyError(f"Missing archive tick {tick}")
        return unpack(row[0])

    def page(self, venue, start, length, as_of):
        if venue == "auction" and self.config.get("supply", "legacy") != "legacy":
            raise ValueError("Auction history is disabled")
        if (type(start) is not int or type(length) is not int or start < 1 or
                not 0 <= length <= 20 or start + length - 1 > as_of):
            raise ValueError("Archive range outside the observation boundary")
        return {"as_of": as_of, "start": start,
                "records": [self.projection(t)[venue] for t in range(start, start + length)]}

    def read(self, tick):
        if tick <= self.start and self.parent:
            return self.parent.read(tick)
        row = self.db.execute("SELECT body FROM ticks WHERE t=?", (tick,)).fetchone()
        if not row:
            raise KeyError(f"Unknown tick {tick}")
        record = unpack(self.decompress(row[0]))
        record["public"] = self.projection(tick)
        book = record.pop("shared_book")
        for agent in record["agents"].values():
            focus = agent["decision"]["focus"]
            private = agent["private"]
            if focus == "secondary" or "secondary" in private:
                owned = {order["order"] for order in private["orders"]}
                rows = [dict(order, mine=order["order"] in owned) for order in book]
                if "secondary" in private:
                    private["secondary"]["book"] = rows
                if focus == "secondary":
                    agent["view"]["book"] = rows
            if focus.endswith("_history"):
                view = agent["view"]
                agent["view"] = self.page(focus.removesuffix("_history"), view["start"],
                                          agent["decision"]["length"], view["as_of"])
        return record

    def records(self, start=1, end=None):
        stop = self.latest() if end is None else end
        for tick in range(start, stop + 1):
            yield self.read(tick)

    def compact_records(self, start=1, end=None):
        """Stream measurements without expanding observation references."""
        stop = self.latest() if end is None else end
        if self.parent and start <= self.start:
            yield from self.parent.compact_records(start, min(stop, self.start))
        # Bound read-lock duration when the live dashboard follows a writer.
        for first in range(max(start, self.start + 1), stop + 1, 64):
            last = min(first + 63, stop)
            rows = self.db.execute("SELECT body FROM ticks WHERE t BETWEEN ? AND ? ORDER BY t",
                                   (first, last)).fetchall()
            if len(rows) != last - first + 1:
                raise ValueError(f"Incomplete history between {first} and {last}")
            for tick, (body,) in enumerate(rows, first):
                record = unpack(self.decompress(body))
                if record["tick"] != tick:
                    raise ValueError(f"Misindexed record at {tick}")
                yield record

    def encode(self, record):
        data, public, gradients = compact(record)
        return self.compress(pack(data)), pack(public), gradients

    def append(self, tick, blobs):
        if tick != self.latest() + 1:
            raise ValueError("Noncontiguous history")
        body, public, gradients = blobs
        chain = chain_digest(self.chain(tick - 1), *blobs)
        self.db.execute("INSERT INTO ticks VALUES (?,?,?)", (tick, body, chain))
        self.db.execute("INSERT INTO pages VALUES (?,?)", (tick, public))
        if gradients:
            self.db.execute("INSERT INTO gradients VALUES (?,?)", (tick, gradients))

    def snapshot(self, tick, blob, digest):
        if self.latest() != tick:
            raise ValueError("Checkpoint does not match the end of history")
        self.db.execute("INSERT INTO snapshots VALUES (?,?,?,?,?,?)",
                        (tick, blob, hashlib.sha256(blob).digest(), self.chain(tick), digest, now()))

    def snapshots(self):
        return dict(self.db.execute("SELECT t,digest FROM snapshots ORDER BY t"))

    def load_snapshot(self, tick):
        row = self.db.execute("SELECT state,sha,chain FROM snapshots WHERE t=?", (tick,)).fetchone()
        if not row or hashlib.sha256(row[0]).digest() != row[1] or self.chain(tick) != row[2]:
            raise ValueError(f"Missing or corrupt checkpoint at {tick}")
        return row[0]

    def verify_tail(self, start, latest):
        previous = self.chain(start)
        for tick in range(start + 1, latest + 1):
            row = self.db.execute("""SELECT body, projection, data, chain FROM ticks
                                     JOIN pages USING(t) LEFT JOIN gradients USING(t)
                                     WHERE t=?""", (tick,)).fetchone()
            if not row or chain_digest(previous, *row[:3]) != row[3]:
                raise ValueError(f"History integrity failure at tick {tick}")
            previous = row[3]

    def verify(self):
        if self.parent:
            self.parent.verify()
        if self.db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Database integrity failure")
        self.verify_tail(self.start, self.latest())
        for tick in self.snapshots():
            self.load_snapshot(tick)

    def sizes(self):
        def total(table, field):
            return self.db.execute(f"SELECT coalesce(sum(length({field})),0) FROM {table}").fetchone()[0]
        logs = total("ticks", "body") + total("pages", "projection")
        gradients = total("gradients", "data")
        checkpoints = dict(self.db.execute("SELECT t,length(state) FROM snapshots"))
        size = directory_size(self.path)
        count = self.latest() - self.start
        return dict(directory_bytes=size, tick_bytes=logs, gradient_bytes=gradients,
                    checkpoint_bytes=checkpoints, bytes_per_tick=logs / count if count else None,
                    index_and_metadata_bytes=size - logs - gradients - sum(checkpoints.values()),
                    learner_delta_bytes=0)


def export_run(store, target, budget):
    """Portable directory with a consistent copy of every referenced database."""
    target = Path(target).resolve()
    if target.exists():
        raise FileExistsError(target)
    lineage = []
    current = store
    while current:
        lineage.append(current)
        current = current.parent
    required = sum(directory_size(s.path) for s in lineage) + 4 * MB
    budget.require(required)
    target.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target.parent).free < required + budget.floor:
        raise LimitReached("Export would breach the free-space floor")
    target.mkdir()
    for source in reversed(lineage):
        out = target / source.name
        out.mkdir()
        with closing(sqlite3.connect(out / DATABASE)) as destination:
            source.db.backup(destination)
        with Store(target, source.name) as copy:
            copy.verify()
