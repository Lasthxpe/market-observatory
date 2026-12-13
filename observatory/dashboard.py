"""Read-only HTTP view of committed research data. No simulator or learner imports."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit


_STATIC = Path(__file__).with_name("static")
_FILES = {
    "/": ("index.html", "text/html"),
    "/dashboard.css": ("dashboard.css", "text/css"),
    "/dashboard.js": ("dashboard.js", "text/javascript"),
}


class Replay:
    def __init__(self, store):
        self.store = store
        self.frames = {}

    def info(self):
        return {
            "name": self.store.name,
            "latest": self.store.latest(),
            "config": self.store.config,
            "seed": str(self.store.config["seed"]),  # Preserve 63-bit seeds in browsers.
            "origin": self.store.meta.get("origin"),
        }

    @staticmethod
    def _frame(record):
        return {
            "tick": record["tick"],
            "cash": [b["cash"] for b in record["balances"]],
            "units": [b["units"] for b in record["balances"]],
            "last": record["last"],
            "trades": [e for e in record["events"] if e["type"] == "trade"],
            "auctions": [e for e in record["events"] if e["type"] in ("open", "raise", "close")],
            "updates": record["training"].get("agents", {}),
        }

    def seek(self, tick):
        if not 1 <= tick <= self.store.latest():
            raise ValueError("Tick outside the committed range")
        source = self.store
        while source.parent and tick <= source.start:
            source = source.parent
        selected = self.store.read(tick)
        # A seek into an older economy is valid, but one chart window must
        # never bridge a ledger reset or count its old trades and updates.
        start = max(tick - selected.get("local_tick", tick) + 1, tick - 127)
        # Retain only the overlapping part of the previous chart window.
        frames = {t: f for t, f in self.frames.items() if start <= t <= tick}
        for first, last in ((start, min(frames, default=start) - 1),
                            (max(frames, default=start - 1) + 1, tick)):
            if first <= last:
                for record in self.store.compact_records(first, last):
                    frames[record["tick"]] = self._frame(record)
        self.frames = frames
        return {
            "source": source.name,
            "mode": source.config["mode"],
            "record": selected,
            "frames": [frames[t] for t in range(start, tick + 1)],
        }


def serve(store, port=8765):
    replay = Replay(store)

    class Handler(BaseHTTPRequestHandler):
        # HTTPServer keeps all store access on the thread owning the connection.
        timeout = 2

        def log_message(self, *_):
            pass

        def do_GET(self):
            host = self.headers.get("Host", "").partition(":")[0]
            if host not in ("localhost", "127.0.0.1"):
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            try:
                if path in _FILES:
                    filename, mime = _FILES[path]
                    body = (_STATIC / filename).read_bytes()
                elif path == "/api/run" or path.startswith("/api/tick/"):
                    data = replay.info() if path == "/api/run" else replay.seek(int(path[10:]))
                    body = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
                    mime = "application/json"
                else:
                    self.send_error(404)
                    return
            except ValueError as exc:
                self.send_error(400, explain=str(exc))
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError):
                pass  # A newer seek can supersede this one.

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Market Observatory at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
