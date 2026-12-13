"""Serve only the verified journal on loopback under its project prefix."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
from build import PREFIX, render, output


def serve(port):
    pages = render()
    output(pages, check_only=True)
    paths = {PREFIX + "/" + name.removesuffix("index.html"): data for name, data in pages.items()}

    class Preview(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
                return self.send_error(403)
            path = urlsplit(self.path).path
            if path not in paths:
                if path + "/" in paths:
                    self.send_response(301)
                    self.send_header("Location", path + "/")
                    self.end_headers()
                    return
                return self.send_error(404)
            content = paths[path]
            mime = "text/html"
            if path.endswith(".css"):
                mime = "text/css"
            elif path.endswith(".svg"):
                mime = "image/svg+xml"
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", port), Preview) as server:
        server.timeout = 5
        print(f"http://127.0.0.1:{server.server_port}{PREFIX}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8042)
    serve(parser.parse_args().port)
