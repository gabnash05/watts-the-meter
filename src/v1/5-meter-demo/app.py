"""Serve the local meter-reading upload demo."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from predict_meter import MAX_BYTES, REFERENCE, predict_meter

PAGE = Path(__file__).with_name("index.html")
GPU = Lock()


class DemoHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status, data):
        self.reply(status, "application/json; charset=utf-8", json.dumps(data).encode("utf-8"))

    def do_GET(self):
        if urlsplit(self.path).path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/read":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            query = parse_qs(url.query, keep_blank_values=True)
            value = query.get("decimals", [""])[0]
            if value not in ("", "0", "1", "2", "3"):
                raise ValueError("Decimal places must be unspecified or 0 to 3.")
            crop = query.get("crop", [None])[0]
            try:
                crop = tuple(map(float, crop.split(","))) if crop is not None else None
            except ValueError as exc:
                raise ValueError("Draw a rectangle around the meter digits.") from exc
        except ValueError as exc:
            self.json_reply(400, {"error": str(exc)})
            return
        if not 0 < length <= MAX_BYTES:
            self.json_reply(413, {"error": "Choose a photo up to 20 MiB."})
            return
        if not GPU.acquire(blocking=False):
            self.json_reply(409, {"error": "A photo is already being read. Try again when it finishes."})
            return
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("The upload was incomplete. Try again.")
            result = predict_meter(data, places=int(value) if value else None,
                                   review=self.server.review, include_images=True, manual_crop=crop)
        except (ValueError, TimeoutError) as exc:
            self.json_reply(400, {"error": str(exc) or "The upload timed out. Try again."})
        except (OSError, KeyError, RuntimeError) as exc:
            self.log_error("%s", exc)
            self.json_reply(500, {"error": "The models could not run. Check the demo terminal for details."})
        else:
            self.json_reply(200, result)
        finally:
            GPU.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--review", type=Path, default=REFERENCE)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), DemoHandler) as server:
        server.review = args.review
        print(f"Open http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
