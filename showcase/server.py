"""Serve React locally and keep the selected meter models warm."""
import argparse
import io
import json
import mimetypes
from collections import OrderedDict
from secrets import token_urlsafe
import os
import queue
import re
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from explain import reader_occlusion
from library import LOCAL, ROOT, catalog, defaults, examples, PARSEQ_READERS, SHARED_DETECTOR

HERE = Path(__file__).resolve().parent
TEMP_DIR = LOCAL / "showcase" / "tmp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP_DIR)
for name in ("TEMP", "TMP", "TMPDIR"):
    os.environ[name] = str(TEMP_DIR)

sys.path.insert(0, str(ROOT / "src/v1/5-meter-demo"))
from predict_meter import MAX_BYTES, load_photo, preview
from math import ceil, floor
from PIL import Image

DIST = HERE / "dist"
PHOTO_TTL = 15 * 60
PHOTO_LIMIT = 4


class Worker:
    def __init__(self, stage, key, path):
        self.key = key
        parseq_reader = stage == "reader" and key in PARSEQ_READERS
        runtime = "detector" if parseq_reader else stage
        executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        python = LOCAL / f"training/{runtime}-env" / executable
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        if parseq_reader:
            env.update(PYTHONPATH=str(LOCAL / "v3/vendor"), TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                       MPLCONFIGDIR=str(LOCAL / "v3/matplotlib"), PYTHONUTF8="1")
        self.process = subprocess.Popen(
            [str(python), "-Bu", str(HERE / "worker.py"), stage, str(path), key],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", errors="replace",
            env=env)
        self.messages = queue.Queue()
        threading.Thread(target=self.listen, daemon=True).start()
        try:
            if self.receive(timeout=180) != {"ready": True}:
                raise RuntimeError("Unexpected startup response.")
        except Exception:
            self.close()
            raise

    def listen(self):
        for line in self.process.stdout:
            if line.startswith("@showcase "):
                self.messages.put(line[len("@showcase "):])
        self.messages.put(None)

    def receive(self, timeout=120):
        try:
            message = self.messages.get(timeout=timeout)
        except queue.Empty as exc:
            raise RuntimeError("Model timed out. Apply settings to reload.") from exc
        if message is None:
            raise RuntimeError("Model stopped. Check the terminal and reapply settings.")
        return json.loads(message)

    def request(self, payload):
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        return self.receive()

    def run(self, path):
        return self.request(str(path))

    def explain(self, path, target, position=None):
        result = self.request({"path": str(path), "target": target, "position": position})
        if "error" in result:
            raise ValueError(result["error"])
        return result["map"]

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()


class Pipeline:
    def __init__(self):
        self.lock = threading.Lock()
        self.workers = {}
        self.active = {}
        self.state = {"phase": "Loading models"}
        self.samples = examples()
        self.models = {}
        self.extra_detectors = {}
        self.photos = OrderedDict()

    @staticmethod
    def close_workers(workers):
        for worker in workers.values():
            worker.close()
        workers.clear()

    def close(self):
        self.close_workers(self.workers)
        self.close_workers(self.extra_detectors)
        self.active.clear()

    def configure(self, choice, models):
        self.state = {"phase": "Loading models"}
        self.models = models
        try:
            for stage, key in choice.items():
                if self.active.get(stage) == key and stage in self.workers:
                    continue
                if stage in self.workers:
                    self.workers.pop(stage).close()
                self.active.pop(stage, None)
                if key not in models[stage]:
                    raise RuntimeError(f"No available {stage}. Check the local training outputs.")
                if stage == "detector":
                    self.close_workers(self.extra_detectors)
                self.workers[stage] = Worker(stage, key, models[stage][key])
                self.active[stage] = key
            self.state = {"phase": "Ready"}
        except Exception as exc:
            traceback.print_exc()
            self.state = {"phase": "Model unavailable", "error": str(exc)}

    def detector(self, utility):
        active = self.active["detector"]
        current = self.workers["detector"]
        if active == SHARED_DETECTOR or not utility or (utility == "electricity" and active != "v3/water"):
            return current
        key = f"v3/{utility}"
        if utility == "water" and active.startswith("v2/") and key not in self.models["detector"]:
            return current
        if key not in self.models["detector"]:
            raise ValueError(f"{utility.title()} model unavailable. Try the other meter type.")
        path = self.models["detector"][key]
        if path == self.models["detector"][active]:
            return current
        if key not in self.extra_detectors:
            self.extra_detectors[key] = Worker("detector", key, path)
        return self.extra_detectors[key]

    def prune_photos(self):
        now = time.monotonic()
        while self.photos and next(iter(self.photos.values()))[0] <= now - PHOTO_TTL:
            self.photos.popitem(last=False)

    def lookup_photo(self, photo_id):
        self.prune_photos()
        entry = self.photos.get(photo_id)
        return entry[1] if entry else None

    def remember_photo(self, data):
        self.prune_photos()
        photo_id = token_urlsafe(18)
        self.photos[photo_id] = (time.monotonic(), data)
        if len(self.photos) > PHOTO_LIMIT:
            self.photos.popitem(last=False)
        return photo_id

    @staticmethod
    def detector_frame(photo, path):
        frame = photo
        if max(photo.size) > 1600:
            ratio = 1600 / max(photo.size)
            frame = photo.resize(tuple(max(1, round(side * ratio)) for side in photo.size),
                                 Image.Resampling.BILINEAR)
        frame.save(path, quality=92, subsampling=0)
        return frame

    def explain(self, data, stage, utility, box, model, digits, position):
        photo = load_photo(data)
        worker = self.detector(utility) if stage == "detector" else self.workers["reader"]
        if worker.key != model:
            raise ValueError("The model changed. Reread the photo before generating a heatmap.")
        if not re.fullmatch(r"[0-9]+,[0-9]+,[0-9]+,[0-9]+", box):
            raise ValueError("Choose a valid prediction crop.")
        left, top, right, bottom = map(int, box.split(","))
        if not (0 <= left < right <= photo.width and 0 <= top < bottom <= photo.height):
            raise ValueError("Keep the crop inside the photo.")
        if stage == "reader" and not re.fullmatch(r"[0-9]{1,32}", digits):
            raise ValueError("A readable prediction is required.")
        if position is not None:
            if (stage != "reader" or model not in PARSEQ_READERS or
                    not re.fullmatch(r"[0-9]{1,2}", position) or int(position) >= len(digits)):
                raise ValueError("Choose a valid digit position for this reader.")
            position = int(position)
        with tempfile.TemporaryDirectory() as folder:
            if stage == "detector":
                path = Path(folder) / "detector.jpg"
                frame = self.detector_frame(photo, path)
                target = [left * frame.width / photo.width, top * frame.height / photo.height,
                          right * frame.width / photo.width, bottom * frame.height / photo.height]
                return worker.explain(path, target)
            crop = photo.crop((left, top, right, bottom))
            if model not in PARSEQ_READERS:
                return reader_occlusion(crop, worker.run, digits, folder)
            path = Path(folder) / "crop.png"
            crop.save(path, compress_level=1)
            return worker.explain(path, digits, position)

    def read(self, data, crop_box=None, utility=None, include_photo=True, mode="read", timings=None, *, include_crop=True):
        started = time.perf_counter()
        timings = {} if timings is None else timings
        photo = load_photo(data)
        timings["decode"] = time.perf_counter() - started
        if mode == "recognize":
            crop_box = f"0,0,{photo.width},{photo.height}"
        if crop_box is not None:
            if not re.fullmatch(r"[0-9]+,[0-9]+,[0-9]+,[0-9]+", crop_box):
                raise ValueError("Choose a valid crop rectangle.")
            box = list(map(int, crop_box.split(",")))
            left, top, right, bottom = box
            if not (0 <= left < right <= photo.width and 0 <= top < bottom <= photo.height):
                raise ValueError("Keep the crop inside the photo.")
        else:
            box = None
        crop = None
        digits = None
        recognition = {}
        with tempfile.TemporaryDirectory() as temp:
            phase = time.perf_counter()
            detector = self.detector(utility) if crop_box is None else None
            try:
                if detector is not None:
                    image = Path(temp) / "detector.jpg"
                    frame = self.detector_frame(photo, image)
                    detected = detector.run(image)
                    if detected:
                        sx, sy = photo.width / frame.width, photo.height / frame.height
                        left, top, right, bottom = [value * scale for value, scale in
                                                    zip(detected["box"], (sx, sy, sx, sy))]
                        box = [max(0, floor(left)), max(0, floor(top)),
                               min(photo.width, ceil(right)), min(photo.height, ceil(bottom))]
                        if box[0] >= box[2] or box[1] >= box[3]:
                            box = None
                    timings["detect"] = time.perf_counter() - phase
                if box is not None and mode != "detect":
                    phase = time.perf_counter()
                    crop = photo.crop(box)
                    image = Path(temp) / "crop.png"
                    crop.save(image, compress_level=1)
                    recognition = self.workers["reader"].run(image)
                    raw = recognition["raw"]
                    pattern = r"[0-9]{5,6}" if self.active["reader"].startswith("v2/") else r"[0-9]+"
                    if re.fullmatch(pattern, raw):
                        digits = raw
                    timings["ocr"] = time.perf_counter() - phase
            except Exception:
                self.close()
                self.state = {"phase": "Model unavailable", "error": "Reapply settings to reload the models."}
                raise
        seconds = time.perf_counter() - started
        phase = time.perf_counter()
        result = {"digits": digits, "box": box, "size": photo.size,
                  "crop": preview(crop) if include_crop and crop is not None else None, "seconds": seconds,
                  "confidence": recognition.get("score") if digits else None,
                  "digitScores": recognition.get("digitScores") if digits else None,
                  "readerModel": self.active.get("reader") if digits else None,
                  "detectorModel": detector.key if detector is not None and box else None}
        if include_photo:
            result["photo"] = preview(photo)
        timings["preview"] = time.perf_counter() - phase
        return result

class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload, mime="application/json", cache="no-store"):
        if mime == "application/json":
            payload = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        if getattr(self, "timings", None):
            self.send_header("Server-Timing", ", ".join(
                f"{name};dur={seconds * 1000:.2f}" for name, seconds in self.timings.items()))
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/settings":
            models = catalog()
            self.reply(200, {**app.state, "active": dict(app.active), "defaults": defaults(models),
                             "choices": {s: list(rows) for s, rows in models.items()},
                             "samples": list(app.samples),
                             "sampleUtilities": {name: photo.utility for name, photo in app.samples.items()},
                             "sampleDisplayTypes": {name: photo.display_type for name, photo in app.samples.items()
                                                    if photo.display_type}})
        elif path.startswith("/api/sample/"):
            sample = app.samples.get(unquote(path.removeprefix("/api/sample/")))
            if sample is None:
                return self.reply(404, {"error": "Test photo unavailable."})
            try:
                image = load_photo(sample.path.read_bytes())
                full_size = parse_qs(urlsplit(self.path).query).get("size") == ["full"]
                if not full_size:
                    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                with io.BytesIO() as preview:
                    image.save(preview, format="JPEG", quality=95 if full_size else 85)
                    return self.reply(200, preview.getvalue(), "image/jpeg", "private, max-age=3600")
            except (OSError, ValueError):
                return self.reply(404, {"error": "Test photo preview unavailable."})
        elif path == "/" or re.fullmatch(r"/assets/[A-Za-z0-9._-]+\.(?:css|js|woff2?)", path):
            asset = DIST / ("index.html" if path == "/" else path.lstrip("/"))
            if asset.is_file():
                mime = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
                self.reply(200, asset.read_bytes(), mime,
                           "no-cache" if path == "/" else "public, max-age=31536000, immutable")
            else:
                self.reply(503 if path == "/" else 404, {"error": "Run showcase/start.ps1 on Windows or bash showcase/setup.sh on Linux or macOS."})
        else:
            self.reply(404, {"error": "Unknown page."})

    def do_POST(self):
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.reply(403, {"error": "Use the showcase page to submit a photo."})
        locked = False
        try:
            route = urlsplit(self.path)
            params = parse_qs(route.query, keep_blank_values=True)
            if any(len(params.get(name, [])) > 1 for name in ("crop", "photo", "utility")):
                raise ValueError("Choose one photo, crop, and meter type.")
            crop = params.get("crop", [None])[0]
            utility = params.get("utility", [None])[0]
            photo_id = params.get("photo", [None])[0]
            if utility not in (None, "electricity", "water"):
                raise ValueError("Choose electricity or water.")
            is_explain = route.path == "/api/explain"
            is_upload = route.path == "/api/read"
            mode = {"/api/detect": "detect", "/api/recognize": "recognize"}.get(route.path, "read")
            is_sample = route.path.startswith("/api/sample/")
            self.timings = {}
            received = time.perf_counter()
            if is_explain:
                stage = params.get("stage", [""])[0]
                if stage not in ("detector", "reader") or not crop:
                    raise ValueError("Choose a detector or reader prediction.")
                sample_id = params.get("sample", [None])[0]
                if sample_id is not None:
                    sample = app.samples.get(sample_id)
                    if sample is None:
                        return self.reply(404, {"error": "Test photo unavailable."})
                    utility = utility or sample.utility
                    data = sample.path.read_bytes()
                else:
                    data = self.body(MAX_BYTES)
            elif mode != "read":
                if photo_id or crop:
                    raise ValueError("Send image bytes for this operation.")
                data = self.body(MAX_BYTES)
            elif route.path == "/api/settings":
                data = self.body(8192)
            elif is_upload:
                data = None if photo_id else self.body(MAX_BYTES)
            elif is_sample:
                sample = app.samples.get(route.path.removeprefix("/api/sample/"))
                if sample is None:
                    return self.reply(404, {"error": "Test photo unavailable."})
                utility = utility or sample.utility
                data = sample.path.read_bytes()
            else:
                return self.reply(404, {"error": "Unknown action."})
            self.timings["receive"] = time.perf_counter() - received
            locked = app.lock.acquire(blocking=False)
            if not locked:
                return self.reply(409, {"error": "Meter reader busy. Try again."})
            if route.path == "/api/settings":
                models = catalog()
                choice = json.loads(data)
                if not isinstance(choice, dict) or set(choice) != set(models) or any(
                        not isinstance(k, str) or k not in models[s] for s, k in choice.items()):
                    raise ValueError("Select an available detector and reader.")
                app.configure(choice, models)
                code, payload = (200 if app.state["phase"] == "Ready" else 503), app.state
            else:
                if app.state["phase"] != "Ready":
                    return self.reply(503, {"error": "Meter reader unavailable. Open Settings to reload."})
                if is_explain:
                    payload = app.explain(data, stage, utility, crop, params.get("model", [""])[0],
                                          params.get("digits", [""])[0], params.get("position", [None])[0])
                    app.lock.release()
                    locked = False
                    return self.reply(200, payload)
                if is_upload and photo_id:
                    data = app.lookup_photo(photo_id)
                    if data is None:
                        return self.reply(410, {"error": "Photo expired."})
                live_frame = is_upload and params.get("preview") == ["live"] and not photo_id
                include_photo = is_sample or (is_upload and not photo_id and params.get("preview") not in (["local"], ["live"]))
                # Older clients still expect a crop on every live response.
                skip_crop = live_frame and params.get("cropPreview") == ["0"]
                result = app.read(data, crop, utility, include_photo, mode, self.timings,
                                  include_crop=not skip_crop)
                if is_upload and not live_frame:
                    result["photoId"] = photo_id or app.remember_photo(data)
                code, payload = 200, result
            app.lock.release()
            locked = False
            self.reply(code, payload)
        except (ValueError, TimeoutError) as exc:
            self.reply(400, {"error": str(exc)})
        except Exception:
            traceback.print_exc()
            self.reply(500, {"error": "Could not read the photo. Check model settings."})
        finally:
            if locked:
                app.lock.release()

    def body(self, limit):
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n <= limit:
            raise ValueError("Empty or oversized request. Photos may be up to 20 MiB.")
        self.connection.settimeout(30)
        data = self.rfile.read(n)
        if len(data) != n:
            raise ValueError("Incomplete upload.")
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cert", help="PEM certificate trusted by the camera device")
    parser.add_argument("--key", help="PEM private key")
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key must be supplied together")
    app = Pipeline()
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    if args.cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(args.cert, args.key)
        # Let each request thread handle its own TLS handshake and idle timeout.
        Handler.timeout = 30
        server.socket = tls.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)

    def start():
        with app.lock:
            models = catalog()
            app.configure(defaults(models), models)
    threading.Thread(target=start, daemon=True).start()
    scheme = "https" if args.cert else "http"
    print(f"Meter showcase at {scheme}://{args.bind}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with app.lock:
            app.close()
