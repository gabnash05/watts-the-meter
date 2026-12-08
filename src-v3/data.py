"""Shared paths, manifest helpers and deterministic evaluation samples."""
from hashlib import file_digest, sha256
import json
from pathlib import Path
from random import Random

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local-data"
WORK = LOCAL / "v3"
ELECTRIC = LOCAL / "prepared-clean"
WATER = LOCAL / "dryad-v2"
SEED = 173


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pixels(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return rgb.size, sha256(rgb.tobytes()).digest()


def water_rows(split):
    return read_json(WATER / "detection-clean/manifest.json")[{"valid": "val"}.get(split, split)]


def water_samples(split, count):
    rows = water_rows(split)
    if split == "valid":
        old_train = {
            row["member"] for row in json_lines(ELECTRIC / "localization-dryad/manifest.jsonl")
            if row["source"] == "dryad" and row["split"] == "train"
        }
        rows = [row for row in rows if row["photo_member"] not in old_train]
    rows = sorted(rows, key=lambda row: row["id"])
    Random(SEED).shuffle(rows)
    unique = set()
    sampled = []
    for row in rows:
        key = pixels(WATER / "detection-clean" / row["image"])
        if key in unique:
            continue
        unique.add(key)
        sampled.append(row)
        if len(sampled) == count:
            return sampled
    raise ValueError(f"Only {len(sampled)} unique Dryad {split} photos available")


def xyxy(box):
    x, y, w, h = box
    return x, y, x + w, y + h
