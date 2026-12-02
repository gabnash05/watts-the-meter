"""Create reproducible detector and reader inputs from the reviewed meter datasets."""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / ".local-data" / "training"
RUNS = Path(os.environ.get("WATTS_TRAINING_RUNS", TRAINING / "runs")).resolve()
CLEAN = ROOT / ".local-data" / "prepared-clean"
DETECTORS = ("localization", "localization-dryad")
SPLITS = ("train", "valid", "test")
SEED = 173


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def convert_xywh(box, width, height):
    left, top, w, h = box
    if not (0 <= left < left + w <= width and 0 <= top < top + h <= height):
        raise ValueError(f"Invalid COCO box: {box} for {width} × {height}")
    return ((left + w / 2) / width, (top + h / 2) / height, w / width, h / height)


def detector_rows(source):
    manifest = read_rows(source / "manifest.jsonl")
    by_path = {row["image"]: row for row in manifest}
    if len(by_path) != len(manifest):
        raise ValueError(f"Duplicate manifest path in {source}")
    result = {}
    for split in SPLITS:
        coco = load_json(source / split / "_annotations.coco.json")
        categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
        if list(categories.values()) != ["reading_window"]:
            raise ValueError(f"Unexpected categories in {source}/{split}")
        annotations = defaultdict(list)
        for box in coco["annotations"]:
            if categories[box["category_id"]] != "reading_window":
                raise ValueError("Unexpected box category")
            annotations[box["image_id"]].append(box["bbox"])
        for meta in coco["images"]:
            path = f"{split}/{meta['file_name']}"
            row = by_path[path]
            boxes = annotations.pop(meta["id"], [])
            size = (meta["width"], meta["height"])
            if row["split"] != split or row["window_count"] != len(boxes) or not boxes:
                raise ValueError(f"Manifest/COCO mismatch for {path}")
            normalized = [convert_xywh(box, *size) for box in boxes]
            image = (source / path).resolve()
            if not image.is_relative_to(source.resolve()):
                raise ValueError(f"Invalid image path: {path}")
            if row["source_key"] in result:
                raise ValueError(f"Duplicate source key: {row['source_key']}")
            result[row["source_key"]] = {
                **row, "original": str(image), "boxes": boxes, "normalized": normalized,
            }
        if annotations:
            raise ValueError(f"Orphan annotations in {source}/{split}")
    if len(result) != len(manifest):
        raise ValueError(f"Manifest lacks matching COCO records in {source}")
    return result


def assert_holdouts_match(left, right):
    for split in ("valid", "test"):
        a = {key: row for key, row in left.items() if row["split"] == split}
        b = {key: row for key, row in right.items() if row["split"] == split}
        if a.keys() != b.keys():
            raise ValueError(f"Different {split} keys across detector variants")
        for key, row in a.items():
            other = b[key]
            if row["boxes"] != other["boxes"] or digest(Path(row["original"])) != digest(Path(other["original"])):
                raise ValueError(f"Different {split} image or boxes for {key}")


def select(rows, size, seed=SEED):
    return random.Random(seed).sample(sorted(rows, key=lambda row: row["source_key"]), size)


def draw_overlays(destination, rows):
    canvas = Image.new("RGB", (960, 576), "#e8edf1")
    for index, row in enumerate(rows):
        with Image.open(row["original"]) as image:
            photo = ImageOps.contain(image.convert("RGB"), (316, 254))
            sx, sy = photo.width / image.width, photo.height / image.height
        draw = ImageDraw.Draw(photo)
        for cx, cy, w, h in row["normalized"]:
            left, top = (cx - w / 2) * row["width"], (cy - h / 2) * row["height"]
            draw.rectangle((left * sx, top * sy, (left + w * row["width"]) * sx,
                            (top + h * row["height"]) * sy), outline="#00ff78", width=3)
        x, y = (index % 3) * 320, (index // 3) * 288
        canvas.paste(photo, (x, y + 25))
        label = f"{row['source']} | {row['split']} | {Path(row['image']).name}"
        ImageDraw.Draw(canvas).text((x + 3, y + 5), label, fill="#102030")
    canvas.save(destination)


def write_yolo(destination, permanent, rows, smoke=False):
    splits = ("train", "valid") if smoke else SPLITS
    for split in splits:
        images, labels = destination / "images" / split, destination / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for row in rows:
            if row["split"] != split:
                continue
            source = Path(row["original"])
            copyfile(source, images / source.name)
            label = "".join("0 " + " ".join(f"{x:.9f}" for x in box) + "\n"
                            for box in row["normalized"])
            (labels / f"{source.stem}.txt").write_text(label, encoding="utf-8", newline="\n")
    config = f"path: {json.dumps(permanent.as_posix())}\ntrain: images/train\nval: images/valid\n"
    if not smoke:
        config += "test: images/test\n"
    (destination / "data.yaml").write_text(config + "names:\n  0: reading_window\n", encoding="utf-8")


def recognition_rows(source):
    rows = read_rows(source / "manifest.jsonl")
    for split in SPLITS:
        expected = [f"{row['image']}\t{row['digits']}" for row in rows if row["split"] == split]
        observed = (source / f"rec_gt_{split}.txt").read_text(encoding="utf-8").splitlines()
        if observed != expected:
            raise ValueError(f"PaddleOCR labels and manifest disagree for {split}")
    if any(not row["digits"].isascii() or not row["digits"].isdigit() for row in rows):
        raise ValueError("All reader labels must be ASCII digit strings")
    if any(row["source"] == "dryad" and row["split"] != "train" for row in rows):
        raise ValueError("Dryad must remain training only")
    return [dict(row, original=str((source / row["image"]).resolve())) for row in rows]


def write_reader(destination, rows):
    for split in SPLITS:
        chosen = [row for row in rows if row["split"] == split]
        if not chosen:
            continue
        folder = destination / split
        folder.mkdir(parents=True)
        for row in chosen:
            copyfile(Path(row["original"]), destination / row["image"])
        name = {"train": "train", "valid": "val", "test": "test"}[split]
        lines = "".join(f"{row['image']}\t{row['digits']}\n" for row in chosen)
        (destination / f"{name}.txt").write_text(lines, encoding="utf-8", newline="\n")


def prepare(clean, output, dryad_count):
    if output.exists() or output.is_relative_to(clean):
        raise ValueError("Choose a fresh output directory outside the cleaned datasets")
    det = {name: detector_rows(clean / name) for name in DETECTORS}
    assert_holdouts_match(*det.values())
    reader = recognition_rows(clean / "reading-digits")
    electric = [r for r in reader if r["split"] == "train" and r["source"] != "dryad"]
    water = select([r for r in reader if r["source"] == "dryad"], dryad_count)
    held_out = [r for r in reader if r["split"] != "train"]
    list_train = electric + water
    random.Random(SEED).shuffle(list_train)
    for row in held_out:
        match = det["localization"].get(row["source_key"])
        if match is None or match["split"] != row["split"]:
            raise ValueError(f"Missing paired electricity full frame for {row['source_key']}")
        row["full_frame"] = match["original"]
    smoke_train = select(electric, 12) + select(water, 12)
    smoke_valid = [r for r in held_out if r["split"] == "valid"]
    display_cases = [r for r in smoke_valid if r["display_type"] == "rolling"]
    smoke_valid = display_cases + select([r for r in smoke_valid if r not in display_cases], 6)
    # The smoke scoring path must exercise an expected leading zero.
    if not any(row["digits"].startswith("0") for row in smoke_valid):
        smoke_valid[-1] = next(r for r in held_out if r["split"] == "valid" and r["digits"].startswith("0"))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".inputs-") as scratch:
        stage = Path(scratch) / output.name
        stage.mkdir()
        for name, records in det.items():
            rows = list(records.values())
            write_yolo(stage / name, output / name, rows)
        baseline = list(det["localization"].values())
        smoke_det = select([r for r in baseline if r["split"] == "train"], 24) + select(
            [r for r in baseline if r["split"] == "valid"], 12)
        write_yolo(stage / "localization-smoke", output / "localization-smoke", smoke_det, smoke=True)
        preview = list(det["localization-dryad"].values())
        preview = select([r for r in preview if r["source"] == "dryad"], 3) + select(baseline, 3)
        draw_overlays(stage / "box-overlays.jpg", preview)
        write_reader(stage / "reader", list_train + held_out)
        write_reader(stage / "reader-smoke", smoke_train + smoke_valid)
        dump(stage / "evaluation.json", {"detectors": det, "reader": held_out, "reader_smoke": smoke_valid})
        dump(stage / "summary.json", {
            "seed": SEED,
            "inputs": str(clean),
            "localization": {name: dict(Counter(r["split"] for r in records.values()))
                             for name, records in det.items()},
            "reader_train": dict(Counter(row["source"] for row in list_train)),
            "reader_holdouts": dict(Counter(row["split"] for row in held_out)),
            "smoke_detector": {"train": 24, "valid": 12},
            "smoke_reader": {"train": len(smoke_train), "valid": len(smoke_valid)},
        })
        stage.rename(output)
    print(json.dumps(load_json(output / "summary.json"), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=CLEAN)
    parser.add_argument("--output", type=Path, default=TRAINING / "inputs")
    parser.add_argument("--dryad-reader-count", type=int, default=363)
    args = parser.parse_args()
    if args.dryad_reader_count <= 0:
        parser.error("--dryad-reader-count must be positive")
    prepare(args.clean.resolve(), args.output.resolve(), args.dryad_reader_count)
