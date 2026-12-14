"""Evaluate v3 on paired electricity photos and independent Dryad subsets."""
import argparse
from itertools import batched
import sys
from pathlib import Path

from statistics import median
from time import perf_counter

import nltk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import ELECTRIC, LOCAL, WATER, WORK, json_lines, read_json, sha_file, water_samples, write_json, xyxy
from models import Detector, Reader, open_rgb, predict


READER = WORK / "reader-short/best.pt"
STOCK = WORK / "torch-hub/checkpoints/parseq_tiny-e7a21b54.pt"
YOLO = {
    "yolo-mixed": LOCAL / "training/runs/detector-localization-dryad/weights/best.pt",
    "yolo-water": WATER / "runs/detector/weights/best.pt",
}


def measure(rows, field):
    return {
        "exact": sum(row[field] == row["expected"] for row in rows),
        "total": len(rows),
        "character_errors": sum(nltk.edit_distance(row[field] or "", row["expected"]) for row in rows),
        "characters": sum(len(row["expected"]) for row in rows),
    }


def coverage(prediction, reference):
    if prediction is None:
        return 0.0, 0.0
    left, top, right, bottom = reference
    area = (right - left) * (bottom - top)
    a, b, c, d = prediction
    shared = max(0, min(right, c) - max(left, a)) * max(0, min(bottom, d) - max(top, b))
    return shared / area, shared / (area + (c - a) * (d - b) - shared)


def breakdown(rows, field):
    return {
        label: measure(group, field)
        for label, group in (
            ("all", rows),
            ("lcd", [r for r in rows if r["display_type"] == "lcd"]),
            ("rolling", [r for r in rows if r["display_type"] == "rolling"]),
        )
    }


def electricity(split):
    photo_root = ELECTRIC / "localization"
    crop_root = ELECTRIC / "reading-digits"
    photos = {r["source_key"]: photo_root / r["image"]
              for r in json_lines(photo_root / "manifest.jsonl")}
    rows = [r for r in json_lines(crop_root / "manifest.jsonl")
            if r["split"] == split and r["source"] in {"yuva-eb", "sipl"}]
    return [({**row, "expected": row["digits"]}, photos[row["source_key"]], crop_root / row["image"])
            for row in rows]


def reader_baseline(reader, stock_reader, samples, split):
    cached = LOCAL / f"validation/reference/reader-{split}-inputs.json"
    legacy = {}
    if cached.is_file():
        root = cached.parent / f"detector-crops-{split}"
        for row in read_json(cached):
            if row["detector_crop"]:
                legacy[row["source_key"]] = root / Path(row["detector_crop"]).name
    rows = []
    for row, _, manual in samples:
        crop = open_rgb(manual)
        key = row["source_key"]
        item = {"id": key, "display_type": row["display_type"], "expected": row["expected"],
                "manual": reader.read(crop), "stock_manual": stock_reader.read(crop)}
        if legacy:
            item["legacy_yolo"] = reader.read(open_rgb(legacy[key])) if key in legacy else None
        rows.append(item)
    fields = ["manual", "stock_manual"] + (["legacy_yolo"] if legacy else [])
    return {"metrics": {field: breakdown(rows, field) for field in fields}, "rows": rows}


def read_water(reader, stock_reader, split):
    root = WATER / "clean"
    rows = []
    sources = read_json(root / "manifest.json")[split]
    for batch in batched(sources, 8):
        images = [open_rgb(root / row["image"]) for row in batch]
        readings = reader.read_many(images)
        stock = stock_reader.read_many(images)
        for row, digits, baseline in zip(batch, readings, stock, strict=True):
            rows.append({"id": row["id"], "wheel_count": row["wheel_count"],
                         "half_word": row["half_word"], "expected": row["digits"],
                         "predicted": digits, "stock": baseline})
    return {"metrics": {field: {label: measure(group, field) for label, group in (
                ("all", rows), ("5-digit", [r for r in rows if r["wheel_count"] == 5]),
                ("6-digit", [r for r in rows if r["wheel_count"] == 6]),
            )} for field in ("predicted", "stock")}, "rows": rows,
            "failures": [r for r in rows if r["expected"] != r["predicted"]][:8]}


def evaluate_electricity(detector, reader, samples, evidence):
    rows = []
    failures = []
    for row, path, manual in samples:
        photo = open_rgb(path)
        started = perf_counter()
        item, crop = predict(photo, detector, reader)
        elapsed = (perf_counter() - started) * 1000
        reference = xyxy(row["crop_bbox_xywh"])
        covered, iou = coverage(item["box"], reference)
        item.update(id=row["source_key"], display_type=row["display_type"], expected=row["expected"],
                    transition=row["wheel_in_transition"], reference=reference,
                    coverage=covered, iou=iou, elapsed_ms=round(elapsed, 1))
        rows.append(item)
        if (item["digits"] != item["expected"] or covered < .95) and len(failures) < 6:
            prefix = f"electricity-{len(failures) + 1}"
            open_rgb(manual).save(evidence / f"{prefix}-reference.png")
            if crop is not None:
                crop.save(evidence / f"{prefix}-prediction.png")
            failures.append({**item, "evidence": prefix})
    return {
        "metrics": breakdown(rows, "digits"),
        "covered": sum(r["coverage"] >= .95 for r in rows),
        "localized": sum(r["iou"] >= .5 for r in rows),
        "misses": sum(r["box"] is None for r in rows),
        "total": len(rows), "median_ms": median(r["elapsed_ms"] for r in rows),
        "rolling_cases": [r for r in rows if r["display_type"] == "rolling"],
        "failures": failures, "rows": rows,
    }


def evaluate_water(detector, samples, evidence, reader):
    rows = []
    failures = []
    for row in samples:
        photo = open_rgb(WATER / "detection-clean" / row["image"])
        started = perf_counter()
        box, score = detector.locate(photo)
        elapsed = (perf_counter() - started) * 1000
        covered, iou = coverage(box, row["box"])
        result = {"id": row["id"], "box": box, "confidence": score, "reference": row["box"],
                  "coverage": covered, "iou": iou, "elapsed_ms": round(elapsed, 1), "flags": row["flags"]}
        rows.append(result)
        if (iou < .5 or covered < .95) and len(failures) < 6:
            prefix = f"water-{len(failures) + 1}"
            photo.crop(row["box"]).save(evidence / f"{prefix}-reference.png")
            if box:
                crop = photo.crop(box)
                crop.save(evidence / f"{prefix}-prediction.png")
                result["unscored_crop_text"] = reader.read(crop)
            failures.append({**result, "evidence": prefix})
    return {"localized": sum(r["iou"] >= .5 for r in rows),
            "covered": sum(r["coverage"] >= .95 for r in rows),
            "misses": sum(r["box"] is None for r in rows),
            "total": len(rows), "median_ms": median(r["elapsed_ms"] for r in rows),
            "failures": failures, "rows": rows}


def print_compact(title, result):
    keys = {"metrics", "covered", "localized", "misses", "total", "median_ms"}
    print(title, {key: value for key, value in result.items() if key in keys}, flush=True)


def main(args):
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")
    torch.set_num_threads(2)
    detectors = dict(YOLO)
    if args.rf:
        detectors["rf"] = args.rf.resolve()
    selected = None
    if args.split == "test" and not args.reader_only:
        config = read_json(args.selection)
        selected = config["selected"]
        detectors = {name: Path(config["checkpoints"][name]["path"])
                     for name in dict.fromkeys(selected.values())}
        for name, path in detectors.items():
            if sha_file(path) != config["checkpoints"][name]["sha256"]:
                raise ValueError(f"Checkpoint changed after selection: {path}")
        if sha_file(args.reader) != config["reader_sha256"] or args.threshold != config["threshold"]:
            raise ValueError("Reader or threshold changed after selection.")
        for name, digest in config["input_manifests"].items():
            if sha_file(LOCAL / name) != digest:
                raise ValueError(f"Evaluation inputs changed after selection: {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    samples = electricity(args.split)
    stock = Reader(STOCK, args.device, args.parseq_source, stock=True)
    reader = Reader(args.reader, args.device, args.parseq_source)
    baseline = reader_baseline(reader, stock, samples, args.split)
    write_json(args.output / "electricity-reader.json", baseline)
    print_compact("Electricity reader", baseline)
    if args.reader_only:
        return
    water_reader = read_water(reader, stock, args.split)
    write_json(args.output / "water-reader.json", water_reader)
    print_compact("Dryad crop recognition", water_reader)
    del stock
    water = water_samples(args.split, 300 if args.split == "valid" else 500)
    scores = {"reader_sha256": sha_file(args.reader), "device": args.device, "split": args.split,
              "threshold": args.threshold, "checkpoints": {}, "results": {},
              "input_manifests": {str(path.relative_to(LOCAL)): sha_file(path) for path in (
                  ELECTRIC / "localization/manifest.jsonl", ELECTRIC / "reading-digits/manifest.jsonl",
                  WATER / "detection-clean/manifest.json", WATER / "clean/manifest.json",
              )}}
    for name, path in detectors.items():
        scores["checkpoints"][name] = {"path": str(path), "sha256": sha_file(path)}
        detector = Detector(name, path, args.device, args.threshold)
        evidence = args.output / name
        evidence.mkdir()
        result = scores["results"][name] = {}
        if selected is None or selected["electricity"] == name:
            metrics = evaluate_electricity(detector, reader, samples, evidence)
            write_json(evidence / "electricity.json", metrics)
            print_compact(f"{name} electricity", metrics)
            result["electricity"] = {k: v for k, v in metrics.items() if k not in {"rows", "failures"}}
        if selected is None or selected["water"] == name:
            metrics = evaluate_water(detector, water, evidence, reader)
            write_json(evidence / "water.json", metrics)
            print_compact(f"{name} Dryad localization", metrics)
            result["water"] = {k: v for k, v in metrics.items() if k not in {"rows", "failures"}}
        del detector
    if args.split == "valid":
        def electric_score(name):
            row = scores["results"][name]["electricity"]
            return row["metrics"]["all"]["exact"], row["covered"], name != "rf", name == "yolo-mixed"

        def water_score(name):
            row = scores["results"][name]["water"]
            return row["covered"], row["localized"], name != "rf", name == "yolo-water"

        selected = {"electricity": max(detectors, key=electric_score), "water": max(detectors, key=water_score)}
    scores["selected"] = selected
    write_json(args.output / "selection.json", scores)
    print("Selected:", selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("valid", "test"))
    parser.add_argument("--reader", type=Path, default=READER)
    parser.add_argument("--parseq-source", type=Path, default=WORK / "parseq-main")
    parser.add_argument("--rf", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--reader-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.reader_only and not args.selection:
        parser.error("Test scoring requires --selection from the completed validation run.")
    main(args)
