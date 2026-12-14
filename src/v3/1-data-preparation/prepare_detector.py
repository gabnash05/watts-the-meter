"""Assemble mixed register boxes in RF-DETR COCO format."""
import argparse
from collections import Counter, defaultdict
import os
import shutil
from tempfile import TemporaryDirectory
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import ELECTRIC, LOCAL, SEED, WATER, WORK, json_lines, pixels, read_json, sha_file, water_samples, write_json


def xywh(box):
    left, top, right, bottom = box
    return [left, top, right - left, bottom - top]


def detector_rows(water_train):
    root = ELECTRIC / "localization"
    metadata = {row["image"]: row for row in json_lines(root / "manifest.jsonl")}
    for split in ("test", "valid", "train"):
        coco = read_json(root / split / "_annotations.coco.json")
        boxes = defaultdict(list)
        for annotation in coco["annotations"]:
            boxes[annotation["image_id"]].append(annotation["bbox"])
        for photo in coco["images"]:
            relative = f"{split}/{photo['file_name']}"
            row = metadata[relative]
            yield split, row["source"], row["source_key"], root / relative, photo, boxes[photo["id"]]
    for split, rows in (
        ("valid", water_samples("valid", 300)),
        ("train", water_samples("train", water_train)),
    ):
        for row in rows:
            yield (split, "dryad", row["id"], WATER / "detection-clean" / row["image"],
                   row, [xywh(row["box"])])


def prepare(output, water_train):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    excluded = []
    seen = {}
    records = {}
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "data"
        for split in ("train", "valid", "test"):
            (stage / split).mkdir(parents=True)
            records[split] = {"images": [], "annotations": [],
                              "categories": [{"id": 1, "name": "register", "supercategory": "meter"}]}
        # Reserve the shared held-out water samples before handling training rows from either source.
        for split, count in (("test", 500), ("valid", 300)):
            for row in water_samples(split, count):
                path = WATER / "detection-clean" / row["image"]
                seen.setdefault(pixels(path), (split, row["id"]))
        for split, source, key, path, photo, boxes in detector_rows(water_train):
            digest = pixels(path)
            previous = seen.get(digest)
            if previous and previous != (split, key):
                # Keep the same frozen electricity held-out rows for paired reporting.
                if source == "dryad" or split == "train":
                    excluded.append({"id": key, "split": split, "duplicate_of": previous})
                    continue
            if not boxes:
                raise ValueError(f"No register boxes for {key}")
            seen.setdefault(digest, (split, key))
            name = f"{source}_{path.name}"
            destination = stage / split / name
            try:
                os.link(path, destination)
            except OSError:
                shutil.copyfile(path, destination)
            record = records[split]
            index = len(record["images"]) + 1
            record["images"].append({"id": index, "file_name": name,
                                     "width": photo["width"], "height": photo["height"]})
            for box in boxes:
                record["annotations"].append({
                    "id": len(record["annotations"]) + 1, "image_id": index, "category_id": 1,
                    "bbox": box, "area": box[2] * box[3], "iscrowd": 0,
                })
            counts[f"{source}/{split}"] += 1
        for split, record in records.items():
            write_json(stage / split / "_annotations.coco.json", record)
        summary = read_json(ELECTRIC / "summary.json")
        write_json(stage / "manifest.json", {
            "seed": SEED, "counts": dict(counts), "duplicate_exclusions": excluded,
            "electricity_audit": summary["audit_id"],
            "sources": {name: summary["input_summaries"][name]["sources"]
                        for name in ("localization", "reading-digits")},
            "inputs": {str(path.relative_to(LOCAL)): sha_file(path) for path in (
                ELECTRIC / "localization/manifest.jsonl", ELECTRIC / "localization-dryad/manifest.jsonl",
                ELECTRIC / "reading-digits/manifest.jsonl", WATER / "detection-clean/manifest.json",
                WATER / "clean/manifest.json",
            )},
            "split_provenance": {
                "electricity": "Reviewed v1 splits and audited register/digit conversions",
                "water": "Dryad v2 deduplicated publisher splits and seed-173 validation",
                "meter_identity": "Known reviewed overlap exclusions retained. Remaining meter IDs unavailable.",
            },
        })
        stage.rename(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "data")
    parser.add_argument("--water-train", type=int, choices=range(1, 449), default=448, metavar="1..448")
    args = parser.parse_args()
    print(dict(prepare(args.output, args.water_train)), flush=True)
