"""Audit Dryad localization images and export one-class YOLO inputs."""
import argparse
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dryad import DETECTION_CLEAN, DETECTION_PREPARED, SEED, read_json, write_json
from clean_datasets import fingerprint


def split_examples(prepared, rows):
    groups = defaultdict(list)
    issues = []
    for row in rows:
        if "issue" in row:
            issues.append({key: row[key] for key in ("id", "publisher_split", "issue")})
            continue
        try:
            key = fingerprint(prepared / row["image"])
        except OSError:
            issues.append({**row, "issue": "unreadable_photo"})
            continue
        groups[key].append(row)
    train, test = [], []
    for duplicates in groups.values():
        held_out = [row for row in duplicates if row["publisher_split"] == "test"]
        candidates = [row for row in duplicates if row["publisher_split"] == "train"]
        test.extend(held_out)
        if held_out:
            rejected = candidates
            reason = "exact_pixel_overlap_with_test"
        elif len({tuple(row["box"]) for row in candidates}) > 1:
            rejected = candidates
            reason = "conflicting_train_boxes"
        else:
            train.append(candidates[0])
            rejected = candidates[1:]
            reason = "exact_pixel_duplicate_in_train"
        issues.extend({"id": row["id"], "publisher_split": "train", "issue": reason} for row in rejected)
    if len(train) < 2 or not test:
        raise ValueError("Need at least two eligible publisher training images and one test image.")
    train.sort(key=lambda row: row["id"])
    random.Random(SEED).shuffle(train)
    valid_count = max(1, round(len(train) * 0.10))
    return {"train": train[valid_count:], "val": train[:valid_count], "test": test}, issues


def yolo_box(row):
    left, top, right, bottom = row["box"]
    w, h = row["width"], row["height"]
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError(f'Invalid mask bounds: {row["id"]}')
    return ((left + right) / (2 * w), (top + bottom) / (2 * h), (right - left) / w, (bottom - top) / h)


def export(prepared, stage, final, splits):
    for split, rows in splits.items():
        images = stage / "images" / split
        labels = stage / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for row in rows:
            original = prepared / row["image"]
            target = images / original.name
            try:
                os.link(original, target)
            except OSError:
                shutil.copyfile(original, target)
            line = " ".join(f"{value:.10f}" for value in yolo_box(row))
            (labels / f"{target.stem}.txt").write_text(f"0 {line}\n", encoding="utf-8")
    # JSON is valid YAML, and quoted paths handle spaces and Windows drive letters.
    write_json(stage / "data.yaml", {
        "path": final.as_posix(), **{split: f"images/{split}" for split in splits},
        "names": ["register"],
    })


def clean(prepared, output):
    prepared, output = prepared.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Detection inputs already exist: {output}")
    splits, issues = split_examples(prepared, read_json(prepared / "manifest.json"))
    counts = {name: len(rows) for name, rows in splits.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "clean"
        export(prepared, stage, output, splits)
        smoke = {name: splits[name][:count] for name, count in (("train", 24), ("val", 8))}
        export(prepared, stage / "smoke", output / "smoke", smoke)
        write_json(stage / "manifest.json", {
            name: [{**row, "image": f'images/{name}/{Path(row["image"]).name}'} for row in rows]
            for name, rows in splits.items()
        })
        write_json(stage / "audit.json", {
            "seed": SEED, "counts": counts, "issues": issues,
            "exclusions_by_split": {
                split: dict(Counter(row["issue"] for row in issues if row["publisher_split"] == split))
                for split in ("train", "test")
            },
        })
        stage.rename(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=DETECTION_PREPARED)
    parser.add_argument("--output", type=Path, default=DETECTION_CLEAN)
    args = parser.parse_args()
    print(clean(args.prepared, args.output))
