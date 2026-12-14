"""Audit crop integrity and create reproducible reader splits and input lists."""
import argparse
import hashlib
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dryad import CLEAN, PREPARED, SEED, read_json, write_json


def fingerprint(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode("ascii"))
        digest.update(rgb.tobytes())
        return digest.hexdigest()


def audit(prepared):
    groups = defaultdict(list)
    issues = []
    for row in read_json(prepared / "manifest.json"):
        if len(row["digits"]) != row["wheel_count"]:
            if row["publisher_split"] == "test":
                raise ValueError(f'Official test transcription has the wrong length: {row["id"]}')
            issues.append({"id": row["id"], "reason": "wrong_transcription_length"})
            continue
        try:
            key = fingerprint(prepared / row["image"])
        except (OSError, UnidentifiedImageError) as error:
            if row["publisher_split"] == "test":
                raise ValueError(f'Official test crop cannot be decoded: {row["id"]}') from error
            issues.append({"id": row["id"], "reason": "unreadable_train_crop"})
            continue
        groups[key].append(row)

    train, test = [], []
    for rows in groups.values():
        held_out = [row for row in rows if row["publisher_split"] == "test"]
        training = [row for row in rows if row["publisher_split"] == "train"]
        test.extend(held_out)
        if held_out:
            rejected = training
            reason = "exact_pixel_overlap_with_test"
        elif len({row["digits"] for row in training}) > 1:
            rejected = training
            reason = "conflicting_train_transcriptions"
        else:
            train.append(training[0])
            rejected = training[1:]
            reason = "exact_pixel_duplicate_in_train"
        issues.extend({"id": row["id"], "reason": reason} for row in rejected)
    if not test:
        raise ValueError("The publisher test split is empty.")
    return train, test, issues


def split_training(rows):
    rng = random.Random(SEED)
    train, valid = [], []
    for width in (5, 6):
        group = sorted((row for row in rows if row["wheel_count"] == width), key=lambda row: row["id"])
        if len(group) < 2:
            raise ValueError(f"Need at least two eligible training crops with {width} wheels.")
        rng.shuffle(group)
        size = max(1, round(0.10 * len(group)))
        valid.extend(group[:size])
        train.extend(group[size:])
    return train, valid


def write_list(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(f'{row["image"]}\t{row["digits"]}\n')


def clean(prepared, output):
    prepared, output = prepared.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Cleaned output already exists: {output}")
    candidates, test, issues = audit(prepared)
    train, valid = split_training(candidates)
    splits = {"train": train, "valid": valid, "test": sorted(test, key=lambda row: row["id"])}
    for rows in splits.values():
        for row in rows:
            row["image"] = Path(os.path.relpath(prepared / row["image"], output)).as_posix()
    counts = {split: len(rows) for split, rows in splits.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "clean"
        stage.mkdir()
        write_json(stage / "manifest.json", splits)
        write_json(stage / "audit.json", {
            "seed": SEED, "counts": counts, "issues": issues,
            "exclusions_by_reason": dict(Counter(row["reason"] for row in issues)),
        })
        write_list(stage / "train.txt", train)
        write_list(stage / "val.txt", valid)
        for name, rows, count in (("train", train, 12), ("val", valid, 4)):
            sample = [row for width in (5, 6)
                      for row in [item for item in rows if item["wheel_count"] == width][:count]]
            write_list(stage / f"smoke-{name}.txt", sample)
        stage.rename(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument("--output", type=Path, default=CLEAN)
    args = parser.parse_args()
    print(clean(args.prepared, args.output))
