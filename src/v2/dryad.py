"""Shared paths and archive metadata for the Dryad crop reader."""
import csv
import io
import json
from collections import Counter
from pathlib import Path, PurePosixPath

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent.parent
LOCAL = ROOT / ".local-data"
ARCHIVE = LOCAL / "dryad/Word-Wheel_Water_Meter_Dataset.zip"
WORK = LOCAL / "dryad-v2"
PREPARED = WORK / "prepared"
CLEAN = WORK / "clean"
DETECTION_PREPARED = WORK / "detection-prepared"
DETECTION_CLEAN = WORK / "detection-clean"
RUNS = WORK / "runs"
REPORTS = WORK / "validation"
SEED = 173


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def archive_rows(archive):
    names = set(archive.namelist())
    root = "Word-Wheel_Water_Meter_Dataset/recognition"
    for split in ("train", "test"):
        for width in (5, 6):
            folder = f"{root}/recognition_{width}-digit/{split}"
            csv_path = f"{folder}/{width}-digit_{split}_rec_label_CSV.csv"
            with archive.open(csv_path) as member:
                labels = csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig"))
                for filename, digits, reversed_flag, half_word, six_digit in labels:
                    path = f"{folder}/{width}-digit_{split}_img/{filename}"
                    if path not in names or filename != Path(filename).name:
                        raise ValueError(f"Invalid Dryad image path: {path}")
                    if not (digits.isascii() and digits.isdigit()):
                        raise ValueError(f"Invalid transcription in {csv_path}: {filename}")
                    if {reversed_flag, half_word, six_digit} - {"0", "1"} or int(six_digit) != (width == 6):
                        raise ValueError(f"Invalid flags in {csv_path}: {filename}")
                    yield {
                        "id": f"{split}/{width}-digit/{filename}",
                        "archive_path": path,
                        "publisher_split": split,
                        "digits": digits,
                        "wheel_count": width,
                        "reversed": reversed_flag == "1",
                        "half_word": half_word == "1",
                    }


DETECTION_FLAGS = ("clear", "blurry", "dial-stained", "soil-covered", "dark", "reflective", "six-digit")


PUBLISHED_DETECTION_COUNTS = {"train": 32_714, "test": 13_398}


def detection_inventory(archive, split):
    if split not in PUBLISHED_DETECTION_COUNTS:
        raise ValueError("Choose the train or test detection split.")
    folder = f"Word-Wheel_Water_Meter_Dataset/detection/{split}"
    image_folder = f"{folder}/{split}_img"
    mask_folder = f"{folder}/{split}_seg_label"
    images, masks = set(), set()
    for filename in archive.namelist():
        path = PurePosixPath(filename)
        if path.suffix.lower() != ".png":
            continue
        parent = path.parent.as_posix()
        if parent == image_folder:
            images.add(path.name)
        elif parent == mask_folder:
            masks.add(path.name)

    labels = {}
    labels_path = f"{folder}/{split}_class_label_CSV.csv"
    with archive.open(labels_path) as member:
        reader = csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig", newline=""))
        for filename, *values in reader:
            if filename in labels or len(values) != len(DETECTION_FLAGS) or set(values) - {"0", "1"}:
                raise ValueError(f"Invalid label row {reader.line_num} in {labels_path}")
            labels[filename] = tuple(flag for flag, value in zip(DETECTION_FLAGS, values) if value == "1")

    pairs = [
        {"filename": name, "image": f"{image_folder}/{name}",
         "mask": f"{mask_folder}/{name}", "flags": labels[name]}
        for name in sorted(images & masks & labels.keys())
    ]
    flags = Counter(flag for name in images & labels.keys() for flag in labels[name])
    return {
        "images": len(images),
        "published_images": PUBLISHED_DETECTION_COUNTS[split],
        "archive_minus_published": len(images) - PUBLISHED_DETECTION_COUNTS[split],
        "image_mask_pairs": len(images & masks),
        "images_with_labels": len(images & labels.keys()),
        "images_without_masks": len(images - masks),
        "orphan_masks": len(masks - images),
        "orphan_label_rows": len(labels.keys() - images),
        "scenario_counts": {flag: flags[flag] for flag in DETECTION_FLAGS},
    }, pairs
