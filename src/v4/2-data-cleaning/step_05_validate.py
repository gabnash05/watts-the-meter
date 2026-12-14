"""Audit consolidated dataset geometry, paths, labels, and train/holdout isolation."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from step_04_consolidate import LOCAL, OUT, PAIRS, SPLITS, json_lines, load, split_counts


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(box, size):
    width, height = size
    left, top, right, bottom = box
    return 0 <= left < right <= width and 0 <= top < bottom <= height


def check_inventory(rows, name):
    require(len(rows) == len({row["id"] for row in rows}), f"Duplicate IDs in {name}")
    for row in rows:
        require(row["split"] in SPLITS, f"Unknown split for {row['id']}")


def check_detector(rows):
    archive_members = {}
    with ExitStack() as stack:
        for row in rows:
            key = row["id"]
            require(row["orientation"] in {"stored", "exif"}, f"Unknown orientation for {key}")
            require(row["boxes"] and all(inside(box, row["size"]) for box in row["boxes"]),
                    f"Invalid register box for {key}")
            if "archive" in row:
                archive = row["archive"]
                if archive not in archive_members:
                    archive_members[archive] = set(stack.enter_context(ZipFile(LOCAL / archive)).namelist())
                require(row["member"] in archive_members[archive], f"Missing archive member for {key}")
            else:
                require((LOCAL / row["image"]).is_file(), f"Missing photo for {key}")


def check_reader(rows, detector_split):
    pixel_splits = defaultdict(set)
    paired = Counter()
    evidence = {row["reference_crop"]: row for row in json_lines(PAIRS / "wider-reader.jsonl")}
    for row in rows:
        key = row["id"]
        digits = row["digits"]
        require(isinstance(digits, str) and digits.isascii() and digits.isdigit(), f"Bad digit label for {key}")
        require(row["display_type"] in {"rolling", "lcd"}, f"Bad display type for {key}")
        if "wide" in row:
            require(row["wide"] != row["tight"], f"Identical paths for tight and wide views of {key}")
            require(row["photo_id"] in detector_split and detector_split[row["photo_id"]] == row["split"],
                    f"Photo and reader view disagree on split for {key}")
            margins = row["wide_added_width_per_side"]
            require(len(margins) == 2 and all(0 <= value <= 0.26 for value in margins) and sum(margins) > 0,
                    f"Invalid margins for {key}")
            if row["source"] == "dryad":
                match = evidence[key]
                require((digits, row["split"], row["photo_id"]) == (match["digits"], match["split"], match["photo"]),
                        f"Dryad label or pairing differs from source evidence for {key}")
            paired[row["source"], row["split"], len(digits)] += 1
        for field in ("tight", "wide"):
            if field in row:
                with Image.open(LOCAL / row[field]) as image:
                    rgb = image.convert("RGB")
                    fingerprint = (rgb.size, sha256(rgb.tobytes()).digest())
                pixel_splits[fingerprint].add(row["split"])
    leaks = sum("train" in splits and len(splits) > 1 for splits in pixel_splits.values())
    require(leaks == 0, f"{leaks} exact reader image duplicates overlap training and holdout")
    return [{"source": source, "split": split, "digit_count": width, "pairs": count}
            for (source, split, width), count in sorted(paired.items())]


def main():
    detector = json_lines(OUT / "detector.jsonl")
    reader = json_lines(OUT / "reader.jsonl")
    numeric = json_lines(OUT / "russian-numeric-audit.jsonl")
    for name, rows in (("detector", detector), ("reader", reader), ("numeric audit", numeric)):
        check_inventory(rows, name)
    check_detector(detector)
    detector_split = {row["id"]: row["split"] for row in detector}
    paired = check_reader(reader, detector_split)
    for row in numeric:
        require(detector_split.get(row["id"]) == row["split"], f"Numeric audit split differs for {row['id']}")
    require(all(row["source"] != "russian" for row in reader), "Numeric-only Russian label in exact-string reader")
    counts = load(OUT / "counts.json")
    wide = [row for row in reader if "wide" in row]
    for name, rows in (("detector", detector), ("reader_labeled_examples", reader),
                       ("reader_wider_views", wide), ("reader_views", reader + wide)):
        require(counts[name] == split_counts(rows), f"Published counts disagree for {name}")
    audit = dict(detector_photos=len(detector), reader_labeled_examples=len(reader),
                 reader_image_views=len(reader) + len(wide), reader_exact_train_holdout_duplicates=0,
                 russian_numeric_records=len(numeric), paired_by_source_split_and_digit_count=paired)
    payload = json.dumps(audit, indent=2) + "\n"
    temporary = OUT / "audit.json.tmp"
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(OUT / "audit.json")
    for key, value in audit.items():
        if key != "paired_by_source_split_and_digit_count":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
