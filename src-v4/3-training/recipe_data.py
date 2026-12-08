"""Freeze recipe samples and adapt consolidated photos to the YOLO file layout."""
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from zipfile import ZipFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / ".local-data"
WORK = LOCAL / "v4"
V3 = LOCAL / "v3"
INVENTORY = WORK / "consolidated"
TRIALS = WORK / "recipe-trials"
SEED = 173


def inventory(name, split):
    rows = []
    with (INVENTORY / (name + ".jsonl")).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] == split:
                rows.append(row)
    return rows


def sample(rows, counts, group, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[group(row)].append(row)
    rng = Random(seed)
    selected = []
    for key, count in counts.items():
        selected.extend(rng.sample(sorted(groups[key], key=lambda row: row["id"]), count))
    rng.shuffle(selected)
    return selected


def detector_samples(seed):
    sources = ("yuva-eb", "sipl", "emr", "dryad", "russian")
    return {split: sample(inventory("detector", split), dict.fromkeys(sources, 6 if split == "train" else 8),
                          lambda row: row["source"], seed) for split in ("train", "valid")}


def reader_group(row):
    return (row["source"], len(row["digits"]), "wide" in row) if row["source"] == "dryad" else row["source"]


def reader_samples(seed):
    train = inventory("reader", "train")
    valid = inventory("reader", "valid")
    train_groups = {"yuva-eb": 10, "sipl": 4}
    train_groups.update({("dryad", width, wide): 4 for width in (5, 6) for wide in (False, True)})
    validation = [row for row in valid if "wide" in row]
    validation += sample(valid, {("dryad", width, False): 8 for width in (5, 6)}, reader_group, seed)
    return {"train": sample(train, train_groups, reader_group, seed), "valid": validation}


def detector_files(rows, folder):
    import yaml

    archive_path = None
    archive = None
    try:
        for split, examples in rows.items():
            images = folder / "images" / split
            labels = folder / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            for index, row in enumerate(examples):
                stem = f"{index:03d}"
                if "archive" in row:
                    path = LOCAL / row["archive"]
                    if archive_path != path:
                        if archive:
                            archive.close()
                        archive, archive_path = ZipFile(path), path
                    stream = archive.open(row["member"])
                else:
                    stream = (LOCAL / row["image"]).open("rb")
                with stream, Image.open(stream) as source:
                    image = ImageOps.exif_transpose(source) if row["orientation"] == "exif" else source
                    if image.size != tuple(row["size"]):
                        raise ValueError(f"Unexpected image dimensions for {row['id']}.")
                    pixels = image.convert("RGB")
                    pixels.info.clear()
                    pixels.save(images / (stem + ".png"))
                w, h = row["size"]
                boxes = [((l + r) / (2 * w), (t + b) / (2 * h), (r - l) / w, (b - t) / h)
                         for l, t, r, b in row["boxes"]]
                label = "".join("0 " + " ".join(f"{v:.9f}" for v in box) + "\n" for box in boxes)
                (labels / (stem + ".txt")).write_text(label, encoding="utf-8")
    finally:
        if archive:
            archive.close()
    path = folder / "data.yaml"
    path.write_text(yaml.safe_dump(dict(train="images/train",
                                       val="images/valid", names={0: "register"})), encoding="utf-8")
    return path
