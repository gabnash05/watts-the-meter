"""Shared archive, split, and output handling for the dataset builders."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from random import Random
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "valid", "test")
SPLIT_SEED = 173
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DIGITS = set("0123456789")
SOURCE_INFO = {
    "emr": {
        "archive": "emr/EMR.v3i.coco.zip",
        "version": "v3",
        "license": "MIT (source export README)",
        "url": "https://universe.roboflow.com/emr-2fz0i/emr-9fvlf/dataset/3",
    },
    "yuva-eb": {
        "archive": "yuva-eb/RAW IMAGES.zip",
        "version": "v1",
        "license": "CC0 1.0",
        "url": "https://doi.org/10.17632/fnn44p4mj8.1",
    },
    "sipl": {
        "archive": "sipl/Electricity meter.v4i.coco.zip",
        "version": "v4",
        "license": "CC BY 4.0 (source export README)",
        "url": "https://universe.roboflow.com/sipl/electricity-meter-lpx08/dataset/4",
    },
    "dryad": {
        "archive": "dryad/Word-Wheel_Water_Meter_Dataset.zip",
        "version": "2026-01-30",
        "license": "CC0 1.0",
        "url": "https://doi.org/10.5061/dryad.7d7wm3860",
    },
}
ELECTRIC_SOURCES = ("emr", "sipl", "yuva-eb")
YUVA_ANNOTATIONS = "yuva-eb/export-coco-2019-06-11T14_40_00.348423.json"
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Photo:
    source: str
    source_split: str | None
    source_id: str
    member: str
    width: int
    height: int
    labels: tuple[tuple[str, Box], ...]
    fingerprint: str
    visual_signature: int
    orientation: int

    @property
    def key(self):
        return f"{self.source}/{self.source_split or 'unsplit'}/{self.source_id}"

    @property
    def digits(self):
        labels = self.labels
        if self.source == "yuva-eb":
            labels = tuple((label.removeprefix("Text "), box) for label, box in labels)
        return [(label, box) for label, box in labels if label in DIGITS]

    @property
    def display_type(self):
        if self.source == "yuva-eb":
            return "lcd"
        if self.source == "dryad":
            return "rolling_water"
        types = {label for label, _ in self.labels} & {"analog meter", "Digital meter"}
        if types == {"analog meter"}:
            return "rolling"
        if types == {"Digital meter"}:
            return "lcd"
        return "unknown"


@dataclass(frozen=True)
class Assignment:
    split: str
    group: str
    meter_group: str | None
    eligible: bool


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return value


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / ".local-data",
                        help="directory containing the local source archives")
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--meter-groups", type=Path,
                        help="CSV with source_key and meter_group for known physical meters")
    parser.add_argument("--dry-run", action="store_true", help="audit inputs without writing a dataset")
    parser.add_argument("--limit-per-source-split", type=positive_int,
                        help="bound written samples for each source and split")
    return parser


def archive_path(data_root, source):
    return data_root / SOURCE_INFO[source]["archive"]


def image_member(name):
    return PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES


def valid_box(box, width, height):
    x, y, w, h = box
    return (all(math.isfinite(v) for v in box) and x >= 0 and y >= 0
            and w > 0 and h > 0 and x + w <= width and y + h <= height)


def ordered_digits(photo):
    return sorted(photo.digits, key=lambda item: item[1][0] + item[1][2] / 2)


def padded_digit_box(photo, padding=0.12):
    digits = photo.digits
    if not digits or any(not valid_box(box, photo.width, photo.height) for _, box in digits):
        return None
    left = min(x for _, (x, y, w, h) in digits)
    top = min(y for _, (x, y, w, h) in digits)
    right = max(x + w for _, (x, y, w, h) in digits)
    bottom = max(y + h for _, (x, y, w, h) in digits)
    pad = (bottom - top) * padding
    x = max(0, math.floor(left - pad))
    y = max(0, math.floor(top - pad))
    return (x, y, min(photo.width, math.ceil(right + pad)) - x,
            min(photo.height, math.ceil(bottom + pad)) - y)


def crop_bounds(box):
    x, y, w, h = box
    return math.floor(x), math.floor(y), math.ceil(x + w), math.ceil(y + h)


def issue(key, reason, **details):
    return {"source_key": key, "reason": reason, **details}


def labels_by_image(coco):
    categories = {entry["id"]: entry["name"] for entry in coco["categories"]}
    labels = defaultdict(list)
    for entry in coco["annotations"]:
        labels[entry["image_id"]].append((categories[entry["category_id"]], tuple(entry["bbox"])))
    return labels


def read_photo_metadata(archive, source, split, entry, member, labels):
    data = archive.read(member)
    with Image.open(BytesIO(data)) as image:
        if image.size != (entry["width"], entry["height"]):
            raise ValueError(f"Declared size differs from pixels for {member}")
        orientation = image.getexif().get(274, 1)
        image.draft("L", (72, 64))
        thumbnail = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = thumbnail.tobytes()
    signature = sum(
        (pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
        for y in range(8) for x in range(8)
    )
    return Photo(source, split, str(entry["id"]), member, entry["width"], entry["height"],
                 tuple(labels), sha256(data).hexdigest(), signature, orientation)


def catalog_electric(data_root, archives):
    """Read a common electricity catalog for both builders and retain source omissions."""
    photos = []
    exclusions = []
    for source in ELECTRIC_SOURCES:
        archive = archives[source]
        if source == "yuva-eb":
            coco = json.loads((data_root / YUVA_ANNOTATIONS).read_text(encoding="utf-8"))
            by_basename = defaultdict(list)
            for member in archive.namelist():
                if image_member(member):
                    by_basename[PurePosixPath(member).name.casefold()].append(member)
            labels = labels_by_image(coco)
            referenced = set()
            for entry in coco["images"]:
                basename = unquote(entry["file_name"]).rsplit("-", 1)[-1].casefold()
                matches = by_basename.get(basename, [])
                key = f"{source}/unsplit/{entry['id']}"
                if len(matches) != 1:
                    exclusions.append(issue(key, "missing_or_ambiguous_photo"))
                    continue
                member = matches[0]
                referenced.add(member)
                photos.append(read_photo_metadata(archive, source, None, entry, member, labels[entry["id"]]))
            for member in sorted(set().union(*by_basename.values()) - referenced):
                exclusions.append(issue(f"{source}/unlabeled/{member}", "no_coco_photo_record"))
            continue

        for split in SPLITS:
            coco = json.loads(archive.read(f"{split}/_annotations.coco.json"))
            labels = labels_by_image(coco)
            for entry in coco["images"]:
                member = f"{split}/{entry['file_name']}"
                photos.append(read_photo_metadata(archive, source, split, entry, member, labels[entry["id"]]))
    if len({photo.key for photo in photos}) != len(photos):
        raise ValueError("A source has duplicate photo IDs within a split.")
    return photos, exclusions


def load_meter_groups(path, photos):
    if path is None:
        return {}
    groups = {}
    known = {photo.key for photo in photos}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if rows.fieldnames != ["source_key", "meter_group"]:
            raise ValueError(f"{path} must have source_key,meter_group columns.")
        for row in rows:
            key = row["source_key"]
            group = row["meter_group"]
            if key not in known or key in groups or not group:
                raise ValueError(f"{path}: invalid or repeated group entry for {key!r}.")
            groups[key] = group
    return groups


def assign_splits(photos, meter_groups):
    """Union byte-identical copies and user-supplied physical-meter groups."""
    parent = {photo.key: photo.key for photo in photos}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    connected = {}
    for photo in sorted(photos, key=lambda item: item.key):
        identity = [("bytes", photo.fingerprint)]
        if photo.key in meter_groups:
            identity.append(("meter", meter_groups[photo.key]))
        for token in identity:
            existing = connected.setdefault(token, photo.key)
            parent[root(photo.key)] = root(existing)

    components = defaultdict(list)
    for photo in photos:
        components[root(photo.key)].append(photo)

    unlocked = sorted(
        group for group, members in components.items()
        if all(photo.source_split is None for photo in members)
    )
    Random(SPLIT_SEED).shuffle(unlocked)
    train_end = len(unlocked) * 70 // 100
    valid_end = len(unlocked) * 85 // 100
    yuva_splits = {
        group: "train" if index < train_end else "valid" if index < valid_end else "test"
        for index, group in enumerate(unlocked)
    }
    assignments = {}
    for group, members in components.items():
        published = {photo.source_split for photo in members if photo.source_split is not None}
        split = max(published, key=SPLITS.index) if published else yuva_splits[group]
        group_key = min(photo.key for photo in members)
        for photo in members:
            assignments[photo.key] = Assignment(
                split, group_key, meter_groups.get(photo.key),
                photo.source_split is None or photo.source_split == split,
            )
    return assignments


def split_audit(photos, assignments):
    rows = [
        {"source_key": photo.key, "member": photo.member, "source": photo.source,
         "published_split": photo.source_split, "display_type": photo.display_type,
         "sha256": photo.fingerprint, **asdict(assignments[photo.key])}
        for photo in sorted(photos, key=lambda item: item.key)
    ]
    kept = [photo for photo in photos if assignments[photo.key].eligible]
    suspected = []
    for index, photo in enumerate(kept):
        first = assignments[photo.key]
        for other in kept[index + 1:]:
            second = assignments[other.key]
            if first.split == second.split or first.group == second.group:
                continue
            distance = (photo.visual_signature ^ other.visual_signature).bit_count()
            if distance <= 4:
                suspected.append({
                    "source_key_a": photo.key, "split_a": first.split,
                    "source_key_b": other.key, "split_b": second.split, "hash_distance": distance,
                })
    return rows, suspected


def limit_samples(samples, limit, key):
    if limit is None:
        return samples
    counts = Counter()
    selected = []
    for sample in samples:
        group = key(sample)
        if counts[group] < limit:
            selected.append(sample)
            counts[group] += 1
    return selected


def output_name(key, suffix):
    source = key.split("/", 1)[0]
    identifier = sha256(key.encode("utf-8")).hexdigest()[:20]
    return f"{source}_{identifier}{suffix.lower()}"


def write_json(path, item):
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_json_lines(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(dataset, counts, rows, candidates, exclusions, source_names, limit):
    meter_groups = {row["meter_group"] for row in rows if row["meter_group"] is not None}
    return {
        "dataset": dataset,
        "counts": {source: dict(by_split) for source, by_split in counts.items()},
        "sources": {source: SOURCE_INFO[source] for source in source_names},
        "split_catalog_sources": {source: SOURCE_INFO[source] for source in ELECTRIC_SOURCES},
        "limit_per_source_split": limit,
        "electricity_photos_indexed": len(rows),
        "known_meter_groups": len(meter_groups),
        "photos_without_explicit_meter_group": sum(row["meter_group"] is None for row in rows),
        "suspected_cross_split_visual_pairs": len(candidates),
        "exclusions": dict(sorted(Counter(row["reason"] for row in exclusions).items())),
        "split_seed": SPLIT_SEED,
        "split_status": "provisional; review candidate overlaps and meter grouping before benchmarking",
    }


def save_audit(output, summary, rows, candidates, exclusions, samples):
    write_json(output / "summary.json", summary)
    write_json_lines(output / "split-map.jsonl", rows)
    write_json_lines(output / "suspected-duplicates.jsonl", candidates)
    write_json_lines(output / "exclusions.jsonl", exclusions)
    write_json_lines(output / "manifest.jsonl", samples)


@contextmanager
def new_output(output):
    """Publish a complete output directory without replacing an existing dataset."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        yield stage
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}.")
        stage.rename(output)
