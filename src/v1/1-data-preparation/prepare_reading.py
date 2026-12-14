"""Build a digit-only PaddleOCR dataset with Dryad training crops by default."""

import csv
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import TextIOWrapper
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from preparation import (
    ELECTRIC_SOURCES, PROJECT_ROOT, SPLITS, Box, archive_path, assign_splits, catalog_electric,
    common_parser, crop_bounds, issue, limit_samples, load_meter_groups, new_output,
    ordered_digits, output_name, padded_digit_box, save_audit, split_audit,
    summarize, valid_box,
)


SIPL_REVIEW_FILE = Path(__file__).with_name("sipl-rolling-reading-labels.json")
DRYAD_PREFIX = "Word-Wheel_Water_Meter_Dataset/recognition"


@dataclass(frozen=True)
class Reading:
    key: str
    source: str
    member: str
    source_split: str | None
    split: str
    digits: str
    label_source: str
    source_text: str
    display_type: str
    box: Box | None
    source_dimensions: tuple[int, int] | None
    wheel_in_transition: bool | None
    reversed_crop: bool | None = None


def read_sipl_reviews(data_root, photos):
    path = SIPL_REVIEW_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    if sha256(archive_path(data_root, "sipl").read_bytes()).hexdigest() != data["source"]["archive_sha256"]:
        raise ValueError(f"{path} does not match the SIPL archive checksum.")
    analog = {photo.key: photo for photo in photos if photo.source == "sipl" and photo.display_type == "rolling"}
    entries = {}
    for entry in data["entries"]:
        key = f"sipl/{entry['split']}/{entry['image_id']}"
        if key not in analog or key in entries:
            raise ValueError(f"{path}: expected a unique analog photo key, got {key}.")
        original = "".join(label for label, _ in ordered_digits(analog[key]))
        if entry["source_digits"] != original:
            raise ValueError(f"{path}: original digit preview changed for {key}.")
        reading = entry["reading"]
        if reading is not None and (not isinstance(reading, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", reading)):
            raise ValueError(f"{path}: reading for {key} must be a digit string or null.")
        entries[key] = entry
    return entries


def electricity_readings(photos, assignments, reviews, exclusions):
    by_fingerprint = defaultdict(list)
    # Prefer manually reviewed SIPL crops to derived YUVA crops when their strings agree.
    for photo in sorted(photos, key=lambda item: (item.source != "sipl", item.key)):
        if photo.source == "emr":
            continue
        assigned = assignments[photo.key]
        if not assigned.eligible:
            exclusions.append(issue(photo.key, "overlap_with_held_out_split", kept_split=assigned.split))
            continue

        if photo.source == "sipl":
            review = reviews.get(photo.key)
            if review is None:
                exclusions.append(issue(photo.key, "no_reviewed_transcription"))
                continue
            source_text = review["reading"]
            if source_text is None:
                exclusions.append(issue(photo.key, "manual_reading_exclusion", detail=review["reason"]))
                continue
            boxes = [box for label, box in photo.labels if label == "analog meter"]
            if len(boxes) != 1 or not valid_box(boxes[0], photo.width, photo.height):
                exclusions.append(issue(photo.key, "no_single_valid_analog_register_box"))
                continue
            box = boxes[0]
            label_source = "manual_sipl_transcription"
            transition = review["wheel_in_transition"]
        else:
            box = padded_digit_box(photo)
            if box is None or len(photo.digits) != len(photo.labels):
                exclusions.append(issue(photo.key, "missing_or_invalid_digit_annotations"))
                continue
            source_text = "".join(label for label, _ in ordered_digits(photo))
            label_source = "yuva_digit_boxes_left_to_right"
            transition = None

        by_fingerprint[photo.fingerprint].append(Reading(
            photo.key, photo.source, photo.member, photo.source_split, assigned.split,
            source_text.replace(".", ""), label_source, source_text, photo.display_type,
            box, (photo.width, photo.height), transition,
        ))

    readings = []
    for copies in by_fingerprint.values():
        if len({sample.digits for sample in copies}) > 1:
            exclusions.extend(issue(sample.key, "conflicting_exact_duplicate_transcription") for sample in copies)
            continue
        readings.append(copies[0])
        exclusions.extend(issue(sample.key, "exact_duplicate_photo") for sample in copies[1:])
    return readings


def dryad_readings(archive, exclusions):
    photo_members = set(archive.namelist())
    by_width = []
    for width in (5, 6):
        subset = f"{DRYAD_PREFIX}/recognition_{width}-digit/train"
        manifest = f"{subset}/{width}-digit_train_rec_label_CSV.csv"
        samples = []
        seen = set()
        with TextIOWrapper(archive.open(manifest), encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                filename, label, reversed_flag, half_word, six_digit = row
                key = f"dryad/train/{width}-digit/{filename}"
                member = f"{subset}/{width}-digit_train_img/{filename}"
                if key in seen:
                    raise ValueError(f"Duplicate Dryad reading record: {key}")
                seen.add(key)
                flags = (reversed_flag, half_word, six_digit)
                if (member not in photo_members or not re.fullmatch(rf"[0-9]{{{width}}}", label)
                        or any(flag not in {"0", "1"} for flag in flags)
                        or (six_digit == "1") != (width == 6)):
                    exclusions.append(issue(key, "invalid_dryad_training_record"))
                    continue
                samples.append(Reading(
                    key, "dryad", member, "train", "train", label, "dryad_reading_csv",
                    label, "rolling_water", None, None, half_word == "1", reversed_flag == "1",
                ))
        by_width.append(samples)
    # Bounded trials exercise both crop lengths without giving Dryad a larger per-source limit.
    return [entry for pair in zip_longest(*by_width) for entry in pair if entry is not None]


def write_dataset(output, samples, archives):
    rows = []
    by_split = defaultdict(list)
    for sample in samples:
        by_split[sample.split].append(sample)

    for split in SPLITS:
        directory = output / split
        directory.mkdir()
        with (output / f"rec_gt_{split}.txt").open("w", encoding="utf-8", newline="\n") as handle:
            for sample in by_split[split]:
                archive = archives[sample.source]
                filename = output_name(sample.key, ".png" if sample.box is not None else ".jpg")
                if sample.box is None:
                    # Dryad images are already publisher-provided reading crops.
                    (directory / filename).write_bytes(archive.read(sample.member))
                else:
                    with archive.open(sample.member) as stream, Image.open(stream) as image:
                        if image.size != sample.source_dimensions:
                            raise ValueError(f"{sample.member}: image dimensions changed during the build.")
                        cropped = image.convert("RGB").crop(crop_bounds(sample.box))
                        cropped.info.clear()
                        cropped.save(directory / filename)
                relative_path = f"{split}/{filename}"
                handle.write(f"{relative_path}\t{sample.digits}\n")
                rows.append({
                    "source_key": sample.key, "source": sample.source, "member": sample.member,
                    "published_split": sample.source_split, "split": split,
                    "image": relative_path, "digits": sample.digits, "source_text": sample.source_text,
                    "label_source": sample.label_source, "display_type": sample.display_type,
                    "crop_bbox_xywh": sample.box, "wheel_in_transition": sample.wheel_in_transition,
                    "reversed_crop": sample.reversed_crop,
                })
    return rows


def main():
    parser = common_parser(__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--include-dryad", action="store_true",
                         help="include the published Dryad recognition train splits (default)")
    sources.add_argument("--electricity-only", action="store_false", dest="include_dryad",
                         help="use only electricity crops for comparison")
    parser.set_defaults(include_dryad=True)
    args = parser.parse_args()
    name = "reading-digits" if args.include_dryad else "reading-digits-electricity-only"
    if args.limit_per_source_split is not None:
        name += "-sample"
    output = args.output or args.data_root / "prepared" / name
    source_names = (*ELECTRIC_SOURCES, "dryad") if args.include_dryad else ELECTRIC_SOURCES
    with ExitStack() as stack:
        archives = {source: stack.enter_context(ZipFile(archive_path(args.data_root, source)))
                    for source in source_names}
        photos, exclusions = catalog_electric(args.data_root, archives)
        assignments = assign_splits(photos, load_meter_groups(args.meter_groups, photos))
        rows, duplicates = split_audit(photos, assignments)
        electric = electricity_readings(photos, assignments,
                                         read_sipl_reviews(args.data_root, photos), exclusions)
        water = dryad_readings(archives["dryad"], exclusions) if args.include_dryad else []
        samples = limit_samples(electric + water, args.limit_per_source_split,
                                lambda sample: (sample.source, sample.split))
        counts = defaultdict(Counter)
        for sample in samples:
            counts[sample.source][sample.split] += 1
        reading_sources = ("yuva-eb", "sipl", "dryad") if args.include_dryad else ("yuva-eb", "sipl")
        summary = summarize(name, counts, rows, duplicates, exclusions, reading_sources,
                            args.limit_per_source_split)
        summary["target"] = "digit transcription; preserve leading zeros and evaluate decimals separately"
        summary["review_file"] = SIPL_REVIEW_FILE.resolve().relative_to(PROJECT_ROOT).as_posix()
        summary["counts_by_display"] = dict(Counter(sample.display_type for sample in samples))
        if not args.dry_run:
            with new_output(output) as stage:
                manifest = write_dataset(stage, samples, archives)
                save_audit(stage, summary, rows, duplicates, exclusions, manifest)
            print(f"Wrote {output.resolve()}")
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
