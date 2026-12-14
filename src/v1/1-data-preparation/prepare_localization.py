"""Build COCO reading-window datasets with optional Dryad training photos."""

import csv
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import PurePosixPath
from random import Random
from zipfile import ZipFile

from PIL import Image

from preparation import (
    ELECTRIC_SOURCES, SPLIT_SEED, SPLITS, Box, Photo, archive_path, assign_splits, catalog_electric,
    common_parser, issue, limit_samples, load_meter_groups, new_output, output_name,
    padded_digit_box, positive_int, save_audit, split_audit, summarize, valid_box, write_json,
)


DRYAD_TRAIN = "Word-Wheel_Water_Meter_Dataset/detection/train"
DEFAULT_DRYAD_COUNT = 448
DRYAD_FLAGS = ("clear", "blurry", "dial_stained", "soil_covered", "dark", "reflective", "six_digit")


@dataclass(frozen=True)
class Sample:
    photo: Photo
    split: str
    boxes: tuple[Box, ...]
    box_source: str
    digits_outside_display: int
    mask_member: str | None = None
    challenge_flags: tuple[str, ...] = ()


def localization_samples(photos, assignments, exclusions):
    used = set()
    samples = []
    # Published window boxes take priority over digit-derived boxes for byte-identical photos.
    priority = {source: i for i, source in enumerate(ELECTRIC_SOURCES)}
    for photo in sorted(photos, key=lambda p: (priority[p.source], p.key)):
        split = assignments[photo.key]
        if not split.eligible:
            exclusions.append(issue(photo.key, "overlap_with_held_out_split", kept_split=split.split))
            continue

        if photo.source == "yuva-eb":
            box = padded_digit_box(photo)
            windows = [box] if box else []
            box_source = "padded_digit_union"
        else:
            reading_classes = {"reading"} if photo.source == "emr" else {"analog meter", "digital meter"}
            windows = [box for label, box in photo.labels if label.strip().casefold() in reading_classes]
            box_source = "published_reading_window"

        boxes = tuple(dict.fromkeys(box for box in windows if valid_box(box, photo.width, photo.height)))
        invalid = sum(not valid_box(box, photo.width, photo.height) for box in windows)
        if invalid:
            exclusions.append(issue(photo.key, "invalid_window_boxes", count=invalid))
        if not boxes:
            exclusions.append(issue(photo.key, "no_valid_reading_window"))
            continue
        if photo.fingerprint in used:
            exclusions.append(issue(photo.key, "exact_duplicate_photo"))
            continue

        digits_outside = sum(
            not any(left <= x + width / 2 <= left + w and top <= y + height / 2 <= top + h
                    for left, top, w, h in boxes)
            for _, (x, y, width, height) in photo.digits
        )
        used.add(photo.fingerprint)
        samples.append(Sample(photo, split.split, boxes, box_source, digits_outside))
    return samples


def dryad_samples(archive, count, electric_samples, exclusions):
    members = set(archive.namelist())
    image_dir = f"{DRYAD_TRAIN}/train_img/"
    mask_dir = f"{DRYAD_TRAIN}/train_seg_label/"
    with TextIOWrapper(archive.open(f"{DRYAD_TRAIN}/train_class_label_CSV.csv"),
                       encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.reader(handle))
    Random(SPLIT_SEED).shuffle(rows)
    byte_hashes = {sample.photo.fingerprint for sample in electric_samples}
    pixel_hashes = set()
    samples = []
    for filename, *flags in rows:
        source_id = f"detection/{filename}"
        key = f"dryad/train/{source_id}"
        image_member, mask_member = image_dir + filename, mask_dir + filename
        if (image_member not in members or mask_member not in members or len(flags) != len(DRYAD_FLAGS)
                or any(flag not in {"0", "1"} for flag in flags)):
            exclusions.append(issue(key, "invalid_dryad_image_mask_pair"))
            continue
        try:
            contents = archive.read(image_member)
            with Image.open(BytesIO(contents)) as image, archive.open(mask_member) as stream, Image.open(stream) as mask:
                width, height = image.size
                bounds = mask.convert("L").getbbox()
                if mask.size != image.size or bounds is None:
                    exclusions.append(issue(key, "invalid_dryad_register_mask"))
                    continue
                if image.getexif().get(274, 1) != 1:
                    exclusions.append(issue(key, "unsupported_dryad_orientation"))
                    continue
                rgb = image.convert("RGB")
                pixels = (rgb.size, sha256(rgb.tobytes()).digest())
        except (OSError, ValueError, Image.DecompressionBombError):
            exclusions.append(issue(key, "unreadable_dryad_image_or_mask"))
            continue
        fingerprint = sha256(contents).hexdigest()
        if fingerprint in byte_hashes or pixels in pixel_hashes:
            exclusions.append(issue(key, "exact_duplicate_photo"))
            continue
        left, top, right, bottom = bounds
        box = (left, top, right - left, bottom - top)
        photo = Photo("dryad", "train", source_id, image_member, width, height, (),
                      fingerprint, 0, 1)
        challenges = tuple(name for name, flag in zip(DRYAD_FLAGS, flags, strict=True) if flag == "1")
        samples.append(Sample(photo, "train", (box,), "dryad_mask_bounds", 0, mask_member, challenges))
        byte_hashes.add(fingerprint)
        pixel_hashes.add(pixels)
        if len(samples) == count:
            break
    if len(samples) != count:
        raise ValueError(f"Dryad has only {len(samples)} usable pairs for the requested {count} training photos.")
    return samples


def write_dataset(output, samples, archives):
    rows = []
    by_split = defaultdict(list)
    for sample in samples:
        by_split[sample.split].append(sample)

    for split in SPLITS:
        directory = output / split
        directory.mkdir()
        images = []
        annotations = []
        for image_id, sample in enumerate(by_split[split], 1):
            photo = sample.photo
            suffix = PurePosixPath(photo.member).suffix if photo.orientation == 1 else ".png"
            filename = output_name(photo.key, suffix)
            archive = archives[photo.source]
            if photo.orientation == 1:
                (directory / filename).write_bytes(archive.read(photo.member))
            else:
                # Retain the annotation pixel axes while preventing downstream EXIF auto-rotation.
                with archive.open(photo.member) as stream, Image.open(stream) as image:
                    pixels = image.convert("RGB")
                    pixels.info.clear()
                    pixels.save(directory / filename)
            images.append({"id": image_id, "file_name": filename, "width": photo.width, "height": photo.height})
            for x, y, w, h in sample.boxes:
                annotations.append({
                    "id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                    "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                })
            row = {
                "source_key": photo.key, "source": photo.source, "member": photo.member,
                "published_split": photo.source_split, "split": split,
                "image": f"{split}/{filename}", "width": photo.width, "height": photo.height,
                "window_count": len(sample.boxes), "label_source": sample.box_source,
                "display_type": photo.display_type, "digit_centers_outside_windows": sample.digits_outside_display,
            }
            if sample.mask_member is not None:
                row.update(mask_member=sample.mask_member, challenge_flags=sample.challenge_flags)
            rows.append(row)
        write_json(directory / "_annotations.coco.json", {
            "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "reading_window", "supercategory": "utility_meter"}],
        })
    return rows


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--include-dryad", action="store_true",
                        help="add a sample from Dryad detection training masks")
    parser.add_argument("--dryad-count", type=positive_int, default=DEFAULT_DRYAD_COUNT,
                        help=f"Dryad training photos to add with --include-dryad (default: {DEFAULT_DRYAD_COUNT})")
    args = parser.parse_args()
    name = "localization-dryad" if args.include_dryad else "localization"
    if args.limit_per_source_split is not None:
        name += "-sample"
    sources = (*ELECTRIC_SOURCES, "dryad") if args.include_dryad else ELECTRIC_SOURCES
    output = args.output or args.data_root / "prepared" / name
    with ExitStack() as stack:
        archives = {source: stack.enter_context(ZipFile(archive_path(args.data_root, source)))
                    for source in sources}
        photos, exclusions = catalog_electric(args.data_root, archives)
        assignments = assign_splits(photos, load_meter_groups(args.meter_groups, photos))
        rows, duplicates = split_audit(photos, assignments)
        eligible = localization_samples(photos, assignments, exclusions)
        if args.include_dryad:
            count = min(args.dryad_count, args.limit_per_source_split or args.dryad_count)
            eligible.extend(dryad_samples(archives["dryad"], count, eligible, exclusions))
        samples = limit_samples(eligible, args.limit_per_source_split,
                                lambda sample: (sample.photo.source, sample.split))
        counts = defaultdict(Counter)
        for sample in samples:
            counts[sample.photo.source][sample.split] += 1
        summary = summarize(name, counts, rows, duplicates, exclusions, sources,
                            args.limit_per_source_split)
        summary["window_boxes"] = sum(len(sample.boxes) for sample in samples)
        summary["images_with_digit_centers_outside_windows"] = sum(
            sample.digits_outside_display > 0 for sample in samples
        )
        if args.include_dryad:
            summary["dryad_train_limit"] = args.dryad_count
            summary["dryad_training_flags"] = dict(Counter(
                flag for sample in samples for flag in sample.challenge_flags))
        if not args.dry_run:
            with new_output(output) as stage:
                manifest = write_dataset(stage, samples, archives)
                save_audit(stage, summary, rows, duplicates, exclusions, manifest)
            print(f"Wrote {output.resolve()}")
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
