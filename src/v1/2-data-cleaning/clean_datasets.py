"""Audit prepared meter datasets and export reviewed, cleaned copies."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

CLEANING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CLEANING_DIR.parent / "1-data-preparation"))

from preparation import (
    PROJECT_ROOT, SPLITS, crop_bounds, limit_samples, new_output, valid_box,
    write_json, write_json_lines,
)


PREPARED = PROJECT_ROOT / ".local-data" / "prepared"
PREPARED_CLEAN = PREPARED.with_name("prepared-clean")
LOCALIZATION_DRYAD = "localization-dryad"
DETECTOR_DATASETS = {"localization", LOCALIZATION_DRYAD}
REVIEW = CLEANING_DIR / ".local-data"
DATASETS = ("localization", "reading-digits")
DIGITS = re.compile(r"[0-9]+")
ACTIONS = {
    "sample": {"keep", "exclude", "uncertain"},
    "overlap": {"same_capture", "same_meter", "different", "uncertain"},
    "conflicting_readings": {"correct_reading", "exclude_all", "uncertain"},
    "conflicting_windows": {"exclude_all", "uncertain"},
}


@dataclass
class Sample:
    dataset: str
    row: dict
    boxes: list = field(default_factory=list)
    sha: str | None = None
    size: tuple[int, int] | None = None
    scores: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    reason: str | None = None
    related: str | None = None

    @property
    def key(self):
        return self.row["source_key"]

    @property
    def split(self):
        return self.row["split"]

    @property
    def source(self):
        return self.row["source"]

    @property
    def image(self):
        return self.row["image"]

    def preview(self):
        return {
            **self.row, "dataset": self.dataset, "boxes": self.boxes,
            "size": self.size, "scores": self.scores, "sha256": self.sha,
        }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def indexed(items, key, description):
    result = {}
    for item in items:
        value = key(item)
        if value in result:
            raise ValueError(f"{description} has a repeated key: {value!r}")
        result[value] = item
    return result


def safe_image_path(name, split):
    if not isinstance(name, str) or "\\" in name or ":" in name:
        return False
    parts = PurePosixPath(name).parts
    return len(parts) == 2 and parts[0] == split and parts[1] != ".." and name == "/".join(parts)


def reader_labels(directory):
    labels = {}
    for split in SPLITS:
        with (directory / f"rec_gt_{split}.txt").open(encoding="utf-8") as handle:
            for line in handle:
                image, separator, text = line.rstrip("\r\n").partition("\t")
                if not separator or not safe_image_path(image, split):
                    raise ValueError(f"Malformed recognition row in {directory.name}/{split}: {line!r}")
                if image in labels:
                    raise ValueError(f"Repeated recognition image: {image}")
                labels[image] = text
    return labels


def detector_labels(directory):
    images = {}
    for split in SPLITS:
        coco = read_json(directory / split / "_annotations.coco.json")
        categories = [row["id"] for row in coco["categories"] if row["name"] == "reading_window"]
        if len(categories) != 1 or len(coco["categories"]) != 1:
            raise ValueError(f"Expected one reading_window category in {split}.")
        by_id = indexed(coco["images"], lambda row: row["id"], f"COCO {split} images")
        indexed(coco["annotations"], lambda row: row["id"], f"COCO {split} annotations")
        by_image = defaultdict(list)
        for annotation in coco["annotations"]:
            if annotation["image_id"] not in by_id:
                raise ValueError(f"COCO {split} annotation refers to an unknown image.")
            by_image[annotation["image_id"]].append(annotation)
        for image_id, image in by_id.items():
            name = f"{split}/{image['file_name']}"
            if not safe_image_path(name, split) or name in images:
                raise ValueError(f"Invalid or repeated COCO image: {name!r}")
            images[name] = (image, by_image[image_id], categories[0])
    return images


def is_valid_box(box, size):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(value) in (int, float) for value in box)
            and valid_box(box, *size))


def image_scores(image):
    small = image.convert("L")
    small.thumbnail((256, 256), Image.Resampling.BILINEAR)
    levels = np.asarray(small, dtype=np.float32)
    center = levels[1:-1, 1:-1]
    if center.size:
        laplacian = (4 * center - levels[:-2, 1:-1] - levels[2:, 1:-1]
                     - levels[1:-1, :-2] - levels[1:-1, 2:])
        sharpness = float(laplacian.var())
    else:
        sharpness = 0.0
    return sharpness, float((levels >= 250).mean())


def inspect_image(sample, directory, annotation):
    if annotation is None:
        sample.reason = "missing_annotation"
        return
    if sample.dataset == "reading-digits":
        text = sample.row.get("digits")
        if not isinstance(text, str) or DIGITS.fullmatch(text) is None or text != annotation:
            sample.reason = "invalid_or_mismatched_reading"
            return
    try:
        contents = (directory / sample.image).read_bytes()
        with Image.open(BytesIO(contents)) as image:
            image.load()
            sample.size = image.size
            if sample.dataset in DETECTOR_DATASETS:
                metadata, annotations, category = annotation
                # Dropping just one box can turn that display into an unlabeled target.
                if sample.size != (metadata["width"], metadata["height"]) or sample.size != (
                        sample.row["width"], sample.row["height"]):
                    sample.reason = "image_size_mismatch"
                    return
                if (not annotations or len(annotations) != sample.row["window_count"]
                        or any(a["category_id"] != category or not is_valid_box(a["bbox"], sample.size)
                               for a in annotations)):
                    sample.reason = "invalid_reading_windows"
                    return
                sample.boxes = [a["bbox"] for a in annotations]
                regions = [image.crop(crop_bounds(box)) for box in sample.boxes]
                if any(min(box[2:]) < 16 for box in sample.boxes):
                    sample.flags.append("tiny_window")
            else:
                regions = [image]
                if sample.size[1] < 16 or sample.size[0] / len(sample.row["digits"]) < 8:
                    sample.flags.append("tiny_crop")
            scores = [image_scores(region) for region in regions]
            sample.scores = {"sharpness": min(score[0] for score in scores),
                             "bright_fraction": max(score[1] for score in scores)}
    except FileNotFoundError:
        sample.reason = "missing_image"
        return
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        sample.reason = "unreadable_image"
        return

    sample.sha = sha256(contents).hexdigest()
    if sample.source == "sipl":
        sample.flags.append("check_for_stock_watermark")
    if sample.row.get("wheel_in_transition"):
        sample.flags.append("wheel_transition")
    if sample.row.get("reversed_crop"):
        sample.flags.append("publisher_reversed_flag")


def load_dataset(prepared, dataset, annotations=None):
    directory = prepared / dataset
    rows = indexed(read_jsonl(directory / "manifest.jsonl"), lambda row: row["source_key"],
                   f"{dataset} manifest")
    images = indexed(rows.values(), lambda row: row["image"], f"{dataset} images")
    if annotations is None:
        annotations = detector_labels(directory) if dataset in DETECTOR_DATASETS else reader_labels(directory)
    orphan_labels = set(annotations) - images.keys()
    if orphan_labels:
        example = min(orphan_labels)
        raise ValueError(f"{dataset}: {len(orphan_labels)} annotations have no manifest row, including {example}.")
    samples = []
    for row in rows.values():
        sample = Sample(dataset, row)
        if sample.split not in SPLITS or not safe_image_path(sample.image, sample.split):
            sample.reason = "invalid_manifest_path"
        elif sample.source == "dryad" and sample.split != "train":
            sample.reason = "dryad_outside_training"
        else:
            inspect_image(sample, directory, annotations.get(sample.image))
        samples.append(sample)
    return samples


def load_samples(prepared):
    return [sample for dataset in DATASETS for sample in load_dataset(prepared, dataset)]


def flag_visual_quality(samples):
    training = defaultdict(list)
    for sample in samples:
        if sample.scores and sample.split == "train":
            training[sample.dataset, sample.source].append(sample.scores)

    cutoffs = {}
    for key, scores in sorted(training.items()):
        if len(scores) >= 10:
            cutoffs[key] = {
                "sharpness": float(np.quantile([score["sharpness"] for score in scores], .05)),
                "bright_fraction": max(.05, float(np.quantile([score["bright_fraction"] for score in scores], .95))),
            }
    for sample in samples:
        cutoff = cutoffs.get((sample.dataset, sample.source))
        if cutoff and sample.scores:
            if sample.scores["sharpness"] < cutoff["sharpness"]:
                sample.flags.append("possible_blur")
            if sample.scores["bright_fraction"] > cutoff["bright_fraction"]:
                sample.flags.append("possible_glare_or_bright_background")
    return [{"dataset": dataset, "source": source, **values}
            for (dataset, source), values in cutoffs.items()]


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def review_case(kind, reasons, members, **details):
    members = sorted(members, key=lambda row: (row["dataset"] or "", row["source_key"]))
    identity = [(row["dataset"], row["source_key"], row.get("sha256")) for row in members]
    identifier = sha256(canonical_json([kind, identity]).encode("utf-8")).hexdigest()[:20]
    return {"case_id": f"{kind}-{identifier}", "kind": kind, "reasons": reasons,
            "members": members, **details}


def priority(sample):
    return (-SPLITS.index(sample.split), sample.source == "dryad", sample.key)


def remove_exact_duplicates(samples):
    groups = defaultdict(list)
    for sample in samples:
        if sample.reason is None:
            groups[sample.dataset, sample.sha].append(sample)

    cases = []
    for (dataset, _), group in groups.items():
        if len(group) == 1:
            continue
        if dataset == "reading-digits":
            labels = {sample.row["digits"] for sample in group}
            kind = "conflicting_readings"
        else:
            labels = {tuple(sorted(tuple(box) for box in sample.boxes)) for sample in group}
            kind = "conflicting_windows"
        if len(labels) > 1:
            for sample in group:
                sample.reason = kind
            cases.append(review_case(kind, [kind], [sample.preview() for sample in group]))
        else:
            keep, *duplicates = sorted(group, key=priority)
            for duplicate in duplicates:
                duplicate.reason = "exact_duplicate"
                duplicate.related = keep.key
    return cases


def overlap_cases(prepared, samples):
    localization = prepared / "localization"
    photos = {row["source_key"]: row for row in read_jsonl(localization / "split-map.jsonl")}
    by_key = defaultdict(list)
    for sample in samples:
        by_key[sample.key].append(sample.preview())
    cases = []
    for pair in read_jsonl(localization / "suspected-duplicates.jsonl"):
        keys = (pair["source_key_a"], pair["source_key_b"])
        members = []
        for key in keys:
            members.extend(by_key.get(key, []))
            if not any(row.get("dataset") == "localization" for row in by_key.get(key, [])):
                members.append({**photos[key], "dataset": None})
        cases.append(review_case("overlap", ["suspected_split_overlap"], members,
                                 source_keys=sorted(keys), hash_distance=pair["hash_distance"]))
    return cases


def audit(prepared):
    samples = load_samples(prepared)
    cutoffs = flag_visual_quality(samples)
    cases = remove_exact_duplicates(samples)
    cases.extend(overlap_cases(prepared, samples))
    cases.extend(review_case("sample", sample.flags, [sample.preview()])
                 for sample in samples if sample.flags and sample.reason is None)
    cases.sort(key=lambda case: ({"overlap": 0, "conflicting_readings": 1, "conflicting_windows": 1,
                                  "sample": 2}[case["kind"]], case["case_id"]))
    indexed(cases, lambda case: case["case_id"], "Review cases")
    state = [(s.dataset, s.row, s.boxes, s.sha, s.reason) for s in samples]
    audit_id = sha256(canonical_json([state, cases]).encode("utf-8")).hexdigest()
    return samples, cases, cutoffs, audit_id


def count_samples(samples):
    counts = defaultdict(Counter)
    for sample in samples:
        counts[sample.dataset, sample.source, sample.split][sample.reason or "retained"] += 1
    return [{"dataset": dataset, "source": source, "split": split,
             "counts": dict(sorted(reasons.items()))}
            for (dataset, source, split), reasons in sorted(counts.items())]


def exclusions(samples):
    return [{"dataset": s.dataset, "split": s.split, "source": s.source,
             "source_key": s.key, "image": s.image, "reason": s.reason, "related_source_key": s.related}
            for s in samples if s.reason]


def save_audit(output, prepared, samples, cases, cutoffs, audit_id):
    summary = {
        "audit_id": audit_id, "prepared_root": str(prepared), "counts": count_samples(samples),
        "input_summaries": {name: read_json(prepared / name / "summary.json") for name in DATASETS},
        "review_cases": dict(Counter(case["kind"] for case in cases)),
        "review_reasons": dict(Counter(reason for case in cases for reason in case["reasons"])),
        "visual_flag_thresholds": cutoffs,
    }
    with new_output(output) as stage:
        write_json(stage / "summary.json", summary)
        write_json_lines(stage / "review-cases.jsonl", cases)
        write_json_lines(stage / "exclusions.jsonl", exclusions(samples))
    return summary


def apply_decisions(samples, cases, audit_id, path):
    review = read_json(path)
    if review["audit_id"] != audit_id:
        raise ValueError("Review decisions belong to a different audit. Use the matching gallery.")
    case_by_id = {case["case_id"]: case for case in cases}
    decisions = indexed(review["decisions"], lambda row: row["case_id"], "Review decisions")
    sample_by_key = {(sample.dataset, sample.key): sample for sample in samples}
    connected = {}
    source_splits = {}

    for case_id, decision in decisions.items():
        if case_id not in case_by_id:
            raise ValueError(f"Unknown review case: {case_id}")
        case = case_by_id[case_id]
        kind = case["kind"]
        action = decision.get("action")
        if action not in ACTIONS[kind]:
            raise ValueError(f"Invalid action {action!r} for {case_id}")
        if action == "exclude":
            member, = case["members"]
            sample_by_key[member["dataset"], member["source_key"]].reason = "reviewed_exclusion"
        elif action == "correct_reading":
            reading = decision.get("reading")
            if not isinstance(reading, str) or DIGITS.fullmatch(reading) is None:
                raise ValueError(f"Enter a digit string for {case_id}, preserving leading zeros.")
            group = sorted((sample_by_key[m["dataset"], m["source_key"]] for m in case["members"]),
                           key=priority)
            keep, *duplicates = group
            keep.row = {**keep.row, "digits": reading, "label_source": "confirmed_cleaning_review",
                        "pre_review_digits": keep.row["digits"]}
            keep.reason = None
            for sample in duplicates:
                sample.reason = "exact_duplicate"
                sample.related = keep.key
        elif action in {"same_capture", "same_meter"}:
            left, right = case["source_keys"]
            group = connected.get(left, {left}) | connected.get(right, {right})
            for key in group:
                connected[key] = group
            source_splits.update((m["source_key"], m["split"]) for m in case["members"])

    for sample in samples:
        if sample.reason is not None or sample.key not in connected:
            continue
        group = connected[sample.key]
        winning_split = max((source_splits[key] for key in group), key=SPLITS.index)
        if sample.split != winning_split:
            sample.reason = "confirmed_split_overlap"
            sample.related = min(key for key in group if source_splits[key] == winning_split)
    return len(decisions)


def remove_reviewed_pixel_duplicates(samples, prepared):
    """Drop redundant versions of byte-distinct crops resolved during review."""
    by_pixels = defaultdict(list)
    for sample in samples:
        if sample.reason is not None or sample.row.get("label_source") != "confirmed_cleaning_review":
            continue
        contents = (prepared / sample.dataset / sample.image).read_bytes()
        if sha256(contents).hexdigest() != sample.sha:
            raise ValueError(f"Prepared image changed during cleaning: {sample.image}")
        with Image.open(BytesIO(contents)) as image:
            rgb = image.convert("RGB")
            key = (rgb.size, sha256(rgb.tobytes()).digest())
        by_pixels[key].append(sample)

    for group in by_pixels.values():
        if len({sample.row["digits"] for sample in group}) > 1:
            for sample in group:
                sample.reason = "conflicting_reviewed_pixel_duplicates"
            continue
        keep, *duplicates = sorted(group, key=priority)
        for duplicate in duplicates:
            duplicate.reason = "reviewed_pixel_duplicate"
            duplicate.related = keep.key


def copy_verified(prepared, destination, sample):
    path = prepared / sample.dataset / sample.image
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != sample.sha:
        raise ValueError(f"Prepared image changed during cleaning: {path}")
    (destination / sample.image).write_bytes(contents)


def write_clean_dataset(destination, prepared, dataset, selected):
    manifest = []
    by_split = defaultdict(list)
    for sample in selected:
        by_split[sample.split].append(sample)
    for split in SPLITS:
        directory = destination / split
        directory.mkdir()
        images, annotations, readings = [], [], []
        for sample in by_split[split]:
            copy_verified(prepared, destination, sample)
            manifest.append(sample.row)
            if dataset == "reading-digits":
                readings.append(f"{sample.image}\t{sample.row['digits']}\n")
                continue
            image_id = len(images) + 1
            width, height = sample.size
            images.append({"id": image_id, "file_name": PurePosixPath(sample.image).name,
                           "width": width, "height": height})
            for x, y, w, h in sample.boxes:
                annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                    "category_id": 1, "bbox": [x, y, w, h],
                                    "area": w * h, "iscrowd": 0})
        if dataset == "reading-digits":
            (destination / f"rec_gt_{split}.txt").write_text("".join(readings), encoding="utf-8",
                                                            newline="\n")
        else:
            write_json(directory / "_annotations.coco.json", {
                "images": images, "annotations": annotations,
                "categories": [{"id": 1, "name": "reading_window", "supercategory": "utility_meter"}],
            })
    write_json_lines(destination / "manifest.jsonl", manifest)


def export_datasets(output, prepared, samples, audit_id, limit, reviewed):
    selected = limit_samples([sample for sample in samples if sample.reason is None], limit,
                             lambda sample: (sample.dataset, sample.source, sample.split))
    with new_output(output) as stage:
        for dataset in DATASETS:
            destination = stage / dataset
            destination.mkdir()
            write_clean_dataset(destination, prepared, dataset,
                                (sample for sample in selected if sample.dataset == dataset))
        write_json_lines(stage / "exclusions.jsonl", exclusions(samples))
        write_json(stage / "summary.json", {
            "audit_id": audit_id, "prepared_root": str(prepared), "review_decisions": reviewed,
            "limit_per_source_split": limit, "eligible_and_excluded": count_samples(samples),
            "exported": count_samples(selected),
            "input_summaries": {name: read_json(prepared / name / "summary.json") for name in DATASETS},
        })
    return len(selected)


def export_localization_dryad(output, prepared, cleaned_baseline):
    baseline = cleaned_baseline / "localization"
    baseline_summary = read_json(cleaned_baseline / "summary.json")
    variant_root = prepared / LOCALIZATION_DRYAD
    input_summary = read_json(variant_root / "summary.json")
    if any(report["limit_per_source_split"] is not None for report in (baseline_summary, input_summary)):
        raise ValueError("The Dryad variant requires full prepared and cleaned localization inputs.")
    annotations = detector_labels(variant_root)
    samples = load_dataset(prepared, LOCALIZATION_DRYAD, annotations)
    original = read_jsonl(prepared / "localization" / "manifest.jsonl")
    electricity = [sample for sample in samples if sample.source != "dryad"]
    if original != [sample.row for sample in electricity]:
        raise ValueError("Dryad variant and electricity baseline have different prepared photos or splits.")
    if not any(sample.source == "dryad" for sample in samples):
        raise ValueError("The prepared Dryad variant contains no water-meter photos.")

    retained_electric = {row["source_key"]: row for row in read_jsonl(baseline / "manifest.jsonl")}
    baseline_exclusions = {row["source_key"]: row["reason"]
                           for row in read_jsonl(cleaned_baseline / "exclusions.jsonl")
                           if row["dataset"] == "localization"}
    keys = {sample.key for sample in electricity}
    if (keys != retained_electric.keys() | baseline_exclusions.keys()
            or retained_electric.keys() & baseline_exclusions.keys()):
        raise ValueError("The cleaned baseline does not account for the prepared electricity photos.")

    cleaned_annotations = detector_labels(baseline)
    for sample in electricity:
        if sample.key in baseline_exclusions:
            sample.reason = baseline_exclusions[sample.key]
            continue
        _, boxes, _ = cleaned_annotations[sample.image]
        if (sample.row != retained_electric[sample.key] or sample.boxes != [box["bbox"] for box in boxes]
                or sample.sha != sha256((baseline / sample.image).read_bytes()).hexdigest()):
            raise ValueError(f"Cleaned electricity baseline differs from the variant for {sample.key}.")

    cutoffs = flag_visual_quality(samples)
    duplicates = remove_exact_duplicates(samples)
    selected = [sample for sample in samples if sample.reason is None]
    if {sample.key for sample in selected if sample.source != "dryad"} != retained_electric.keys():
        raise ValueError("Cleaned Dryad labels or duplicates would change the electricity baseline.")
    cases = duplicates + [
        review_case("sample", sample.flags, [sample.preview()])
        for sample in selected if sample.source == "dryad" and sample.flags
    ]
    with new_output(output) as stage:
        write_clean_dataset(stage, prepared, LOCALIZATION_DRYAD, selected)
        write_json_lines(stage / "exclusions.jsonl", exclusions(samples))
        write_json_lines(stage / "review-cases.jsonl", cases)
        write_json(stage / "summary.json", {
            "dataset": LOCALIZATION_DRYAD,
            "prepared_root": str(prepared),
            "electricity_baseline": str(baseline),
            "baseline_audit_id": baseline_summary["audit_id"],
            "inherited_review_decisions": baseline_summary["review_decisions"],
            "input_summary": input_summary,
            "eligible_and_excluded": count_samples(samples),
            "exported": count_samples(selected),
            "visual_flag_thresholds": cutoffs,
            "new_review_reasons": dict(Counter(reason for case in cases for reason in case["reasons"])),
        })
    return len(selected)


def main():
    from preparation import positive_int

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "export"))
    parser.add_argument("--prepared-root", type=Path, default=PREPARED)
    parser.add_argument("--output", type=Path, help="fresh audit report or export directory")
    parser.add_argument("--decisions", type=Path, help="explicitly apply confirmed notebook decisions to an export")
    parser.add_argument("--limit-per-source-split", type=positive_int, help="bound the number of exported samples")
    parser.add_argument("--localization-dryad", action="store_true",
                        help="clean the Dryad localization variant using the existing full cleaned baseline")
    parser.add_argument("--cleaned-baseline", type=Path, default=PREPARED_CLEAN,
                        help="cleaned electricity export root for --localization-dryad")
    args = parser.parse_args()
    if args.command == "audit" and (args.decisions or args.limit_per_source_split):
        parser.error("--decisions and --limit-per-source-split apply only to export")
    prepared = args.prepared_root.resolve()
    if args.localization_dryad:
        if args.command != "export" or args.decisions or args.limit_per_source_split:
            parser.error("--localization-dryad exports a full variant and inherits decisions from the cleaned baseline")
        baseline = args.cleaned_baseline.resolve()
        output = (args.output or baseline / LOCALIZATION_DRYAD).resolve()
        if output.exists() or output.is_relative_to(prepared):
            parser.error("choose a fresh variant output directory outside the prepared inputs")
        count = export_localization_dryad(output, prepared, baseline)
        print(f"Exported {count:,} localization photos with the cleaned electricity baseline.")
        print(f"Wrote {output}")
        return
    default_export = "prepared-clean-sample" if args.limit_per_source_split else "prepared-clean"
    output = (args.output or (REVIEW / "audit" if args.command == "audit"
                              else PROJECT_ROOT / ".local-data" / default_export)).resolve()
    if output.exists() or output.is_relative_to(prepared):
        parser.error("choose a fresh output directory outside the prepared inputs")
    samples, cases, cutoffs, audit_id = audit(prepared)
    if args.command == "audit":
        summary = save_audit(output, prepared, samples, cases, cutoffs, audit_id)
        print(f"Audited {len(samples):,} prepared items. Review cases: {summary['review_cases']}")
    else:
        reviewed = apply_decisions(samples, cases, audit_id, args.decisions) if args.decisions else 0
        if reviewed:
            remove_reviewed_pixel_duplicates(samples, prepared)
        count = export_datasets(output, prepared, samples, audit_id, args.limit_per_source_split, reviewed)
        print(f"Exported {count:,} items. Applied {reviewed:,} review decisions.")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
