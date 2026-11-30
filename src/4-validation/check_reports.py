"""Verify saved model selections and benchmark reports without running either model."""

import argparse
from pathlib import Path

from validate_detector import recall_matches
from validate_reader import score_predictions
from validation_paths import DEFAULT_OUTPUT, DETECTORS, load_json

MODES = ("full_frame", "manual_crop", "detector_crop")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_detector(output, name, split, report):
    rows = load_json(output / f"{name}-{split}-predictions.json")
    require(rows and len({row["source_key"] for row in rows}) == len(rows), "Invalid detector report keys.")
    matches = [recall_matches(row["predicted_boxes"], row["reference_boxes"]) for row in rows]
    require(matches == [row["matched"] for row in rows], f"Incorrect match counts for {name}/{split}.")
    total = sum(len(row["reference_boxes"]) for row in rows)
    summary = report["recall"]["all"]
    require((summary["matched"], summary["windows"]) == (sum(matches), total), "Detector recall mismatch.")
    require(Path(report["weights"]).is_file(), f"Missing detector checkpoint: {report['weights']}")
    return len(rows)


def check_reader_report(path, expected):
    report = load_json(path)
    rows = report["predictions"]
    require(len({row["source_key"] for row in rows}) == len(rows), f"Duplicate keys in {path.name}.")
    require(score_predictions(rows) == report["metrics"] == expected, f"OCR metrics disagree in {path.name}.")
    for row in rows:
        if row["image"] is None:
            require(row["prediction"] is None, "A missing crop has a prediction.")
        else:
            require(Path(row["image"]).is_file(), f"Missing image: {row['image']}")
    return [(row["source_key"], row["expected"]) for row in rows]


def check(output, include_test=False):
    detector = load_json(output / "selection.json")
    reader = load_json(output / "reader-selection.json")
    require(detector["selected"] in DETECTORS, "Unknown detector selection.")
    require((Path(reader["selected"]) / "inference.pdiparams").is_file(), "Missing selected OCR checkpoint.")
    valid_counts = [check_detector(output, name, "valid", detector["validation"][name]) for name in DETECTORS]
    require(valid_counts[0] == valid_counts[1], "Detector variants use different validation sizes.")
    stock = check_reader_report(output / "reader-stock-valid.json", reader["stock"])
    tuned = check_reader_report(output / "reader-tuned-valid.json", reader["tuned"])
    require(stock == tuned, "Stock and tuned OCR used different validation cases.")
    split_counts = {}
    for split in ("valid", "test") if include_test else ("valid",):
        combined = load_json(output / f"end-to-end-{split}.json")
        pairs = [check_reader_report(output / f"ocr-{split}-{mode}.json", combined[mode]) for mode in MODES]
        require(pairs[0] == pairs[1] == pairs[2], f"The paired OCR inputs differ for {split}.")
        if split == "valid":
            require(pairs[0] == stock, "Model selection and paired validation have different cases.")
        else:
            require(not {key for key, _ in pairs[0]} & {key for key, _ in stock}, "Validation leakage into test.")
            name = detector["selected"]
            check_detector(output, name, split, load_json(output / f"{name}-{split}-metrics.json"))
        split_counts[split] = len(pairs[0])
    print(f"Verified detector selection, OCR metrics, and paired examples: {split_counts}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    check(args.output.resolve(), args.include_test)
