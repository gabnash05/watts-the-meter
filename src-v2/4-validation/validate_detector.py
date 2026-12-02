"""Evaluate Dryad register localization against boxes derived from publisher masks."""
import argparse
import random
import sys
from pathlib import Path

source = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(source), str(source / "3-training")]
from dryad import DETECTION_CLEAN, REPORTS, RUNS, SEED, read_json, write_json
from train_detector import CONFIDENCE, load_yolo
from validate_reader import digest


def evaluate(split, data, runs, reports):
    output = reports / f"detector-{split}.json"
    if output.exists():
        raise FileExistsError(f"Detector report already exists: {output}")
    checkpoint = runs / "detector/weights/best.pt"
    manifest = data / "manifest.json"
    signature = {"manifest": digest(manifest), "checkpoint": digest(checkpoint)}
    if split == "test":
        valid = reports / "detector-valid.json"
        if not valid.is_file() or read_json(valid)["signature"] != signature:
            raise ValueError("Validate the same detector checkpoint and dataset before testing.")
    key = "val" if split == "valid" else "test"
    rows = read_json(manifest)[key]
    detector = load_yolo(checkpoint)
    summary_path = checkpoint.parent.parent / "run-summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    settings = summary.get("settings", {})
    imgsz = settings.get("imgsz") or summary.get("imgsz") or detector.overrides["imgsz"]
    batch = settings.get("batch", 1)
    workers = settings.get("workers", 0)
    metrics = detector.val(data=str(data / "data.yaml"), split=key, imgsz=imgsz,
                           batch=batch, device=0, workers=workers, plots=False, verbose=False,
                           project=str(reports), name=f"detector-{split}-metrics", exist_ok=False)
    sample = random.Random(SEED).sample(rows, min(len(rows), 9))
    predictions = detector.predict([str(data / row["image"]) for row in sample],
                                   imgsz=imgsz, conf=CONFIDENCE, max_det=1, device=0, verbose=False)
    examples = [{**row, "prediction": result.boxes.xyxy[0].cpu().tolist() if len(result.boxes) else None}
                for row, result in zip(sample, predictions, strict=True)]
    values = {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
              "precision": float(metrics.box.mp), "recall": float(metrics.box.mr), "total": len(rows)}
    reports.mkdir(parents=True, exist_ok=True)
    write_json(output, {
        "split": split, "signature": signature, "checkpoint": str(checkpoint), "data": str(data),
        "imgsz": imgsz, "example_confidence": CONFIDENCE, "metrics": values, "examples": examples,
    })
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("valid", "test"))
    parser.add_argument("--data", type=Path, default=DETECTION_CLEAN)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, default=REPORTS)
    args = parser.parse_args()
    print(evaluate(args.split, args.data.resolve(), args.runs.resolve(), args.output.resolve()))
