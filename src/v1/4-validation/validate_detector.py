"""Compare detector checkpoints on electricity validation and prepare paired inputs."""

import argparse
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image

from validation_paths import DEFAULT_OUTPUT, DETECTORS, INPUTS, RUNS, dump, load_json


def overlap(a, b):
    left, top, right, bottom = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return max(0, right - left) * max(0, bottom - top)


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def xyxy(box):
    x, y, w, h = box
    return x, y, x + w, y + h


def recall_matches(predictions, truths):
    unmatched = set(range(len(truths)))
    for prediction in predictions:
        overlaps = []
        for index in unmatched:
            truth = truths[index]
            shared = overlap(prediction, truth)
            iou = shared / max(area(prediction) + area(truth) - shared, 1e-12)
            overlaps.append((iou, index))
        if overlaps:
            score, index = max(overlaps)
            if score >= .5:
                unmatched.remove(index)
    return len(truths) - len(unmatched)


def split_metrics(model_name, split, evaluation, output):
    from train_detector import YOLO

    data = INPUTS / model_name / "data.yaml"
    checkpoint = RUNS / f"detector-{model_name}" / "weights" / "best.pt"
    model = YOLO(str(checkpoint))
    metrics = model.val(data=str(data), split="val" if split == "valid" else split, device=0,
                        imgsz=640, batch=2, workers=0, plots=False, project=str(output),
                        name=f"{model_name}-{split}")
    rows = [r for r in evaluation["detectors"][model_name].values() if r["split"] == split]
    readable = {r["source_key"]: r for r in evaluation["reader"] if r["split"] == split}
    totals = defaultdict(lambda: [0, 0])
    completeness = [0, 0]
    details = []
    predictions = model.predict([r["original"] for r in rows], stream=True, batch=2,
                                device=0, imgsz=640, conf=.25, verbose=False)
    for row, result in zip(rows, predictions, strict=True):
        boxes = result.boxes.xyxy.cpu().tolist()
        reference = list(map(xyxy, row["boxes"]))
        matched = recall_matches(boxes, reference)
        for group in ("all", f"source/{row['source']}", f"display/{row['display_type']}"):
            totals[group][0] += matched
            totals[group][1] += len(reference)
        reading = readable.get(row["source_key"])
        fraction = None
        if reading:
            target = xyxy(reading["crop_bbox_xywh"])
            fraction = overlap(boxes[0], target) / area(target) if boxes else 0.
            completeness[0] += fraction >= .95
            completeness[1] += 1
        details.append({"source_key": row["source_key"], "display_type": row["display_type"],
                        "reference_boxes": reference, "predicted_boxes": boxes,
                        "matched": matched, "reference_crop_coverage": fraction})
    name = f"{model_name}-{split}"
    dump(output / f"{name}-predictions.json", details)
    report = {
        "weights": str(checkpoint), "split": split, "iou_for_recall": .5, "confidence_for_recall": .25,
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "recall": {key: {"matched": value[0], "windows": value[1], "recall": value[0] / value[1]}
                   for key, value in sorted(totals.items())},
        "readable_crop_completeness": {"covered": completeness[0], "total": completeness[1],
                                      "minimum_reference_box_coverage": .95},
    }
    dump(output / f"{name}-metrics.json", report)
    return report


def compare(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "selection.json").exists():
        raise FileExistsError(f"Detector comparison already exists in {output}. Choose a fresh --output.")
    evaluation = load_json(INPUTS / "evaluation.json")
    scores = {name: split_metrics(name, "valid", evaluation, output) for name in DETECTORS}
    winner = max(DETECTORS, key=lambda name: (scores[name]["recall"]["all"]["recall"],
                 scores[name]["readable_crop_completeness"]["covered"]))
    dump(output / "selection.json", {"selected": winner, "validation": scores})
    print(f"Selected detector by electricity validation recall: {winner}")


def predict_reader_inputs(output, split):
    if (output / f"reader-{split}-inputs.json").exists():
        raise FileExistsError(f"Paired inputs already exist in {output}.")
    name = load_json(output / "selection.json")["selected"]
    if split == "test":
        if not (output / "end-to-end-valid.json").is_file():
            raise RuntimeError("Complete the paired electricity validation before using the test set.")
        split_metrics(name, "test", load_json(INPUTS / "evaluation.json"), output)
    rows = [row for row in load_json(INPUTS / "evaluation.json")["reader"] if row["split"] == split]
    details = {row["source_key"]: row for row in load_json(output / f"{name}-{split}-predictions.json")}
    directory = output / f"detector-crops-{split}"
    directory.mkdir(exist_ok=True)
    for row in rows:
        boxes = details[row["source_key"]]["predicted_boxes"]
        row["detector_crop"] = None
        if boxes:
            with Image.open(row["full_frame"]) as image:
                left, top, right, bottom = boxes[0]
                cropped = image.convert("RGB").crop((max(0, math.floor(left)), max(0, math.floor(top)),
                                                      min(image.width, math.ceil(right)),
                                                      min(image.height, math.ceil(bottom))))
                path = directory / f"{Path(row['image']).stem}.png"
                cropped.save(path)
            row["detector_crop"] = str(path)
    dump(output / f"reader-{split}-inputs.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("compare", "pair-valid", "pair-test"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "compare":
        compare(output)
    else:
        predict_reader_inputs(output, args.phase.removeprefix("pair-"))
