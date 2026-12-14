"""Run one stage in its own GPU Python environment."""

import argparse
import json
import sys
from pathlib import Path


def detect(weights, image, threshold):
    from train_detector import YOLO

    results = YOLO(str(weights)).predict(str(image), device=0, imgsz=640, conf=threshold,
                                        max_det=1, verbose=False)
    boxes = results[0].boxes
    if not len(boxes):
        return None
    return {"box": boxes.xyxy[0].cpu().tolist(), "score": float(boxes.conf[0].item())}


def read_digits(inference, image):
    from train_reader import get_reader

    [(raw, score)] = get_reader(inference)([image])
    return {"text": raw, "score": float(score)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["detector", "reader"])
    parser.add_argument("model", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("threshold", type=float, nargs="?")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3-training"))
    result = (detect(args.model, args.image, args.threshold) if args.stage == "detector"
              else read_digits(args.model, args.image))
    args.output.write_text(json.dumps(result), encoding="utf-8")
