"""Resident inference process running in a stage-specific Python environment."""
import json
import os
import sys
import tempfile
from pathlib import Path

from library import ROOT, V2, report


def load(stage, model, key):
    if key == "v3/parseq-tiny":
        # Initialize the base vision stack before exposing vendor packages.
        # Otherwise torchvision imports the vendored video codecs for a still-photo reader.
        vendor = str(ROOT / ".local-data/v3/vendor")
        if vendor in sys.path:
            sys.path.remove(vendor)
        try:
            import torch
            import torchvision
        finally:
            sys.path.insert(0, vendor)

        sys.path.insert(0, str(ROOT / "src-v3"))
        from models import Reader, open_rgb

        torch.set_num_threads(2)
        # PARSeq-Tiny runs cheaply on CPU and leaves CUDA resources to the detectors.
        device = os.environ.get("METER_PARSEQ_DEVICE", "cpu")
        print(f"Loading PARSeq-Tiny on {device}", file=sys.stderr, flush=True)
        reader = Reader(model, device)

        def recognize(image):
            return {"raw": reader.read(open_rgb(image))}

        return recognize

    sys.path.insert(0, str(ROOT / "src-v2/3-training"))
    if stage == "reader":
        from train_reader import get_reader
        reader = get_reader(model, batch=1)

        def recognize(image):
            [(raw, score)] = reader([image])
            return {"raw": raw, "score": float(score)}
        return recognize

    from train_detector import load_yolo
    from yaml import safe_load
    detector = load_yolo(model)
    args = model.parent.parent / "args.yaml"
    size = safe_load(args.read_text())["imgsz"] if args.exists() else 640
    threshold = 0.25
    dryad = report(V2 / "validation/detector-valid.json")
    if str(model) == dryad.get("checkpoint"):
        size, threshold = dryad["imgsz"], dryad["example_confidence"]
    else:
        review = report(ROOT / ".local-data/validation/reference/selection.json")
        for entry in review.get("validation", {}).values():
            if str(model) == entry["weights"]:
                threshold = entry["confidence_for_recall"]

    def detect(image):
        [result] = detector.predict(str(image), imgsz=size, conf=threshold,
                                    max_det=1, device=0, verbose=False)
        if len(result.boxes):
            return result.boxes.xyxy[0].cpu().tolist()
        return None
    return detect


def reply(value):
    print("@showcase " + json.dumps(value), flush=True)


if __name__ == "__main__":
    from PIL import Image
    infer = load(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
    with tempfile.TemporaryDirectory() as tmp:
        warm = Path(tmp) / "warm.png"
        Image.new("RGB", (320, 48)).save(warm)
        infer(warm)
    reply({"ready": True})
    for line in sys.stdin:
        reply(infer(Path(json.loads(line))))
