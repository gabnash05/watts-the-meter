"""Run register detection in the detector GPU environment."""
import sys
from pathlib import Path

source = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(source), str(source / "3-training")]
from dryad import read_json, write_json
from train_detector import load_yolo


def detect_many(images, report):
    config = read_json(report)
    detector = load_yolo(Path(config["checkpoint"]))
    results = detector.predict([str(image) for image in images], imgsz=config["imgsz"],
                               conf=config["example_confidence"], max_det=1, device=0, verbose=False)
    return [
        {"box": result.boxes.xyxy[0].cpu().tolist(), "score": float(result.boxes.conf[0].item())}
        if len(result.boxes) else None
        for result in results
    ]


def detect(image, report):
    [prediction] = detect_many([image], report)
    return prediction


if __name__ == "__main__":
    photo, report, output = map(Path, sys.argv[1:4])
    if sys.argv[4:] == ["--batch"]:
        write_json(output, detect_many(read_json(photo), report))
    elif len(sys.argv) == 4:
        write_json(output, detect(photo, report))
    else:
        raise SystemExit("Usage: detect_register.py PHOTO_OR_PATH_LIST REPORT OUTPUT [--batch]")
