"""Run register detection in the detector GPU environment."""
import sys
from pathlib import Path

source = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(source), str(source / "3-training")]
from dryad import read_json, write_json
from train_detector import load_yolo


def detect(image, report):
    config = read_json(report)
    detector = load_yolo(Path(config["checkpoint"]))
    [result] = detector.predict(str(image), imgsz=config["imgsz"], conf=config["example_confidence"],
                                max_det=1, device=0, verbose=False)
    if not len(result.boxes):
        return None
    return {"box": result.boxes.xyxy[0].cpu().tolist(), "score": float(result.boxes.conf[0].item())}


if __name__ == "__main__":
    photo, report, output = map(Path, sys.argv[1:])
    write_json(output, detect(photo, report))
