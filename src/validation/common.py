"""Shared catalog and artifact helpers for the model comparison."""
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / ".local-data"
DESTINATION = LOCAL / "validation/model-comparison"
V4 = "v4/full-training/"
V3 = LOCAL / "v3"


@dataclass(frozen=True)
class Model:
    id: str
    label: str
    engine: str
    weights: str
    metadata: str
    size: int = 0


DETECTORS = (
    Model("electric-yolo", "YOLO11n electricity", "yolo", "training/runs/detector-localization/weights/best.pt",
          "training/runs/detector-localization/args.yaml", 640),
    Model("mixed-yolo", "YOLO11n mixed", "yolo", "training/runs/detector-localization-dryad/weights/best.pt",
          "training/runs/detector-localization-dryad/args.yaml", 640),
    Model("dryad-yolo", "YOLO11n Dryad", "yolo", "dryad-v2/runs/detector/weights/best.pt",
          "dryad-v2/runs/detector/args.yaml", 512),
    Model("rf-detr", "RF-DETR Nano", "rf", "v3/detector-short/checkpoint_best_total.pth",
          "v3/detector-short/v3-run.json", 384),
    Model("v4-yolo", "YOLO11n v4 shared", "yolo", V4 + "detector/weights/best.pt", V4 + "detector-inputs.json", 512),
)
READERS = (
    Model("v1-paddle", "PaddleOCR v1", "paddle", "training/runs/reader-trained/inference/inference.pdiparams",
          "training/runs/reader-trained/config.yml"),
    Model("v2-paddle", "PaddleOCR v2 Dryad", "paddle", "dryad-v2/runs/tuned/inference/inference.pdiparams",
          "dryad-v2/runs/tuned/config.yml"),
    Model("v3-parseq", "PARSeq-Tiny v3", "parseq", "v3/reader-short/best.pt", "v3/train_v3.py"),
    Model("v4-overall", "PARSeq-Tiny v4 overall", "parseq", V4 + "reader-20epoch/best-overall.pt",
          V4 + "reader-20epoch/inputs.json"),
    Model("v4-wide", "PARSeq-Tiny v4 wide", "parseq", V4 + "reader-20epoch/best-wide.pt",
          V4 + "reader-20epoch/inputs.json"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def emit(**fields):
    for name, value in fields.items():
        print(f"{name}: {json.dumps(value, ensure_ascii=True)}", flush=True)


def verify_fingerprints(fingerprints):
    for path, recorded in fingerprints.items():
        # Saved audits identify the original v1 review inputs by repository path.
        legacy = "src-v1/2-data-cleaning/.local-data/"
        if path.startswith(legacy):
            path = "src/v1/2-data-cleaning/.local-data/" + path[len(legacy):]
        require(sha(ROOT / path) == recorded, f"Changed comparison input: {path}. Build a new audit.")
