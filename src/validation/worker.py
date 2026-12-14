"""Run one checkpoint per process to release its runtime and GPU memory."""
from contextlib import ExitStack
from itertools import batched
from math import isfinite
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from common import DETECTORS, LOCAL, READERS, ROOT, V3, emit, read_json, require, write_json


def torch_runtime(device="cuda"):
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch
    import torchvision  # Load the installed vision runtime before exposing the overlay.

    torch.set_num_threads(2)
    require(device == "cpu" or torch.cuda.is_available(), "CUDA unavailable for the model comparison")
    sys.path.insert(0, str(V3 / "vendor"))
    sys.path.insert(0, str(ROOT / "src/v3"))
    sys.path.insert(0, str(ROOT / "src/v4/3-training"))
    sys.path.insert(0, str(ROOT / "src/v4/4-validation"))
    return torch


class RFDetector:
    names = {0: "register"}

    def __init__(self, torch, path):
        from rfdetr import RFDETR

        self.torch = torch
        self.model = RFDETR.from_checkpoint(str(path), device="cpu")

    def predict(self, image, conf, max_det, **kwargs):
        detections = self.model.predict(image, threshold=conf)
        scores = self.torch.as_tensor(detections.confidence).float()
        order = scores.argsort(descending=True)[:max_det]
        boxes = self.torch.as_tensor(detections.xyxy).float().reshape(-1, 4)
        # This checkpoint predicts a single register class. Its toolkit class ID
        # can differ from Ultralytics; normalize it before common AP matching.
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=boxes[order], conf=scores[order],
                                                      cls=self.torch.zeros(len(order))))]


def detector_model(model, work):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(work / "ultralytics"))
    torch = torch_runtime("cpu" if model.engine == "rf" else "cuda")
    from ultralytics import YOLO

    return RFDetector(torch, LOCAL / model.weights) if model.engine == "rf" else YOLO(str(LOCAL / model.weights))


def publish_detector(model, photos, work, metrics, hits):
    from evaluate import confidence_gallery

    out = work / model.id
    gallery = []
    confidence_gallery(out, gallery, "detector", model.id, hits.values(),
                       {row["id"]: row for row in photos})
    for entry in gallery:
        (out / entry["image"]).replace(work.parent / f"{model.id}-{entry['image']}")
        entry["image"] = f"{model.id}-{entry['image']}"
    write_json(out / "summary.json", {"metrics": metrics, "hits": hits, "gallery": gallery})


def detector_worker(model, audit, work):
    detector = detector_model(model, work)
    from detector_metrics import score_detector

    out = work / model.id
    out.mkdir(exist_ok=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        metrics, hits = score_detector(detector, model.id, model.size, audit["photos"], 0, stream)
    publish_detector(model, audit["photos"], work, metrics, hits)


def detector_chunk(model, audit, folder):
    detector = detector_model(model, folder)
    from detector_metrics import save_candidates, scan_detector

    folder.mkdir(exist_ok=True)
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        stats, _ = scan_detector(detector, model.id, model.size, audit["photos"], 0, stream)
    save_candidates(folder / "candidates.npz", stats)
    write_json(folder / "complete.json", [row["id"] for row in audit["photos"]])


def merge_detector(model, audit, work):
    torch_runtime("cpu")
    from common import jsonl
    from detector_metrics import open_candidates, summarize_detector
    from shutil import copyfileobj

    out = work / model.id
    rows, stats = [], []
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for folder in sorted(path for path in out.glob("chunk-*") if path.is_dir()):
            path = folder / "predictions.jsonl"
            with path.open(encoding="utf-8") as source:
                copyfileobj(source, stream)
            rows.extend(jsonl(path))
            stats.extend(open_candidates(folder / "candidates.npz"))
    require([row["id"] for row in rows] == [row["id"] for row in audit["photos"]],
            "Detector chunks differ from the frozen cohort or order")
    metrics = summarize_detector(model.id, rows, stats)
    publish_detector(model, audit["photos"], work, metrics, {row["id"]: row for row in rows})


def reader_worker(model, work):
    cases = read_json(work / "reader-inputs.json")
    checkpoint = LOCAL / model.weights
    if model.engine == "paddle":
        sys.path.insert(0, str(ROOT / "src/v2/3-training"))
        from train_reader import get_reader

        predict = get_reader(checkpoint.parent, batch=4)
    else:
        torch_runtime()
        from models import Reader, open_rgb

        reader = Reader(checkpoint, "cuda:0")

        def predict(paths):
            return reader.read_many_with_confidence([open_rgb(path) for path in paths])

    results = {}
    for batch in batched(cases, 4):
        guesses = predict([Path(case["path"]) for case in batch])
        for case, (text, confidence) in zip(batch, guesses, strict=True):
            score = float(confidence) if confidence is not None else None
            require(isinstance(text, str) and (score is None or isfinite(score)), "Invalid reader output")
            results[case["key"]] = [text, score if text else None]
    write_json(work / f"{model.id}.json", results)


if __name__ == "__main__":
    stage, model_id, audit_path, work_path = sys.argv[1:]
    models = READERS if stage == "reader" else DETECTORS
    model = next(model for model in models if model.id == model_id)
    emit(stage=stage, model=model_id, status="started")
    work = Path(work_path)
    if stage == "detector-chunk":
        detector_chunk(model, read_json(Path(audit_path)), work)
    elif stage == "detector-merge":
        merge_detector(model, read_json(Path(audit_path)), work)
    else:
        reader_worker(model, work)