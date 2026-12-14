"""Smoke-test and fine-tune YOLO11n on the paired electricity detector datasets."""

import argparse
import csv
import math
import os
from pathlib import Path

from PIL import Image
from prepare_inputs import DETECTORS, RUNS, SEED, TRAINING, dump, load_json

WEIGHTS = TRAINING / "assets" / "yolo11n.pt"
INPUTS = TRAINING / "inputs"
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
os.environ.setdefault("TORCH_HOME", str(TRAINING / "torch-cache"))
config_root = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAINING / "ultralytics")))
(config_root / "Ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(TRAINING / "matplotlib"))
os.environ.setdefault("WANDB_MODE", "disabled")

import torch
from ultralytics import YOLO, __version__ as ultralytics_version


def gpu_probe():
    if not torch.cuda.is_available():
        raise RuntimeError("The detector requires a working PyTorch CUDA installation.")
    probe = (torch.arange(8, device="cuda") ** 2).sum().item()
    assert probe == 140
    return {"torch": torch.__version__, "ultralytics": ultralytics_version, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0), "total_mib": torch.cuda.get_device_properties(0).total_memory // 2**20,
            "probe": probe}


def train(name, data, epochs, batch, patience):
    if (RUNS / name).exists():
        raise FileExistsError(f"Run already exists: {RUNS / name}")
    model = YOLO(str(WEIGHTS))
    torch.cuda.reset_peak_memory_stats()
    model.train(data=str(data), epochs=epochs, patience=patience, imgsz=640, batch=batch,
                device=0, workers=0, seed=SEED, deterministic=True, amp=False, optimizer="AdamW",
                lr0=.001, plots=False, project=str(RUNS), name=name, cache=False, exist_ok=False)
    run = Path(model.trainer.save_dir)
    with (run / "results.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not math.isfinite(float(value)) for row in rows for key, value in row.items()
                       if "loss" in key):
        raise RuntimeError(f"Non-finite or missing detector loss in {run}.")
    checkpoint = run / "weights" / "best.pt"
    reload = YOLO(str(checkpoint))
    sample = next((data.parent / "images" / "valid").iterdir())
    predictions = reload.predict(str(sample), imgsz=640, device=0, verbose=False)
    if len(predictions) != 1:
        raise RuntimeError("Checkpoint reload did not return one image result.")
    stats = {
        **gpu_probe(), "checkpoint": str(checkpoint), "data": str(data), "epochs": len(rows),
        "requested_batch": batch, "batch": int(model.trainer.batch_size), "imgsz": 640, "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20), "final_metrics": rows[-1],
    }
    dump(run / "run-summary.json", stats)
    return stats


def smoke():
    data = INPUTS / "localization-smoke" / "data.yaml"
    batches = {}
    usable_batch = 2
    for batch in (2, 1):
        try:
            batches[str(batch)] = train(f"detector-smoke-b{batch}", data, 1, batch, 0)
            usable_batch = batches[str(batch)]["batch"]
            break
        except torch.cuda.OutOfMemoryError as exc:
            batches[str(batch)] = {"error": str(exc)}
            torch.cuda.empty_cache()
    if not any("checkpoint" in outcome for outcome in batches.values()):
        raise RuntimeError(f"Detector smoke failed: {batches}")

    if usable_batch == 2:
        try:
            batches["4"] = train("detector-memory-b4", data, 1, 4, 0)
            stats = batches["4"]
            if stats["batch"] == 4 and stats["peak_reserved_mib"] <= .9 * stats["total_mib"]:
                usable_batch = 4
        except torch.cuda.OutOfMemoryError as exc:
            batches["4"] = {"error": str(exc)}
            torch.cuda.empty_cache()
    dump(RUNS / "detector-smoke.json", {"passed": True, "selected_batch": usable_batch, "runs": batches})
    print(f"Detector smoke passed. Selected batch size: {usable_batch}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "smoke", "train"))
    args = parser.parse_args()
    if args.phase == "probe":
        print(gpu_probe())
    elif args.phase == "smoke":
        RUNS.mkdir(parents=True, exist_ok=True)
        smoke()
    elif args.phase == "train":
        smoke_report = load_json(RUNS / "detector-smoke.json")
        if not smoke_report["passed"]:
            raise RuntimeError("Detector smoke gate has not passed.")
        for variant in DETECTORS:
            name = f"detector-{variant}"
            if (RUNS / name / "run-summary.json").is_file():
                continue
            train(name, INPUTS / variant / "data.yaml", 50, smoke_report["selected_batch"], 10)
