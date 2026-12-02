"""Fine-tune one YOLO11n detector using only Dryad register boxes."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dryad import DETECTION_CLEAN, LOCAL, RUNS, SEED, WORK, read_json, write_json


WEIGHTS = LOCAL / "training/assets/yolo11n.pt"
IMAGE_SIZE = 512
BATCH_SIZE = 4
WORKERS = 1
CONFIDENCE = 0.25


def load_yolo(weights):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    (Path(os.environ["YOLO_CONFIG_DIR"]) / "Ultralytics").mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(weights)
    return YOLO(str(weights))


def probe():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The detector needs a working PyTorch CUDA installation.")
    result = (torch.arange(8, device="cuda") ** 2).sum().item()
    if result != 140:
        raise RuntimeError("CUDA probe returned an unexpected result.")
    return {"device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "vram_mib": torch.cuda.get_device_properties(0).total_memory // 2**20}


def train(data, run, epochs, settings, *, smoke=False):
    if run.exists():
        raise FileExistsError(f"Detector run already exists: {run}")
    if not data.is_file():
        raise FileNotFoundError(f"Prepare and clean Dryad localization first: {data}")
    import torch

    gpu = probe()
    torch.cuda.reset_peak_memory_stats()
    model = load_yolo(WEIGHTS)
    model.train(data=str(data), epochs=epochs, **settings,
                patience=0 if smoke else 10, device=0, seed=SEED, amp=False,
                optimizer="AdamW", lr0=0.001, mosaic=0, fliplr=0, plots=False,
                project=str(run.parent), name=run.name, exist_ok=False)
    checkpoint = run / "weights/best.pt"
    peak = round(torch.cuda.max_memory_reserved() / 2**20)
    if smoke:
        del model
        torch.cuda.empty_cache()
        image = next((data.parent / "images/val").glob("*.png"))
        if len(load_yolo(checkpoint).predict(str(image), imgsz=settings["imgsz"], device=0, verbose=False)) != 1:
            raise RuntimeError("Failed to predict with reloaded detector weights.")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    summary = {**gpu, "checkpoint": str(checkpoint), "epochs_requested": epochs,
               "settings": settings, "peak_reserved_mib": peak}
    write_json(run / "run-summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("probe", "smoke", "train"))
    parser.add_argument("--data", type=Path, default=DETECTION_CLEAN)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1:
        parser.error("--batch and --epochs must be positive")
    if args.imgsz < 32 or args.imgsz % 32 or args.workers < 0:
        parser.error("--imgsz must be a positive multiple of 32 and --workers must be nonnegative")
    settings = {"batch": args.batch, "imgsz": args.imgsz, "workers": args.workers}
    data, runs = args.data.resolve(), args.runs.resolve()
    if args.phase == "probe":
        print(probe())
    elif args.phase == "smoke":
        print(train(data / "smoke/data.yaml", runs / "detector-smoke", 1, settings, smoke=True))
    else:
        gate = runs / "detector-smoke/run-summary.json"
        if not gate.is_file() or read_json(gate).get("settings") != settings:
            parser.error("Run detector smoke successfully with matching batch, image size, and workers first.")
        print(train(data / "data.yaml", runs / "detector", args.epochs, settings))
