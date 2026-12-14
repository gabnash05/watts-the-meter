"""Run one timed YOLO11n or PARSeq-Tiny recipe or emit its 40-recipe catalog."""
import argparse
from collections import defaultdict
import json
from math import ceil
import os
from pathlib import Path
import random
from statistics import median
import sys
import time
from tempfile import TemporaryDirectory

from recipe_data import (INVENTORY, LOCAL, ROOT, SEED, TRIALS, V3, WORK,
                         detector_files, detector_samples, reader_samples)

sys.path.insert(0, str(ROOT / "src/v3"))
STOCK_YOLO = LOCAL / "training/assets/yolo11n.pt"
MIXED_YOLO = LOCAL / "training/runs/detector-localization-dryad/weights/best.pt"
WATER_YOLO = LOCAL / "dryad-v2/runs/detector/weights/best.pt"
TUNED_READER = V3 / "reader-short/best.pt"
BATCH = 4
TRAIN_ITEMS = 30
TRAIN_STEPS = ceil(TRAIN_ITEMS / BATCH)
BUDGET = 60
DETECTOR_RATES = (1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3)
READER_RATES = (1.25e-5, 2.5e-5, 5e-5, 1e-4, 2e-4)


def recipes():
    detector_families = ((512, 10), (384, 10), (640, 10), (512, 0))
    reader_families = ((False, False, False), (True, False, False),
                       (True, True, False), (True, False, True))
    rows = []
    for family, (size, freeze) in enumerate(detector_families):
        for index, rate in enumerate(DETECTOR_RATES):
            rows.append(dict(id=f"D{family * 5 + index + 1:02d}", model="detector", lr=rate,
                             imgsz=size, freeze=freeze))
    for family, (wide, freeze, exposure) in enumerate(reader_families):
        for index, rate in enumerate(READER_RATES):
            rows.append(dict(id=f"R{family * 5 + index + 1:02d}", model="reader", lr=rate,
                             wide=wide, freeze_encoder=freeze, exposure=exposure))
    return rows


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class TrainTimer:
    def __init__(self, torch, created):
        self.torch = torch
        self.start = None
        self.seconds = None
        self.batches = 0
        self.setup_seconds = None
        self.validation_seconds = 0.0
        self.validation_started = None
        self.created = created

    def begin(self):
        if self.start is None:
            self.torch.cuda.synchronize()
            self.start = time.perf_counter()
            self.setup_seconds = self.start - self.created
            print("@TRAIN_BEGIN", flush=True)

    def batch_end(self):
        self.batches += 1
        if self.batches == TRAIN_STEPS:
            self.torch.cuda.synchronize()
            self.seconds = time.perf_counter() - self.start
            print("@TRAIN_END", flush=True)
            if self.seconds > BUDGET:
                raise TimeoutError("Recipe exceeded the training budget.")


    def validation_begin(self):
        self.torch.cuda.synchronize()
        self.validation_started = time.perf_counter()
        if self.setup_seconds is None:
            self.setup_seconds = self.validation_started - self.created

    def validation_end(self):
        self.torch.cuda.synchronize()
        self.validation_seconds += time.perf_counter() - self.validation_started

    def validate(self, evaluate, *args):
        self.validation_begin()
        result = evaluate(*args)
        self.validation_end()
        return result


def mean(values):
    return sum(values) / len(values)


def overlap(box, ref):
    l, t, r, b = box
    x, y, a, c = ref
    intersection = max(0, min(r, a) - max(l, x)) * max(0, min(b, c) - max(t, y))
    area = (a - x) * (c - y)
    union = area + (r - l) * (b - t) - intersection
    return intersection / union, intersection / area


def detector_metrics(models, rows, folder):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        model, resolution = models[row["utility"]]
        image = folder / "images/valid" / f"{i:03d}.png"
        result = model.predict(str(image), imgsz=resolution, conf=0.25, max_det=1,
                               device=0, verbose=False)[0]
        if len(result.boxes):
            box = result.boxes.xyxy[0].cpu().tolist()
            ref = max(row["boxes"], key=lambda rectangle: overlap(box, rectangle)[0])
            iou, coverage = overlap(box, ref)
            width_ratio = (box[2] - box[0]) / (ref[2] - ref[0])
        else:
            iou, coverage, width_ratio = 0.0, 0.0, None
        groups[row["source"]].append((iou, coverage, width_ratio))
    by_source = {}
    for source, matches in groups.items():
        widths = [ratio for iou, _, ratio in matches if iou >= .50 and ratio is not None]
        by_source[source] = dict(
            n=len(matches), crop_success=sum(iou >= .50 and coverage >= .95 for iou, coverage, _ in matches),
            mean_iou=mean([iou for iou, _, _ in matches]),
            median_width_ratio_at_iou_50=median(widths) if widths else None,
            above_125_percent_width_at_iou_50=sum(ratio > 1.25 for ratio in widths),
        )
    for utility, sources in (("electricity", ["yuva-eb", "sipl", "emr"]), ("water", ["dryad", "russian"])):
        by_source[utility] = dict(n=sum(by_source[s]["n"] for s in sources),
                                  crop_success=sum(by_source[s]["crop_success"] for s in sources))
    score = mean([by_source[u]["crop_success"] / by_source[u]["n"] for u in ("electricity", "water")])
    tie = mean([mean([by_source[s]["mean_iou"] for s in src])
                for src in (["yuva-eb", "sipl", "emr"], ["dryad", "russian"])])
    return dict(score=score, secondary=tie, by_group=by_source)


def run_detector(recipe, seed, output, timer, baseline=False):
    from ultralytics import YOLO

    rows = detector_samples(seed)
    write(output / "sample.json", rows)
    fingerprint = digest(INVENTORY / "detector.jsonl")
    cache = TRIALS / "samples" / f"detector-{seed}-{len(rows['train'])}-{fingerprint[:16]}"
    data = cache / "data.yaml"
    if not data.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as temp:
            prepared = Path(temp) / "samples"
            detector_files(rows, prepared)
            try:
                prepared.rename(cache)
            except OSError:
                if not data.is_file():
                    raise
    if baseline:
        models = {"electricity": (YOLO(str(MIXED_YOLO)), 640), "water": (YOLO(str(WATER_YOLO)), 512)}
        return timer.validate(detector_metrics, models, rows["valid"], data.parent)
    model = YOLO(str(STOCK_YOLO))
    model.add_callback("on_train_batch_start", lambda _: timer.begin())
    model.add_callback("on_train_batch_end", lambda _: timer.batch_end())
    model.add_callback("on_val_start", lambda _: timer.validation_begin())
    model.add_callback("on_val_end", lambda _: timer.validation_end())
    model.train(data=str(data), epochs=1, batch=BATCH, nbs=BATCH, device=0, seed=seed,
                imgsz=recipe["imgsz"], freeze=recipe["freeze"], optimizer="AdamW", lr0=recipe["lr"],
                amp=False, workers=0, deterministic=True, warmup_epochs=0, lrf=1,
                mosaic=0, mixup=0, fliplr=0, flipud=0, degrees=0, translate=0, scale=0,
                hsv_h=0, hsv_s=0, hsv_v=0, val=False, plots=False,
                project=str(output), name="fit", exist_ok=False)
    models = dict.fromkeys(("electricity", "water"), (model, recipe["imgsz"]))
    return timer.validate(detector_metrics, models, rows["valid"], data.parent)


def edit_distance(left, right):
    costs = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        updated = [i]
        for j, other in enumerate(right, 1):
            updated.append(min(updated[-1] + 1, costs[j] + 1, costs[j - 1] + (char != other)))
        costs = updated
    return costs[-1]


def reader_metrics(reader, rows):
    from models import open_rgb

    stats = defaultdict(lambda: dict(n=0, exact=0, edits=0, characters=0))
    for view in ("tight", "wide"):
        selected = [row for row in rows if view in row]
        for offset in range(0, len(selected), BATCH):
            batch = selected[offset:offset + BATCH]
            readings = reader.read_many([open_rgb(LOCAL / row[view]) for row in batch])
            for row, prediction in zip(batch, readings, strict=True):
                label = row["digits"]
                groups = [f"{row['utility']}/{view}", f"{row['source']}/{len(label)}/{view}"]
                if "wide" in row:
                    groups.append(f"{row['utility']}/paired-{view}")
                for group in groups:
                    stat = stats[group]
                    stat["n"] += 1
                    stat["exact"] += prediction == label
                    stat["edits"] += edit_distance(prediction, label)
                    stat["characters"] += len(label)
    wide = [stats[f"{utility}/wide"] for utility in ("electricity", "water")]
    return dict(score=mean([g["exact"] / g["n"] for g in wide]),
                secondary=-mean([g["edits"] / g["characters"] for g in wide]), by_group=dict(stats))


def run_reader(recipe, seed, output, timer, baseline=False):
    from models import Reader, open_rgb, parseq_model, reader_transform

    torch = timer.torch
    rows = reader_samples(seed)
    write(output / "sample.json", rows)
    if baseline:
        return timer.validate(reader_metrics, Reader(TUNED_READER, "cuda"), rows["valid"])
    import pytorch_lightning as pl
    from PIL import ImageEnhance
    from torch.utils.data import DataLoader, Dataset

    pl.seed_everything(seed)
    # The pinned PARSeq optimizer multiplies configured LR by effective batch / 256.
    model = parseq_model(V3 / "parseq-main", batch_size=BATCH,
                         lr=recipe["lr"] * 256 / BATCH, warmup_pct=0.30)
    model.load_state_dict(torch.load(TUNED_READER, map_location="cpu", weights_only=True), strict=True)
    if recipe["freeze_encoder"]:
        model.model.encoder.requires_grad_(False)
    transform = reader_transform(model.hparams.img_size)
    rng = random.Random(seed)
    use_wide = set()
    for source in ("yuva-eb", "sipl", "dryad"):
        pairs = [row["id"] for row in rows["train"] if row["source"] == source and "wide" in row]
        use_wide.update(rng.sample(pairs, len(pairs) // 2))

    class Crops(Dataset):
        def __len__(self):
            return len(rows["train"])

        def __getitem__(self, index):
            row = rows["train"][index]
            view = "wide" if recipe["wide"] and row["id"] in use_wide else "tight"
            image = open_rgb(LOCAL / row[view])
            if recipe["exposure"]:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
            return transform(image), row["digits"]

    class Timing(pl.Callback):
        def on_train_epoch_start(self, trainer, module):
            if recipe["freeze_encoder"]:
                module.model.encoder.eval()

        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            timer.begin()

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            timer.batch_end()

    trainer = pl.Trainer(accelerator="gpu", devices=1, precision="16-mixed", max_epochs=1,
                         max_steps=TRAIN_STEPS, logger=False, enable_checkpointing=False,
                         enable_model_summary=False, enable_progress_bar=False, num_sanity_val_steps=0,
                         gradient_clip_val=20, callbacks=[Timing()])
    loader = DataLoader(Crops(), batch_size=BATCH, num_workers=0)
    trainer.fit(model, train_dataloaders=loader)
    checkpoint = output / "reader.pt"
    torch.save(model.state_dict(), checkpoint)
    del trainer, model
    torch.cuda.empty_cache()
    return timer.validate(reader_metrics, Reader(checkpoint, "cuda"), rows["valid"])


def prepare_runtime():
    # Import the training runtime's vision stack before attaching the local PARSeq overlay.
    import torch
    import torchvision
    if not torch.cuda.is_available():
        raise RuntimeError("Use the project's CUDA detector environment and free the laptop GPU.")
    sys.path.insert(0, str(V3 / "vendor"))
    torch.set_num_threads(2)
    return torch


def run(selected, seed, output):
    import_started = time.perf_counter()
    torch = prepare_runtime()
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True, exist_ok=False)
    baseline = selected in {"baseline-detector", "baseline-reader"}
    recipe = dict(id=selected, model=selected.removeprefix("baseline-")) if baseline else next(
        row for row in recipes() if row["id"] == selected)
    timer = TrainTimer(torch, import_started)
    detector = recipe["model"] == "detector"
    weights = [MIXED_YOLO, WATER_YOLO] if detector and baseline else [STOCK_YOLO if detector else TUNED_READER]
    provenance = {"manifest_sha256": digest(INVENTORY / (recipe["model"] + ".jsonl")),
                  "weights_sha256": {p.name if len(weights) == 1 else p.parent.parent.name: digest(p) for p in weights}}
    # Worker exit is managed by the notebook watchdog.
    metrics = (run_detector if detector else run_reader)(recipe, seed, output, timer, baseline)
    total = time.perf_counter() - import_started
    if not baseline and (timer.batches != TRAIN_STEPS or timer.seconds is None):
        raise RuntimeError(f"Expected {TRAIN_STEPS} batches, got {timer.batches}.")
    write(output / "result.json", dict(recipe=recipe, seed=seed, status="complete", batches=timer.batches,
                                      training_items=0 if baseline else TRAIN_ITEMS,
                                      train_seconds=timer.seconds,
                                      setup_seconds=timer.setup_seconds, validation_seconds=timer.validation_seconds,
                                      other_seconds=max(0, total - (timer.seconds or 0) - timer.setup_seconds
                                                        - timer.validation_seconds),
                                      total_worker_seconds=total,
                                      peak_cuda_mib=torch.cuda.max_memory_reserved() / 2**20,
                                      device=torch.cuda.get_device_name(0), torch=torch.__version__,
                                      provenance=provenance, metrics=metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=["list", "check-data", "baseline-detector", "baseline-reader"]
                        + [row["id"] for row in recipes()])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.recipe == "list":
        print(json.dumps(recipes()))
    elif args.recipe == "check-data":
        for fn in (detector_samples, reader_samples):
            samples = fn(args.seed)
            assert len(samples["train"]) == TRAIN_ITEMS
            assert not {r["id"] for r in samples["train"]} & {r["id"] for r in samples["valid"]}
            print(fn.__name__, {split: len(rows) for split, rows in samples.items()})
    else:
        if args.output is None:
            parser.error("--output is required for a run.")
        run(args.recipe, args.seed, args.output)


if __name__ == "__main__":
    # The notebook kernel may export an inline backend unavailable in this worker.
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))
    main()
