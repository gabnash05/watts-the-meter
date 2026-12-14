"""Train one YOLO11n register detector on the full audited v4 train split."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import os
import shutil
from tempfile import mkdtemp
from zipfile import ZipFile

from PIL import Image, ImageOps

from recipe_data import INVENTORY, LOCAL, SEED, WORK, inventory
from recipe_trials import STOCK_YOLO, digest, write


def prepare_yolo(splits, fingerprint):
    import yaml

    cache = WORK / "full-detector-data"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / fingerprint
    legacy_data = target / "data.yaml"
    if legacy_data.is_file():
        return legacy_data
    target.mkdir(exist_ok=True)
    for ready in sorted(target.glob("build-*/.ready")):
        data = ready.with_name("data.yaml")
        if data.is_file():
            return data

    # Use a distinct directory per attempt. Publish only after all files are closed.
    stage = Path(mkdtemp(prefix="build-", dir=target))
    with ExitStack() as stack:
        archives = {}
        for split, rows in splits.items():
            images = stage / "images" / split
            labels = stage / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for index, row in enumerate(rows):
                stem = f"{index:06d}"
                width, height = row["size"]
                if "archive" in row:
                    archive = LOCAL / row["archive"]
                    if archive not in archives:
                        archives[archive] = stack.enter_context(ZipFile(archive))
                    with archives[archive].open(row["member"]) as stream, Image.open(stream) as raw:
                        rgb = ImageOps.exif_transpose(raw).convert("RGB")
                        if rgb.size != (width, height):
                            raise ValueError(f"Unexpected image size for {row['id']}")
                        rgb.info.clear()
                        rgb.save(images / (stem + ".png"))
                else:
                    photo = LOCAL / row["image"]
                    with Image.open(photo) as raw:
                        if raw.size != (width, height):
                            raise ValueError(f"Unexpected image size for {row['id']}")
                        # The existing COCO boxes use stored pixels. Strip orientation when needed.
                        if raw.getexif().get(274, 1) != 1:
                            rgb = raw.convert("RGB")
                            rgb.info.clear()
                            rgb.save(images / (stem + ".png"))
                        else:
                            link = images / (stem + photo.suffix.lower())
                            try:
                                os.link(photo, link)
                            except OSError:
                                shutil.copyfile(photo, link)
                boxes = [((l + r) / (2 * width), (t + b) / (2 * height),
                          (r - l) / width, (b - t) / height) for l, t, r, b in row["boxes"]]
                label = "".join("0 " + " ".join(f"{x:.9f}" for x in box) + "\n" for box in boxes)
                (labels / (stem + ".txt")).write_text(label, encoding="utf-8")
    data = stage / "data.yaml"
    data.write_text(yaml.safe_dump({
        "train": "images/train", "val": "images/valid", "names": {0: "register"},
    }), encoding="utf-8")
    (stage / ".ready").touch()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORK / "full-training/detector")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--prepare-only", action="store_true", help="Materialize YOLO input files without fitting")
    parser.add_argument("--check-data", action="store_true", help="Print inventory sizes without writing data")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run using its last.pt")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or args.lr <= 0 or args.imgsz < 32 or args.imgsz % 32:
        parser.error("Use positive epochs, batch and LR, and an image size divisible by 32.")
    if args.prepare_only and args.resume:
        parser.error("--prepare-only and --resume are mutually exclusive.")
    splits = {split: inventory("detector", split) for split in ("train", "valid")}
    counts = {split: dict(Counter(row["source"] for row in rows)) for split, rows in splits.items()}
    print("Full detector data:", {split: len(rows) for split, rows in splits.items()}, counts, flush=True)
    if args.check_data:
        return
    output = args.output.resolve()
    if not args.prepare_only and output.exists() and not args.resume:
        parser.error(f"Output already exists: {output}. Use --resume or a new output directory.")
    manifest = digest(INVENTORY / "detector.jsonl")
    record = {"manifest_sha256": manifest, "weights_sha256": digest(STOCK_YOLO), "source_counts": counts,
              "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz, "lr": args.lr, "seed": SEED}
    run_record = output.with_name(output.name + "-inputs.json")
    if args.resume:
        import json
        if not run_record.is_file():
            parser.error(f"Run metadata missing: {run_record}")
        if json.loads(run_record.read_text(encoding="utf-8")) != record:
            parser.error("Resume requires identical input fingerprints and settings.")
        if not (output / "weights/last.pt").is_file():
            parser.error("No last.pt checkpoint to resume.")
    data = prepare_yolo(splits, manifest)
    print("YOLO data:", data, flush=True)
    if args.prepare_only:
        return

    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(WORK / "ultralytics"))
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("Run with the repository's CUDA detector environment.")
    if args.resume:
        YOLO(str(output / "weights/last.pt")).train(resume=True)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    write(run_record, record)
    YOLO(str(STOCK_YOLO)).train(
        data=str(data), project=str(output.parent), name=output.name, exist_ok=False,
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, nbs=16, device=0,
        optimizer="AdamW", lr0=args.lr, lrf=0.05, weight_decay=5e-4, cos_lr=True,
        warmup_epochs=1, warmup_bias_lr=0.0, patience=6, freeze=0, amp=False,
        seed=SEED, workers=0, deterministic=True, cache=False, plots=False,
        hsv_h=0.01, hsv_s=0.2, hsv_v=0.2, degrees=5, translate=0.05, scale=0.15,
        fliplr=0, flipud=0, mosaic=0, mixup=0,
    )


if __name__ == "__main__":
    main()
