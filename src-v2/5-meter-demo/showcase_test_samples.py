r"""Show the existing Dryad detector and reader on full photos from the official test split.

Run from the repo root with:
    .\.local-data\training\reader-env\Scripts\python.exe src-v2/5-meter-demo/showcase_test_samples.py
"""
import argparse
import base64
import os
import random
import re
import subprocess
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from predict_meter import (
    DETECTOR_TIMEOUT_SECONDS, LOCAL, REPORTS, WORK, detected_bounds, get_reader, open_crop, read_json,
)
from dryad import SEED, write_json


def localize(photos, directory, report):
    paths_file = directory / "photos.json"
    results_file = directory / "boxes.json"
    write_json(paths_file, [str(path) for path in photos])
    detector_python = LOCAL / "training/detector-env/Scripts/python.exe"
    command = [str(detector_python), str(Path(__file__).with_name("detect_register.py")),
               str(paths_file), str(report), str(results_file), "--batch"]
    subprocess.run(command, check=True, timeout=DETECTOR_TIMEOUT_SECONDS,
                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return read_json(results_file)


def jpeg_source(image, size):
    preview = image.copy()
    preview.thumbnail(size, Image.Resampling.LANCZOS)
    output = BytesIO()
    preview.save(output, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def render_example(row, photo, crop):
    overlay = photo.copy()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(row["crop_bounds"], outline="#111111", width=7)
    draw.rectangle(row["crop_bounds"], outline="#54f0c8", width=4)
    name = escape(Path(row["id"]).name)
    return f"""
<article>
  <header><h3>{name}</h3><strong class="tabular-nums">{row["prediction"]}</strong></header>
  <img src="{jpeg_source(overlay, (360, 360))}" alt="Full test photo with the predicted register outlined">
  <figure><img src="{jpeg_source(crop, (360, 144))}" alt="Register pixels fed to the reader"></figure>
  <p class="text-small">Box score {row["detector_score"]:.3f} · OCR score {row["reader_score"]:.3f}</p>
</article>"""


def showcase(output, count, seed):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    detector_report_path = REPORTS / "detector-test.json"
    detector_report = read_json(detector_report_path)
    data = Path(detector_report["data"])
    rows = read_json(data / "manifest.json")["test"]
    random.Random(seed).shuffle(rows)
    reader_report = read_json(REPORTS / "valid.json")
    reader_name = reader_report["selected"]
    reader_path = Path(reader_report["runs"]) / reader_name / "inference"
    reader = None
    examples, panels = [], []
    inspected = 0

    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        with TemporaryDirectory(dir=WORK) as temporary:
            directory = Path(temporary)
            photo_paths = []
            for index, row in enumerate(batch):
                path = directory / f"photo-{index}.png"
                open_crop(data / row["image"]).save(path, compress_level=1)
                photo_paths.append(path)
            detections = localize(photo_paths, directory, detector_report_path)
            inspected += len(batch)
            crops = []
            for row, path, detection in zip(batch, photo_paths, detections, strict=True):
                if detection is None:
                    continue
                photo = open_crop(path)
                bounds = detected_bounds(detection["box"], photo.size)
                if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                    continue
                crop_path = directory / f"crop-{len(crops)}.png"
                photo.crop(bounds).save(crop_path)
                crops.append((row, path, detection, bounds, crop_path))
            if not crops:
                continue
            if reader is None:
                reader = get_reader(reader_path, batch=4)
            predictions = reader([item[-1] for item in crops])
            for (row, path, detection, bounds, crop_path), (raw, score) in zip(crops, predictions, strict=True):
                if not re.fullmatch(r"[0-9]{5,6}", raw):
                    continue
                record = {
                    "id": row["id"], "image": row["image"], "flags": row["flags"],
                    "predicted_box": detection["box"], "crop_bounds": bounds,
                    "reference_box": row["box"], "detector_score": detection["score"],
                    "prediction": raw, "reader_score": float(score),
                }
                examples.append(record)
                panels.append(render_example(record, open_crop(path), open_crop(crop_path)))
                if len(examples) == count:
                    break
        if len(examples) == count:
            break

    if len(examples) < count:
        raise ValueError(f"Only {len(examples)} test photos met the showcase criteria.")
    output.mkdir(parents=True)
    write_json(output / "predictions.json", {
        "split": "Dryad official detection test", "seed": seed, "photos_processed": inspected,
        "selection": "First photos with an automatic box and a five- or six-digit OCR prediction.",
        "detector_checkpoint": detector_report["checkpoint"], "reader": str(reader_path),
        "examples": examples,
    })
    gallery = """
<style>
  #dryad-test-gallery { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%, 220px),1fr)); gap:calc(var(--font-size-base, 14px) * 1.25); }
  #dryad-test-gallery article { display:grid; align-content:start; gap:calc(var(--font-size-base, 14px) * .4); }
  #dryad-test-gallery header { display:flex; justify-content:space-between; flex-wrap:wrap; gap:.35em; }
  #dryad-test-gallery img { display:block; width:100%; height:auto; }
  #dryad-test-gallery figure { margin:0; display:grid; place-items:center; height:90px; background:var(--muted, Canvas); }
  #dryad-test-gallery figure img { max-height:90px; object-fit:contain; }
</style>
<section id="dryad-test-gallery" aria-label="Dryad test photos and automatic readings">
""" + "\n".join(panels) + "\n</section>\n"
    (output / "dryad-test-showcase.html").write_text(gallery, encoding="utf-8")
    print(f"Wrote {len(examples)} examples from {inspected} processed test photos to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=WORK / f"test-showcase-{datetime.now():%Y%m%d-%H%M%S}")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    showcase(args.output.resolve(), args.count, args.seed)
