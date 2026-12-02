"""Run the validation-selected detector and digit reader on one meter photo."""

import argparse
import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / ".local-data/training"
TRAINING_CODE = ROOT / "src-v1/3-training"
REFERENCE = ROOT / ".local-data/validation/reference"
TEMP = ROOT / ".local-data/demo-tmp"
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 50_000_000
PHOTO_FORMATS = ("JPEG", "PNG", "WEBP")
DECIMAL_PLACES = range(4)


def format_reading(digits, places):
    if places is None or places == 0:
        return digits
    padded = digits.zfill(places + 1)
    return f"{padded[:-places]}.{padded[-places:]}"


def load_photo(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Choose a photo up to 20 MiB.")
    try:
        with Image.open(io.BytesIO(data), formats=PHOTO_FORMATS) as photo:
            if photo.width * photo.height > MAX_PIXELS:
                raise ValueError("Choose a photo up to 50 megapixels.")
            if getattr(photo, "n_frames", 1) != 1:
                raise ValueError("Choose a single still photo.")
            return ImageOps.exif_transpose(photo).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Choose a photo up to 50 megapixels.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("Upload a readable JPEG, PNG, or WebP photo.") from exc


def preview(image, box=None):
    display = image.copy()
    display.thumbnail((1280, 900), Image.Resampling.LANCZOS)
    if box is not None:
        x_scale = display.width / image.width
        y_scale = display.height / image.height
        left, top, right, bottom = box
        outline = (left * x_scale, top * y_scale, (right - 1) * x_scale, (bottom - 1) * y_scale)
        draw = ImageDraw.Draw(display)
        draw.rectangle(outline, outline="#271800", width=6)
        draw.rectangle(outline, outline="#ffb954", width=3)
    with io.BytesIO() as buffer:
        display.save(buffer, format="JPEG", quality=88)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def run_worker(stage, model, image, directory, *options):
    executable = TRAINING / f"{stage}-env/Scripts/python.exe"
    if not executable.is_file():
        raise RuntimeError(f"Missing {stage} environment. See the training setup instructions.")
    output = directory / f"{stage}.json"
    command = [str(executable), str(Path(__file__).with_name("model_worker.py")),
               stage, str(model), str(image), str(output), *map(str, options)]
    environment = dict(os.environ, TEMP=str(directory), TMP=str(directory), TMPDIR=str(directory),
                       PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    try:
        subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, check=True,
                       encoding="utf-8", errors="replace", timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"The {stage} timed out after 120 seconds.") from exc
    except subprocess.CalledProcessError as exc:
        logs = (exc.stderr or exc.stdout).strip()
        raise RuntimeError(f"The {stage} could not run.\n{logs[-2000:]}") from exc
    return json.loads(output.read_text(encoding="utf-8"))


def selected_models(review):
    selection = json.loads((review / "selection.json").read_text(encoding="utf-8"))
    detector = selection["validation"][selection["selected"]]
    weights = Path(detector["weights"])
    reader = Path(json.loads((review / "reader-selection.json").read_text(encoding="utf-8"))["selected"])
    if not weights.is_file() or not (reader / "inference.pdiparams").is_file():
        raise RuntimeError("Selected weights are missing. Check the two selection reports and training runs.")
    return weights, detector["confidence_for_recall"], reader


def predict_meter(data, *, places=None, review=REFERENCE, include_images=False, manual_crop=None):
    """Return the raw digit string, optional formatted value, and crop details."""
    if places is not None and (type(places) is not int or places not in DECIMAL_PLACES):
        raise ValueError("Decimal places must be unspecified or a whole number from 0 to 3.")
    start = perf_counter()
    photo = load_photo(data)
    if manual_crop is not None:
        if len(manual_crop) != 4:
            raise ValueError("Draw a rectangle around the meter digits.")
        left, top, right, bottom = manual_crop
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("Draw a rectangle inside the photo.")
        manual_crop = (left * photo.width, top * photo.height,
                       right * photo.width, bottom * photo.height)
    weights, threshold, reader = selected_models(review)
    TEMP.mkdir(parents=True, exist_ok=True)
    result = dict(status="no_window", digits=None, formatted=None, decimal_places=places,
                  ocr_text=None, detector_score=None, reader_score=None, box=None,
                  crop_source="manual" if manual_crop is not None else "detector",
                  image_size=list(photo.size), detector_seconds=None, reader_seconds=None)
    crop = None
    with tempfile.TemporaryDirectory(prefix="photo-", dir=TEMP) as location:
        directory = Path(location)
        if manual_crop is None:
            image_path = directory / "photo.png"
            photo.save(image_path, compress_level=1)
            stage_start = perf_counter()
            detection = run_worker("detector", weights, image_path, directory, threshold)
            result["detector_seconds"] = round(perf_counter() - stage_start, 2)
        else:
            detection = {"box": manual_crop, "score": None}
        if detection:
            left, top, right, bottom = detection["box"]
            box = (max(0, math.floor(left)), max(0, math.floor(top)),
                   min(photo.width, math.ceil(right)), min(photo.height, math.ceil(bottom)))
            if box[2] > box[0] and box[3] > box[1]:
                crop = photo.crop(box)
                crop_path = directory / "crop.png"
                crop.save(crop_path, compress_level=1)
                stage_start = perf_counter()
                recognition = run_worker("reader", reader, crop_path, directory)
                raw = recognition["text"]
                digits = raw if re.fullmatch(r"[0-9]+", raw) else None
                result.update(status="ok" if digits else "unreadable", digits=digits,
                              formatted=format_reading(digits, places) if digits and places is not None else None,
                              ocr_text=raw, box=box, detector_score=detection["score"],
                              reader_score=recognition["score"],
                              reader_seconds=round(perf_counter() - stage_start, 2))
    if include_images:
        result["photo_preview"] = preview(photo, result["box"])
        result["crop_preview"] = preview(crop) if crop is not None else None
    result["elapsed_seconds"] = round(perf_counter() - start, 2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--decimals", type=int, choices=DECIMAL_PLACES)
    parser.add_argument("--review", type=Path, default=REFERENCE)
    args = parser.parse_args()
    with args.image.open("rb") as photo_file:
        prediction = predict_meter(photo_file.read(MAX_BYTES + 1), places=args.decimals, review=args.review)
    print(json.dumps(prediction, indent=2))
