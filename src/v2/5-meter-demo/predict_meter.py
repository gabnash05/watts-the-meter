"""Locate and read a Dryad-style water-meter register from a photo."""
import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

source = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(source), str(source / "3-training")]
from dryad import LOCAL, REPORTS, WORK, read_json
from train_reader import get_reader

DETECTOR_TIMEOUT_SECONDS = 360


def open_crop(image, box=None):
    with Image.open(image, formats=["JPEG", "PNG", "WEBP"]) as photo:
        if photo.width * photo.height > 50_000_000 or getattr(photo, "n_frames", 1) != 1:
            raise ValueError("Choose a single still photo up to 50 megapixels.")
        crop = ImageOps.exif_transpose(photo).convert("RGB")
    if box is not None:
        left, top, right, bottom = box
        if not (0 <= left < right <= crop.width and 0 <= top < bottom <= crop.height):
            raise ValueError("Choose a crop inside the EXIF-oriented image.")
        crop = crop.crop(box)
    return crop


def predict(crop, validation=REPORTS / "valid.json", expected_wheels=None):
    report = read_json(validation)
    name = report["selected"]
    inference = Path(report["runs"]) / name / "inference"
    WORK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as temporary:
        image = Path(temporary) / "crop.png"
        crop.save(image)
        [(raw, score)] = get_reader(inference)([image])
    digits = raw if re.fullmatch(r"[0-9]{5,6}", raw) else None
    needs_review = digits is None or (expected_wheels is not None and len(digits) != expected_wheels)
    return {"model": name, "raw": raw, "digits": digits, "score": float(score),
            "status": "retake_or_enter_manually" if needs_review else "confirm_crop"}


def locate(photo, report):
    detector_python = LOCAL / "training/detector-env/Scripts/python.exe"
    if not detector_python.is_file() or not report.is_file():
        raise FileNotFoundError("Set up the detector GPU environment and run detector validation first.")
    WORK.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=WORK) as directory:
        image, output = Path(directory) / "photo.png", Path(directory) / "result.json"
        photo.save(image, compress_level=1)
        command = [str(detector_python), str(Path(__file__).with_name("detect_register.py")),
                   str(image), str(report), str(output)]
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                    timeout=DETECTOR_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("The detector did not return within six minutes.") from error
        if result.returncode:
            raise RuntimeError(f"Detector failed: {result.stderr or result.stdout}")
        return read_json(output)


def detected_bounds(box, size):
    left, top, right, bottom = box
    width, height = size
    return (max(0, math.floor(left)), max(0, math.floor(top)),
            min(width, math.ceil(right)), min(height, math.ceil(bottom)))


def predict_photo(image, validation, detector_report, expected_wheels=None, box=None, already_cropped=False):
    if box is not None or already_cropped:
        crop = open_crop(image, box)
        result = predict(crop, validation, expected_wheels)
        return {**result, "crop_source": "manual" if box is not None else "close_up", "box": box}, crop

    photo = open_crop(image)
    detection = locate(photo, detector_report)
    if detection is not None:
        bounds = detected_bounds(detection["box"], photo.size)
        if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
            crop = photo.crop(bounds)
            result = predict(crop, validation, expected_wheels)
            return {**result, "crop_source": "detector", "box": bounds,
                    "detector_score": detection["score"]}, crop
    return {"status": "no_register_retake_or_crop_manually", "crop_source": "detector",
            "digits": None, "raw": None, "box": None}, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    crop = parser.add_mutually_exclusive_group()
    crop.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    crop.add_argument("--already-cropped", action="store_true")
    parser.add_argument("--expected-wheels", type=int, choices=(5, 6))
    parser.add_argument("--validation", type=Path, default=REPORTS / "valid.json")
    parser.add_argument("--detector-report", type=Path, default=REPORTS / "detector-valid.json")
    parser.add_argument("--save-crop", type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    result, crop_image = predict_photo(args.image, args.validation, args.detector_report,
                                       args.expected_wheels, args.crop, args.already_cropped)
    if args.save_crop and crop_image is not None:
        with args.save_crop.open("xb") as handle:
            crop_image.save(handle, format="PNG")
    result_json = json.dumps(result, indent=2)
    if args.output_json:
        with args.output_json.open("x", encoding="utf-8") as handle:
            handle.write(result_json + "\n")
    else:
        print(result_json)
