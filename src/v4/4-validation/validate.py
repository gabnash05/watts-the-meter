"""Report v4 training history and explicitly evaluate held-out validation records."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import file_digest
import json
from math import isfinite
from os import scandir
from os.path import normcase
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[3]
LOCAL = ROOT / ".local-data"
WORK = LOCAL / "v4"
INVENTORY = WORK / "consolidated"
V3 = LOCAL / "v3"
RUNS = WORK / "full-training"
SPLITS = {"train", "valid", "test"}
LOSSES = ("box_loss", "cls_loss", "dfl_loss")
DETECTOR_SCORES = ("precision", "recall", "mAP50", "mAP50-95")
READER_SCORES = ("overall_exact_match", "tight_exact_match", "wide_exact_match",
                 "overall_character_error_rate", "wide_character_error_rate")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    require(isinstance(data, dict), f"Expected an object in {path}")
    return data


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def number(value, label):
    result = float(value)
    require(isfinite(result) and result >= 0, f"Invalid value in {label}")
    return result


def detector_history(run):
    path = run / "results.csv"
    fields = [f"{phase}/{loss}" for phase in ("train", "val") for loss in LOSSES]
    fields += [f"metrics/{score}(B)" for score in DETECTOR_SCORES]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        table.fieldnames = [field.strip() for field in (table.fieldnames or [])]
        require(set(fields + ["epoch"]) <= set(table.fieldnames), f"Unexpected CSV columns in {path}")
        epochs = [{"epoch": int(row["epoch"]), **{field: number(row[field], field) for field in fields}}
                  for row in table]
    check_epochs(epochs, path)
    return epochs


def check_epochs(rows, path):
    epochs = [row["epoch"] for row in rows]
    require(epochs and epochs == list(range(1, len(rows) + 1)),
            f"Expected unique, consecutive epochs starting at 1 in {path}")


def reader_scores(data):
    groups = data["by_group"]
    tight = [groups[f"{utility}/tight"] for utility in ("electricity", "water")]
    wide = [groups[f"{utility}/wide"] for utility in ("electricity", "water")]
    views = tight + wide
    for group in views:
        require(all(type(group[key]) is int and group[key] >= 0
                    for key in ("n", "exact", "edits", "characters"))
                and 0 <= group["exact"] <= group["n"] and group["n"] > 0
                and group["characters"] >= group["n"], "Invalid reader validation counts")
    scores = {
        "overall_exact_match": sum(row["exact"] for row in views) / sum(row["n"] for row in views),
        "tight_exact_match": sum(row["exact"] for row in tight) / sum(row["n"] for row in tight),
        "wide_exact_match": sum(row["exact"] / row["n"] for row in wide) / len(wide),
        "overall_character_error_rate": sum(row["edits"] for row in views) / sum(row["characters"] for row in views),
        "wide_character_error_rate": sum(row["edits"] / row["characters"] for row in wide) / len(wide),
    }
    return scores


def reader_history(run):
    reports = []
    for path in run.glob("validation-*.json"):
        epoch = int(path.stem.removeprefix("validation-"))
        data = read_json(path)
        require(data.get("epoch", epoch) == epoch, f"Epoch disagrees with filename in {path}")
        reports.append((epoch, data))
    reports.sort(key=lambda item: item[0])
    rows = [{"epoch": epoch, **reader_scores(data),
             "train_loss": number(data["train_loss"], "train_loss") if "train_loss" in data else None}
            for epoch, data in reports]
    check_epochs(rows, run)
    best = reports[-1][1].get("best", {})
    markers = {}
    for name in ("overall", "wide"):
        if name in best:
            epoch = best[name]["epoch"]
            require(type(epoch) is int and 1 <= epoch <= len(rows), f"Invalid best-{name} epoch in {run}")
            require(abs(number(best[name]["score"], name) - rows[epoch - 1][f"{name}_exact_match"]) < 1e-9,
                    f"Best-{name} score disagrees with epoch {epoch} in {run}")
            markers[name] = epoch
    return rows, markers


def load_inventory(name, recorded):
    path = INVENTORY / f"{name}.jsonl"
    require(sha(path) == recorded, f"{path.name} fingerprint differs from the selected training run")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    index = {}
    for row in rows:
        key = row["id"]
        require(isinstance(key, str) and key and key not in index and row["split"] in SPLITS,
                f"Invalid or duplicate record ID or split in {path}: {key}")
        require(row["utility"] in {"electricity", "water"} and row["source"], f"Invalid source for {key}")
        index[key] = row
    return index


def digit_string(value):
    return isinstance(value, str) and value.isascii() and value.isdigit()


def inside(box, size):
    left, top, right, bottom = box
    width, height = size
    return 0 <= left < right <= width and 0 <= top < bottom <= height


def local_file(relative, directory_files):
    relative_path = Path(relative)
    require(not relative_path.anchor and ".." not in relative_path.parts, f"Invalid local dataset path: {relative}")
    path = LOCAL / relative_path
    require(normcase(path.name) in directory_files(path.parent), f"Missing local dataset file: {relative}")
    return path


def validation_inputs(args, histories):
    detector_meta = read_json(args.detector_run.with_name(args.detector_run.name + "-inputs.json"))
    reader_meta = read_json(args.reader_run / "inputs.json")
    photographs = load_inventory("detector", detector_meta["manifest_sha256"])
    records = load_inventory("reader", reader_meta["manifest_sha256"])
    photos = [row for row in photographs.values() if row["split"] == "valid"]
    readings = [row for row in records.values() if row["split"] == "valid"]
    require(photos and readings, "Expected nonempty validation inventories")
    require(len(histories[0]) <= detector_meta["epochs"] and len(histories[1]) <= reader_meta["epochs"],
            "Completed epoch count exceeds the configured run length")
    size = detector_meta["imgsz"]
    require(type(size) is int and size >= 32 and size % 32 == 0, "Invalid detector image size")
    require(len(readings) == reader_meta["validation_readings"], "Validation reading count differs from run metadata")
    require(Counter(row["source"] for row in photos) == detector_meta["source_counts"]["valid"],
            "Detector validation source counts differ from run metadata")

    # Use one directory listing for groups of sibling files on the dataset drive.
    @lru_cache(maxsize=None)
    def directory_files(directory):
        with scandir(directory) as entries:
            return {normcase(entry.name) for entry in entries if entry.is_file()}

    def existing(relative):
        return local_file(relative, directory_files)

    @lru_cache(maxsize=None)
    def member_names(relative):
        with ZipFile(existing(relative)) as archive:
            return set(archive.namelist())

    for row in photos:
        require(row["orientation"] in {"stored", "exif"} and row["boxes"]
                and all(inside(box, row["size"]) for box in row["boxes"]), f"Invalid geometry for {row['id']}")
        if "archive" in row:
            require(row["member"] in member_names(row["archive"]), f"Missing ZIP member for {row['id']}")
        else:
            existing(row["image"])
    pairs = []
    seen = set()
    for row in readings:
        key = row["id"]
        require(digit_string(row["digits"]) and row["display_type"] in {"lcd", "rolling"},
                f"Invalid transcription for {key}")
        existing(row["tight"])
        if "wide" in row:
            require(row["wide"] != row["tight"] and row.get("photo_id"), f"Missing distinct wide view for {key}")
            existing(row["wide"])
        if "photo_id" in row:
            photo = photographs.get(row["photo_id"])
            require(photo and all(photo[field] == row[field] for field in ("split", "source", "utility"))
                    and photo["id"] not in seen, f"Invalid or duplicate photo pairing for {key}")
            if row["source"] == "dryad":
                require(row.get("wide_evidence"), f"Missing Dryad pairing evidence for {key}")
            if "photo" in row:
                require(row["photo"] == photo.get("image"), f"Photo path differs for {key}")
            pairs.append((photo, row))
            seen.add(photo["id"])
    require(pairs, "No verified same-split photo and transcription pairs")
    require(not any(row["source"] == "russian" for row in readings), "Numeric-only labels are in the reader inventory")

    # Relative paths in training metadata belong to this project.
    detector = (args.detector_run / "weights/best.pt", size)
    readers = {
        "v4 best overall": args.reader_run / "best-overall.pt",
        "v4 best wide": args.reader_run / "best-wide.pt",
    }
    _, _, markers = histories
    require(set(markers) == {"overall", "wide"}, "This reader run has no best-overall and best-wide epoch records")
    for path in [detector[0], *readers.values(), V3 / "parseq-main/hubconf.py"]:
        require(path.is_file() and path.stat().st_size > 0, f"Missing input: {path}")
    require((V3 / "vendor").is_dir(), f"Missing PARSeq package overlay: {V3 / 'vendor'}")
    provenance = {"split": "valid", "detector_run": str(args.detector_run), "reader_run": str(args.reader_run),
                  "detector_manifest_sha256": detector_meta["manifest_sha256"],
                  "reader_manifest_sha256": reader_meta["manifest_sha256"]}
    return photos, readings, pairs, detector, readers, provenance


def emit(**fields):
    for key, value in fields.items():
        print(f"{key}: {json.dumps(value, ensure_ascii=True)}", flush=True)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        emit(error=message, help=f"Run {self.prog} --help for supported arguments.")
        raise SystemExit(2)


def main():
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("-v", "-V", "--version", action="version", version="0.2.0")
    parser.add_argument("command", choices=("check", "history", "evaluate"), default="check", nargs="?")
    parser.add_argument("--detector-run", type=Path, default=RUNS / "detector")
    parser.add_argument("--reader-run", type=Path, default=RUNS / "reader-20epoch")
    parser.add_argument("--output", type=Path, help="New report directory for history or evaluate")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="Inference device for evaluate")
    args = parser.parse_args()
    if args.command == "check" and args.output is not None:
        parser.error("--output applies to history and evaluate")
    try:
        args.detector_run = args.detector_run.resolve()
        args.reader_run = args.reader_run.resolve()
        histories = (detector_history(args.detector_run), *reader_history(args.reader_run))
        inputs = validation_inputs(args, histories) if args.command != "history" else None
        if args.command == "check":
            photos, readings, pairs, *_ = inputs
            emit(status="ready", detector_epochs=len(histories[0]), reader_epochs=len(histories[1]),
                 detector_photos=len(photos), reader_readings=len(readings),
                 reader_wide_views=sum("wide" in row for row in readings), pipeline_pairs=len(pairs))
            return 0
        from report import write_report
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = (args.output or WORK / "validation" / f"{args.command}-v4-{stamp}").resolve()
        require(not output.exists(), f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".validation-", dir=output.parent) as temporary:
            stage = Path(temporary) / "report"
            stage.mkdir()
            if args.command == "evaluate":
                from evaluate import evaluate
                metrics, provenance = evaluate(inputs, args.device, stage)
            else:
                metrics, provenance = [], {"detector_run": str(args.detector_run), "reader_run": str(args.reader_run)}
            write_report(stage, histories, metrics, provenance)
            require(not output.exists(), f"Output already exists: {output}")
            stage.rename(output)
        emit(status="complete", report=str(output / "index.html"))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, BadZipFile) as error:
        emit(error=str(error), help="Run check with the intended run directories. For history, verify both log folders.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
