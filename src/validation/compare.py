"""Audit and compare the saved Watt's the Meter detector and reader models."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from common import (DESTINATION, DETECTORS, LOCAL, READERS, ROOT, emit, jsonl,
                    read_json, require, verify_fingerprints, write_json)

WORKER = Path(__file__).with_name("worker.py")


def invoke(stage, model, audit_path, work):
    env = "reader-env" if model.engine == "paddle" else "detector-env"
    python = LOCAL / "training" / env / "Scripts/python.exe"
    require(python.is_file(), f"Missing model environment: {python}")

    def launch(command, inputs, folder):
        cmd = [str(python), "-u", "-B", str(WORKER), command, model.id, str(inputs), str(folder)]
        for attempt in range(3):
            try:
                subprocess.run(cmd, cwd=ROOT, check=True)
                return
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                emit(stage=command, model=model.id, retry=attempt + 1)

    if stage == "reader":
        launch(stage, audit_path, work)
        return

    photos = read_json(audit_path)["photos"]
    out = work / model.id
    out.mkdir(exist_ok=True)
    # Fresh processes bound the native memory retained during long GPU/CPU passes.
    batch_size = 500
    for offset in range(0, len(photos), batch_size):
        batch = photos[offset:offset + batch_size]
        chunk = out / f"chunk-{offset:05}"
        chunk.mkdir(exist_ok=True)
        manifest = chunk / "inputs.json"
        ids = [row["id"] for row in batch]
        complete = chunk / "complete.json"
        if not (complete.is_file() and read_json(complete) == ids
                and (chunk / "candidates.npz").is_file() and (chunk / "predictions.jsonl").is_file()):
            write_json(manifest, {"photos": batch})
            launch("detector-chunk", manifest, chunk)
        emit(stage="detector", model=model.id, photos_completed=offset + len(batch), photos_total=len(photos))
    launch("detector-merge", audit_path, work)


def check_audit(data):
    from dataclasses import asdict

    require(data["schema"] == 1 and data["split"] == "valid", "Expected a frozen comparison validation audit")
    require(data["models"] == [asdict(model) for model in (*DETECTORS, *READERS)],
            "Comparison model registry has changed. Build a new audit.")
    require(all(f".local-data/{model.weights}" in data["fingerprints"] for model in (*DETECTORS, *READERS)),
            "Audit is missing checkpoint fingerprints")
    verify_fingerprints(data["fingerprints"])
    for key in ("photos", "readings"):
        require(data[key] and all(r["split"] == "valid" for r in data[key]), f"Invalid audit {key} split")
        require(len({r["id"] for r in data[key]}) == len(data[key]), f"Duplicate audit {key}")
    photos = {r["id"]: r for r in data["photos"]}
    readings = {r["id"]: r for r in data["readings"]}
    require(data["pairs"] and len({r["photo_id"] for r in data["pairs"]}) == len(data["pairs"]),
            "Missing or duplicate audit photo pairs")
    for pair in data["pairs"]:
        row, photo = readings[pair["reading_id"]], photos[pair["photo_id"]]
        require(row["photo_id"] == photo["id"] and row["source"] == photo["source"]
                and row["utility"] == photo["utility"], "Audit contains an invalid photo–reading pair")
    return photos, readings


def legacy_helpers():
    sys.path.insert(0, str(ROOT / "src/v4/3-training"))
    sys.path.insert(0, str(ROOT / "src/v4/4-validation"))
    from evaluate import confidence_extremes, evidence_image, photo_pixels, reading_record, reading_metrics
    return confidence_extremes, evidence_image, photo_pixels, reading_record, reading_metrics


def make_reader_inputs(work, photo_index, readings, pairs, detector_results, photo_pixels):
    from PIL import Image, ImageOps

    inputs = work / "crops"
    inputs.mkdir()
    cases = []
    keys = {}

    def add(key, pixels):
        path = inputs / f"{len(cases):05d}.png"
        pixels.save(path)
        keys[key] = str(len(cases))
        cases.append({"key": keys[key], "path": str(path)})

    for row in readings.values():
        with Image.open(LOCAL / row["tight"]) as crop:
            add(("annotated", row["id"]), ImageOps.exif_transpose(crop).convert("RGB"))
    with ExitStack() as stack:
        archives = {}
        for pair in pairs:
            ident = pair["photo_id"]
            image = photo_pixels(photo_index[ident], archives, stack)
            for detector in DETECTORS:
                bounds = detector_results[detector.id][ident]["box"]
                if bounds:
                    add((detector.id, ident), image.crop(bounds))
    write_json(work / "reader-inputs.json", cases)
    return keys


def pipeline_predictions(reader, detector, pairs, readings, detected, keys, guesses, reading_record):
    rows = []
    for pair in pairs:
        row, photo_id = readings[pair["reading_id"]], pair["photo_id"]
        key = keys.get((detector, photo_id))
        raw, confidence = guesses[key] if key is not None else (None, None)
        hit = detected[photo_id]
        rows.append({"stage": "pipeline", "model": reader, "detector": detector,
                     **reading_record(row, "detector crop", raw), "photo_id": photo_id, "confidence": confidence,
                     "detector_miss": not hit["box"], "iou": hit["iou"], "coverage": hit["coverage"]})
    return rows


def reader_gallery(output, name, rows, photos, readings, hits, helpers):
    from PIL import Image, ImageOps

    confidence_extremes, evidence_image, photo_pixels, *_ = helpers
    results = []
    with ExitStack() as stack:
        archives = {}
        for band, entries in confidence_extremes(rows, "confidence"):
            for row in entries:
                photo = photos[row["photo_id"]]
                detection = hits[photo["id"]]
                image = photo_pixels(photo, archives, stack)
                with Image.open(LOCAL / readings[row["id"]]["tight"]) as manual:
                    filename = f"{name}-confidence-{len(results) + 1}.jpg"
                    evidence_image(image, ImageOps.exif_transpose(manual).convert("RGB"),
                                   image.crop(detection["box"]), detection, output / filename)
                results.append({"stage": "reader", "model": name, "band": band, "image": filename,
                                "photo_id": photo["id"], "source": row["source"], "id": row["id"],
                                "confidence": row["confidence"],
                                "detail": f"Expected {row['expected']} · read {row['raw']}"})
    return results


def run_benchmark(audit_path, audit, output, work):
    photos, readings = check_audit(audit)
    helpers = legacy_helpers()
    _, _, photo_pixels, reading_record, reading_metrics = helpers
    metrics, gallery = [], []
    detector_results = {}
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        def write_rows(rows):
            import json
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

        for detector in DETECTORS:
            invoke("detector", detector, audit_path, work)
            folder = work / detector.id
            result = read_json(folder / "summary.json")
            require(set(result["hits"]) == set(photos), f"Wrong detector cohort for {detector.id}")
            detector_results[detector.id] = result["hits"]
            metrics.extend(result["metrics"])
            gallery.extend(result["gallery"])
            write_rows(jsonl(folder / "predictions.jsonl"))
        keys = make_reader_inputs(work, photos, readings, audit["pairs"], detector_results, photo_pixels)
        for reader in READERS:
            invoke("reader", reader, audit_path, work)
            guesses = read_json(work / f"{reader.id}.json")
            require(set(guesses) == set(keys.values()), f"Wrong reader cohort for {reader.id}")
            reference = []
            for row in readings.values():
                raw, confidence = guesses[keys["annotated", row["id"]]]
                reference.append({"stage": "reader", "model": reader.id, **reading_record(row, "annotated crop", raw),
                                  "paired": False, "confidence": confidence})
            write_rows(reference)
            metrics.extend(reading_metrics("reader", reader.id, reference))
            for detector in DETECTORS:
                hits = detector_results[detector.id]
                records = pipeline_predictions(reader.id, detector.id, audit["pairs"], readings, hits, keys,
                                               guesses, reading_record)
                write_rows(records)
                for row in reading_metrics("pipeline", reader.id, records):
                    metrics.append({**row, "detector": detector.id})
                if detector.id == "v4-yolo":
                    gallery.extend(reader_gallery(output, reader.id, records, photos, readings, hits, helpers))
    matrix = {(row["detector"], row["model"]): row["n"] for row in metrics
              if row["stage"] == "pipeline" and row["group"] == "all"}
    require(matrix == {(det.id, rec.id): len(audit["pairs"]) for det, rec in product(DETECTORS, READERS)},
            "Incomplete or inconsistent full-photo matrix")
    from compare_report import write_report
    write_report(output, audit, metrics, gallery)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        emit(error=message, help="Run compare.py --help for the audit and evaluate commands.")
        raise SystemExit(2)


def main():
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("-v", "-V", "--version", action="version", version="1.0.0")
    commands = parser.add_subparsers(dest="command", parser_class=Parser)
    audit_cmd = commands.add_parser("audit", help="Freeze shared validation cohorts", allow_abbrev=False)
    audit_cmd.add_argument("--output", type=Path, help="New audit directory")
    evaluate_cmd = commands.add_parser("evaluate", help="Score the recorded cohorts", allow_abbrev=False)
    evaluate_cmd.add_argument("--audit", required=True, type=Path, help="Path to a frozen audit.json")
    evaluate_cmd.add_argument("--output", type=Path, help="New report directory")
    args = parser.parse_args()
    if args.command is None:
        audits = len(list(DESTINATION.glob("audit-*/audit.json")))
        reports = len(list(DESTINATION.glob("evaluate-*/index.html")))
        emit(audits=audits, reports=reports, help="Run compare.py audit, or compare.py evaluate --audit <audit.json>.")
        return 0
    try:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = (args.output or DESTINATION / f"{args.command}-{stamp}").resolve()
        require(not output.exists(), f"Output already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".comparison-", dir=output.parent) as temp:
            stage = Path(temp) / "output"
            stage.mkdir()
            if args.command == "audit":
                from audit import audit
                cohort = audit()
                write_json(stage / "audit.json", cohort)
                artifact = "audit.json"
            else:
                audit_path = args.audit.resolve()
                cohort = read_json(audit_path)
                work = stage / "work"
                work.mkdir()
                snapshot = stage / "audit.json"
                write_json(snapshot, cohort)
                run_benchmark(snapshot, cohort, stage, work)
                require(work.resolve().parent == stage.resolve(), 'Unexpected scratch path')
                shutil.rmtree(work)
                artifact = "index.html"
            require(not output.exists(), f"Output already exists: {output}")
            stage.rename(output)
        emit(status="complete", artifact=str(output / artifact), detector_photos=len(cohort["photos"]),
             reader_crops=len(cohort["readings"]), pipeline_pairs=len(cohort["pairs"]))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, BadZipFile, subprocess.CalledProcessError) as error:
        emit(error=str(error), help="Check saved inputs and runtimes. A changed input requires a fresh audit.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
