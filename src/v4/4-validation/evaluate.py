"""Score v4 validation examples with the pinned YOLO and PARSeq runtimes."""
from collections import defaultdict
from contextlib import ExitStack
from itertools import batched
import json
import os
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from validate import LOCAL, ROOT, V3, digit_string, emit, require, sha

AP_CONFIDENCE = 0.001
TOP_CONFIDENCE = 0.25
NMS_IOU = 0.70
MAX_DETECTIONS = 300
CONFIDENCE_EXAMPLES = 3


def write_example(stream, stage, model, record):
    stream.write(json.dumps({"stage": stage, "model": model, **record}, ensure_ascii=False) + "\n")


def identity(row):
    return {field: row[field] for field in ("id", "source", "utility")}


def photo_pixels(row, archives, stack):
    from PIL import Image, ImageOps

    if "archive" in row:
        path = LOCAL / row["archive"]
        if path not in archives:
            archives[path] = stack.enter_context(ZipFile(path))
        stream = archives[path].open(row["member"])
    else:
        stream = (LOCAL / row["image"]).open("rb")
    with stream, Image.open(stream) as raw:
        image = ImageOps.exif_transpose(raw) if row["orientation"] == "exif" else raw
        require(image.size == tuple(row["size"]), f"Photo dimensions differ for {row['id']}")
        pixels = image.convert("RGB")
        pixels.info.clear()
        return pixels


def detection_record(row, box, score, overlap):
    if box is None:
        return {**identity(row), "box": None, "score": score, "reference": row["boxes"][0],
                "iou": 0.0, "coverage": 0.0}
    reference = max(row["boxes"], key=lambda ref: overlap(box, ref)[0])
    iou, coverage = overlap(box, reference)
    return {**identity(row), "box": box, "score": score, "reference": reference, "iou": iou, "coverage": coverage}


def detector_counts(records):
    n = len(records)
    localized = sum(row["iou"] >= 0.50 for row in records)
    covered = sum(row["coverage"] >= 0.95 for row in records)
    misses = sum(row["box"] is None for row in records)
    return {"n": n, "localized": localized, "localization_rate": localized / n,
            "covered": covered, "coverage_rate": covered / n, "misses": misses, "miss_rate": misses / n}


def score_detector(model, name, size, photos, device, output):
    import numpy as np
    import torch
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import DetMetrics, box_iou

    from models import crop_box
    from recipe_trials import overlap

    require(len(model.names) == 1, f"{name} should have one register class")
    # Use the pinned Ultralytics validator matcher on boxes in the original pixel coordinates.
    matcher = SimpleNamespace(iouv=torch.linspace(0.50, 0.95, 10))
    records, ap = defaultdict(list), {}
    by_photo = {}
    with ExitStack() as stack:
        archives = {}
        for index, row in enumerate(photos, 1):
            if index % 500 == 0:
                emit(stage="detector", model=name, photos_completed=index - 1, photos_total=len(photos))
            image = photo_pixels(row, archives, stack)
            result = model.predict(image, imgsz=size, device=device, conf=AP_CONFIDENCE,
                                   iou=NMS_IOU, max_det=MAX_DETECTIONS, verbose=False)[0]
            boxes = result.boxes.xyxy.detach().cpu()
            scores = result.boxes.conf.detach().cpu()
            classes = result.boxes.cls.detach().cpu()
            references = torch.tensor(row["boxes"], dtype=torch.float32)
            target = torch.zeros(len(references))
            matches = BaseValidator.match_predictions(matcher, classes, target, box_iou(references, boxes))
            stat = {"tp": matches.numpy(), "conf": scores.numpy(), "pred_cls": classes.numpy(),
                    "target_cls": target.numpy(), "target_img": np.zeros(1)}
            best = int(scores.argmax()) if len(scores) else None
            candidate = float(scores[best]) if best is not None else None
            candidate_box = crop_box(boxes[best].tolist(), *image.size) if best is not None else None
            box = candidate_box if candidate is not None and candidate >= TOP_CONFIDENCE else None
            record = detection_record(row, box, candidate, overlap)
            record["candidate_box"] = candidate_box
            record["candidate_iou"] = (max(overlap(candidate_box, ref)[0] for ref in row["boxes"])
                                       if candidate_box else None)
            for label in ("all", f"utility/{row['utility']}", f"source/{row['source']}"):
                if label not in ap:
                    ap[label] = DetMetrics(names=model.names)
                ap[label].update_stats(stat)
                records[label].append(record)
            write_example(output, "detector", name, record)
            by_photo[row["id"]] = record

    metrics = []
    for group, rows in records.items():
        measure = ap[group]
        measure.process()
        metrics.append({"stage": "detector", "model": name, "group": group, **detector_counts(rows),
                        "map50": float(measure.box.map50), "map50_95": float(measure.box.map)})
    return metrics, by_photo


def reading_counts(rows):
    n = len(rows)
    exact = sum(row["exact"] for row in rows)
    edits = sum(row["edits"] for row in rows)
    characters = sum(len(row["expected"]) for row in rows)
    return {"n": n, "exact": exact, "accuracy": exact / n, "edits": edits,
            "characters": characters, "cer": edits / characters}


def reading_record(row, view, raw):
    from recipe_trials import edit_distance

    expected = row["digits"]
    prediction = raw if digit_string(raw) else None
    # Invalid text is incorrect for exact match. Keep its raw edits for CER.
    return {**identity(row), "display_type": row["display_type"], "digit_count": len(expected),
            "view": view, "expected": expected, "prediction": prediction, "raw": raw,
            "exact": prediction == expected, "edits": edit_distance(raw or "", expected)}


def reading_groups(row):
    return ("all", f"utility/{row['utility']}", f"source/{row['source']}",
            f"display/{row['display_type']}", f"digit_count/{row['digit_count']}")


def reading_metrics(stage, model, records):
    grouped = defaultdict(list)
    for record in records:
        for group in reading_groups(record):
            grouped[group, record["view"]].append(record)
            if stage == "reader" and record["paired"]:
                grouped[group, f"paired {record['view']}"].append(record)
    metrics = []
    for (group, view), rows in grouped.items():
        score = reading_counts(rows)
        if view == "paired wide":
            tight_rows = grouped[group, "paired tight"]
            require({row["id"] for row in rows} == {row["id"] for row in tight_rows},
                    f"Unmatched tight and wide evaluation rows in {group}")
            tight = reading_counts(tight_rows)
            score.update(accuracy_change_from_tight=score["accuracy"] - tight["accuracy"],
                         cer_change_from_tight=score["cer"] - tight["cer"])
        metrics.append({"stage": stage, "model": model, "group": group, "view": view, **score})
    return metrics


def score_reader(reader, name, rows, output):
    from models import open_rgb

    cases = [(row, view) for row in rows for view in ("tight", "wide") if view in row]
    records = []
    for batch in batched(cases, 4):
        predictions = reader.read_many_with_confidence([open_rgb(LOCAL / row[view]) for row, view in batch])
        for (row, view), (raw, confidence) in zip(batch, predictions, strict=True):
            record = {**reading_record(row, view, raw), "paired": "wide" in row, "confidence": confidence}
            write_example(output, "reader", name, record)
            records.append(record)
    return reading_metrics("reader", name, records)


def confidence_extremes(records, score_key, limit=CONFIDENCE_EXAMPLES):
    ranked = sorted((row for row in records if row[score_key] is not None),
                    key=lambda row: (row[score_key], row["id"], row.get("view", "")))
    count = min(limit, (len(ranked) + 1) // 2)
    return [("Lowest", ranked[:count]), ("Highest", list(reversed(ranked[max(count, len(ranked) - limit):])))]


def confidence_gallery(output, gallery, stage, model, records, photos, readings=None, detections=None):
    from PIL import ImageDraw
    from models import open_rgb

    key = "score" if stage == "detector" else "confidence"
    # Include top candidates below the operating threshold when they have a drawable box.
    if stage == "detector":
        records = [row for row in records if row["candidate_box"] is not None]
    with ExitStack() as stack:
        archives = {}
        for band, selection in confidence_extremes(records, key):
            for result in selection:
                filename = f"confidence-{len(gallery) + 1:02d}.jpg"
                if stage == "detector":
                    row = photos[result["id"]]
                    image = photo_pixels(row, archives, stack)
                    draw = ImageDraw.Draw(image)
                    width = max(2, max(image.size) // 180)
                    for reference in row["boxes"]:
                        draw.rectangle(reference, outline="#36e0b6", width=width)
                    draw.rectangle(result["candidate_box"], outline="#ff8d74", width=width)
                    status = "kept" if result["box"] is not None else "below threshold"
                    detail = f"{status} · candidate IoU {result['candidate_iou']:.2f}"
                    photo_id = row["id"]
                    image.thumbnail((680, 520))
                    image.save(output / filename, quality=90)
                else:
                    row = readings[result["id"]]
                    photo_id = result["photo_id"]
                    image = photo_pixels(photos[photo_id], archives, stack)
                    detection = detections[photo_id]
                    manual = open_rgb(LOCAL / row["tight"])
                    evidence_image(image, manual, image.crop(detection["box"]), detection, output / filename)
                    detail = (f"Expected {result['expected']} · read {result['raw']} · "
                              f"{'exact match' if result['exact'] else 'incorrect'}")
                gallery.append({"stage": stage, "model": model, "band": band, "image": filename,
                                "id": result["id"], "photo_id": photo_id, "source": row["source"], "confidence": result[key],
                                "detail": detail})


def evidence_image(image, manual, crop, detection, path):
    from PIL import Image, ImageDraw

    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    width = max(2, max(frame.size) // 180)
    draw.rectangle(detection["reference"], outline="#36e0b6", width=width)
    if detection["box"]:
        draw.rectangle(detection["box"], outline="#ff8d74", width=width)
    frame.thumbnail((600, 480))
    manual.thumbnail((290, 160))
    if crop:
        crop.thumbnail((290, 160))
    canvas = Image.new("RGB", (600, frame.height + 225), "#151d27")
    canvas.paste(frame, ((600 - frame.width) // 2, 0))
    caption = ImageDraw.Draw(canvas)
    caption.text((8, frame.height + 8), "Reference box (green)   Predicted box (orange)", fill="white")
    caption.text((8, frame.height + 30), "Annotated crop", fill="white")
    caption.text((308, frame.height + 30), "Detector crop" if crop else "No detector crop", fill="white")
    canvas.paste(manual, (8, frame.height + 48))
    if crop:
        canvas.paste(crop, (308, frame.height + 48))
    canvas.save(path, quality=88)


def score_pipeline(reader, name, pairs, detections, output, evidence=None):
    from models import open_rgb

    records, failures = [], []
    counts = defaultdict(int)
    with ExitStack() as stack:
        archives = {}
        for photo, row in pairs:
            image = photo_pixels(photo, archives, stack)
            manual = open_rgb(LOCAL / row["tight"])
            detection = detections[photo["id"]]
            box = detection["box"]
            crop = image.crop(box) if box else None
            guesses = reader.read_many_with_confidence([image, manual, crop] if crop else [image, manual])
            if crop is None:
                guesses.append((None, None))
            for view, (text, confidence) in zip(("full frame", "annotated crop", "detector crop"), guesses, strict=True):
                record = {**reading_record(row, view, text), "photo_id": photo["id"], "confidence": confidence}
                if view == "detector crop":
                    record.update(detector_miss=box is None, iou=detection["iou"], coverage=detection["coverage"])
                write_example(output, "pipeline", name, record)
                records.append(record)
            if evidence is None:
                continue
            if box is None:
                reason = "Detector miss"
            elif detection["coverage"] < 0.95:
                reason = "Register clipped"
            elif not record["exact"]:
                reason = "Transcription error"
            else:
                continue
            if counts[reason] < 3:
                filename = f"failure-{len(failures) + 1}.jpg"
                evidence_image(image, manual, crop, detection, evidence / filename)
                failures.append({"image": filename, "reason": reason, "source": row["source"],
                                 "expected": row["digits"], "predicted": record["raw"]})
                counts[reason] += 1
    detector_crops = [record for record in records if record["view"] == "detector crop"]
    return reading_metrics("pipeline", name, records), failures, detector_crops


def evaluate(inputs, device, output):
    photos, readings, pairs, detector, readers, provenance = inputs
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    with TemporaryDirectory(prefix="meter-yolo-") as config:
        had_config = "YOLO_CONFIG_DIR" in os.environ
        os.environ.setdefault("YOLO_CONFIG_DIR", config)
        try:
            return run_inference(photos, readings, pairs, detector, readers, provenance, device, output)
        finally:
            if not had_config:
                os.environ.pop("YOLO_CONFIG_DIR", None)


def run_inference(photos, readings, pairs, detector, readers, provenance, device, output):
    # Initialize the main vision stack before adding the local PARSeq dependency overlay.
    import torch
    import torchvision
    from ultralytics import YOLO

    sys.path.insert(0, str(ROOT / "src/v3"))
    sys.path.insert(0, str(ROOT / "src/v4/3-training"))
    sys.path.insert(0, str(V3 / "vendor"))
    from models import Reader

    require(device == "cpu" or torch.cuda.is_available(), "CUDA unavailable. Use the detector Python environment or --device cpu.")
    torch.set_num_threads(2)
    torch_device = "cuda:0" if device == "cuda" else "cpu"
    yolo_device = 0 if device == "cuda" else "cpu"
    detector_name = "v4 shared"
    detector_path, size = detector
    provenance.update(device=torch_device, ap_confidence=AP_CONFIDENCE,
                      top_box_confidence=TOP_CONFIDENCE, nms_iou=NMS_IOU, max_detections=MAX_DETECTIONS,
                      detectors={detector_name: {"path": str(detector_path), "sha256": sha(detector_path),
                                                 "image_size": size}},
                      readers={name: {"path": str(path), "sha256": sha(path)} for name, path in readers.items()},
                      pair_count=len(pairs))
    metrics, gallery = [], []
    photo_index = {row["id"]: row for row in photos}
    reader_index = {row["id"]: row for row in readings}
    provenance["reader_confidence"] = "Geometric mean of decoded token probabilities, including EOS if emitted"
    provenance["reader_gallery_inputs"] = "Detector crops from verified same-split original photos"
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        emit(stage="detector", model=detector_name, status="started")
        model = YOLO(str(detector_path))
        scores, detections = score_detector(model, detector_name, size, photos, yolo_device, stream)
        metrics.extend(scores)
        confidence_gallery(output, gallery, "detector", detector_name, detections.values(), photo_index)
        del model
        for name, path in readers.items():
            emit(stage="reader", model=name, status="started")
            reader = Reader(path, torch_device)
            metrics.extend(score_reader(reader, name, readings, stream))
            evidence = output if name == "v4 best overall" else None
            scores, failures, pipeline_records = score_pipeline(reader, name, pairs, detections, stream, evidence)
            metrics.extend(scores)
            confidence_gallery(output, gallery, "reader", name, pipeline_records, photo_index, reader_index, detections)
            if evidence:
                (output / "failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
            del reader
    (output / "confidence-examples.json").write_text(json.dumps(gallery, indent=2) + "\n", encoding="utf-8")
    return metrics, provenance
