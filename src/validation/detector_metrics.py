"""Single-register scoring with bounded memory per IoU threshold."""
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace


def average_precision(stats):
    import numpy as np
    from ultralytics.utils.metrics import compute_ap

    scores = np.concatenate([entry[0] for entry in stats])
    if not len(scores):
        return 0.0, 0.0
    truth = np.concatenate([entry[1] for entry in stats])
    labels = sum(entry[2] for entry in stats)
    order = np.argsort(-scores)
    del scores
    ranks = np.arange(1, len(order) + 1, dtype=np.int32)
    values = []
    for column in range(truth.shape[1]):
        positives = truth[order, column].cumsum(dtype=np.int32)
        # Same one-class precision and recall curves as Ultralytics. Discard
        # each pair of curves before calculating the next IoU threshold.
        value, _, _recall_with_sentinels = compute_ap(positives / (labels + 1e-16), positives / ranks)
        values.append(value)
        del positives, _, _recall_with_sentinels
    return float(values[0]), float(np.mean(values))


def scan_detector(model, name, size, photos, device, output):
    import torch
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import box_iou

    from evaluate import (AP_CONFIDENCE, MAX_DETECTIONS, NMS_IOU, TOP_CONFIDENCE,
                          detection_record, photo_pixels, write_example)
    from models import crop_box
    from recipe_trials import overlap
    from common import emit, require

    require(len(model.names) == 1, f"{name} should have one register class")
    matcher = SimpleNamespace(iouv=torch.linspace(0.50, 0.95, 10))
    stats, by_photo = [], {}
    with ExitStack() as stack:
        archives = {}
        for index, row in enumerate(photos, 1):
            image = photo_pixels(row, archives, stack)
            result = model.predict(image, imgsz=size, device=device, conf=AP_CONFIDENCE,
                                   iou=NMS_IOU, max_det=MAX_DETECTIONS, verbose=False)[0]
            boxes = result.boxes.xyxy.detach().cpu()
            scores = result.boxes.conf.detach().cpu()
            classes = result.boxes.cls.detach().cpu()
            require(not len(classes) or bool((classes == 0).all()), "Expected normalized register class 0")
            references = torch.tensor(row["boxes"], dtype=torch.float32)
            target = torch.zeros(len(references))
            matched = BaseValidator.match_predictions(matcher, classes, target, box_iou(references, boxes))
            stat = scores.numpy(), matched.numpy(), len(target)

            best = int(scores.argmax()) if len(scores) else None
            confidence = float(scores[best]) if best is not None else None
            candidate = crop_box(boxes[best].tolist(), *image.size) if best is not None else None
            chosen = candidate if confidence is not None and confidence >= TOP_CONFIDENCE else None
            record = detection_record(row, chosen, confidence, overlap)
            record["candidate_box"] = candidate
            record["candidate_iou"] = max(overlap(candidate, ref)[0] for ref in row["boxes"]) if candidate else None
            stats.append(stat)
            write_example(output, "detector", name, record)
            by_photo[row["id"]] = record
            if index % 500 == 0:
                emit(stage="detector", model=name, photos_completed=index, photos_total=len(photos))

    return stats, by_photo


def summarize_detector(name, rows, stats):
    from evaluate import detector_counts

    records, group_stats = defaultdict(list), defaultdict(list)
    for row, stat in zip(rows, stats, strict=True):
        for group in ("all", f"utility/{row['utility']}", f"source/{row['source']}"):
            records[group].append(row)
            group_stats[group].append(stat)
    metrics = []
    for group, items in records.items():
        map50, map50_95 = average_precision(group_stats[group])
        metrics.append({"stage": "detector", "model": name, "group": group, **detector_counts(items),
                        "map50": map50, "map50_95": map50_95})
    return metrics


def score_detector(model, name, size, photos, device, output):
    stats, hits = scan_detector(model, name, size, photos, device, output)
    return summarize_detector(name, hits.values(), stats), hits


def save_candidates(path, stats):
    import numpy as np

    np.savez(path, conf=np.concatenate([row[0] for row in stats]),
             correct=np.concatenate([row[1] for row in stats]),
             counts=np.array([(len(row[0]), row[2]) for row in stats], dtype=np.int32))


def open_candidates(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as payload:
        scores, correct, counts = payload["conf"], payload["correct"], payload["counts"]
    offset = 0
    for count, labels in counts:
        stop = offset + count
        yield scores[offset:stop], correct[offset:stop], int(labels)
        offset = stop
