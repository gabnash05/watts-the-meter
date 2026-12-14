"""Identify holdouts shared by the saved model checkpoints without running inference."""
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from os.path import abspath, normcase
from pathlib import Path
import re
from zipfile import ZipFile

from common import DETECTORS, LOCAL, READERS, ROOT, V4, emit, jsonl, read_json, require, sha

BASE = "prepared-clean/localization"
MIXED = "prepared-clean/localization-dryad"
DIGITS = "prepared-clean/reading-digits"
DRY_PHOTOS = "dryad-v2/detection-clean"
DRY_CROPS = "dryad-v2/clean"
DETECTOR = "v4/consolidated/detector.jsonl"
READER = "v4/consolidated/reader.jsonl"
REVIEW = "src/v1/2-data-cleaning/.local-data/review-decisions.json"


class Sources:
    def __init__(self):
        self.fingerprints = {}

    def track(self, path):
        path = path.resolve()
        key = path.relative_to(ROOT).as_posix()
        if key not in self.fingerprints:
            self.fingerprints[key] = sha(path)
        return path

    def input(self, relative):
        return self.track(LOCAL / relative)


def index(rows, key):
    result = {key(row): row for row in rows}
    require(len(result) == len(rows), "Ambiguous dataset identity")
    return result


def id_for(row):
    return row["member"] if row["source"] == "dryad" else row["source_key"]


def named_files(folder, rows, key):
    entries = index(rows, lambda row: Path(row["image"]).name)
    directory = LOCAL / folder
    files = {path.name for path in directory.iterdir() if path.is_file()}
    require(files == set(entries), f"Training list differs from materialized dataset: {folder}")
    return {key(entries[name]): directory / name for name in sorted(files)}


def training_labels(sources, folder, label, entries, key):
    file = sources.input(f"{folder}/{label}")
    result = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        path, digits = line.split("\t", 1)
        row = entries[path]
        require(row["digits"] == digits, f"Training label differs from manifest: {label}")
        require(key(row) not in result, f"Duplicate training label: {label}")
        result[key(row)] = LOCAL / folder / path
    return result


def model_inputs(sources):
    catalog = []
    for model in (*DETECTORS, *READERS):
        weight = sources.input(model.weights)
        metadata = sources.input(model.metadata)
        if model.engine == "paddle":
            graph = next((path for ext in (".json", ".pdmodel")
                          if (path := weight.with_suffix(ext)).is_file()), None)
            require(graph is not None, f"Inference graph missing for {model.id}")
            sources.track(graph)
            sources.input(str(Path(model.weights).with_suffix(".yml")))
            labels = {"v1-paddle": "training/inputs/reader/train.txt",
                      "v2-paddle": "dryad-v2/clean/train.txt"}[model.id]
            require(labels in metadata.read_text(encoding="utf-8").replace("\\", "/"),
                    f"Saved reader training list differs from registry: {model.id}")
        if model.engine == "yolo" and model.id != "v4-yolo":
            content = metadata.read_text(encoding="utf-8")
            expected = {"electric-yolo": "training/inputs/localization/data.yaml",
                        "mixed-yolo": "training/inputs/localization-dryad/data.yaml",
                        "dryad-yolo": "dryad-v2/detection-clean/data.yaml"}[model.id]
            match = re.search(r"^data:\s*(.+)$", content, re.MULTILINE)
            require(match and match[1].strip().replace("\\", "/").endswith(expected)
                    and re.search(rf"^imgsz: {model.size}\s*$", content, re.MULTILINE),
                    f"Saved detector settings differ from registry: {model.id}")
            sources.input(expected)
        catalog.append(asdict(model))
    return catalog


def photo_training(sources, base, mixed, dry, photos):
    def training(rows):
        return [row for row in rows if row["split"] == "train"]

    def original(row, root, key=id_for):
        return {"id": key(row), "path": LOCAL / root / row["image"], "orientation": "stored"}

    electrical = named_files("training/inputs/localization/images/train", training(base), id_for)
    combined = named_files("training/inputs/localization-dryad/images/train", training(mixed), id_for)
    water = named_files(f"{DRY_PHOTOS}/images/train", dry["train"], lambda row: row["photo_member"])
    alias = {row["source"] + "_" + Path(row["image"]).name: original(row, BASE) for row in base}
    alias.update({"dryad_" + Path(row["image"]).name: original(row, DRY_PHOTOS, lambda r: r["photo_member"])
                  for group in dry.values() for row in group})
    rf_record = read_json(sources.input("v3/detector-short/v3-run.json"))
    for split, digest in rf_record["data"].items():
        require(sha(sources.input(f"v3/data/{split}/_annotations.coco.json")) == digest,
                f"RF-DETR {split} manifest differs from recorded training input")
    rf = read_json(LOCAL / "v3/data/train/_annotations.coco.json")["images"]
    require(all(row["file_name"] in alias for row in rf), "RF-DETR image cannot be mapped to source")

    def from_files(rows):
        return [{"id": ident, "path": path, "orientation": "stored"} for ident, path in rows.items()]

    return {"electric-yolo": from_files(electrical), "mixed-yolo": from_files(combined),
            "dryad-yolo": from_files(water),
            "rf-detr": [{**alias[r["file_name"]], "path": LOCAL / "v3/data/train" / r["file_name"]} for r in rf],
            "v4-yolo": training(photos)}


def crop_training(sources, digits, dry, readers):
    local_labels = index(digits, lambda row: row["image"])
    water_labels = index(dry["train"], lambda row: row["image"])
    v1 = training_labels(sources, "training/inputs/reader", "train.txt", local_labels, id_for)
    v2 = training_labels(sources, DRY_CROPS, "train.txt", water_labels, lambda row: row["archive_path"])
    historic = training_labels(sources, DIGITS, "rec_gt_train.txt", local_labels, id_for)
    electric_ids = {id_for(row) for row in digits if row["source"] in {"yuva-eb", "sipl"}}
    electric = {key: path for key, path in historic.items() if key in electric_ids}

    def crops(mapping):
        return [{"id": key, "path": path, "orientation": "exif"} for key, path in mapping.items()]

    # The older local driver used both full lists. The later tracked trainer only removed duplicates.
    v3 = crops(electric | v2)
    v4 = [{"id": row["id"], "path": LOCAL / row[view], "orientation": "exif"}
          for row in readers if row["split"] == "train" for view in ("tight", "wide") if view in row]
    return {"v1-paddle": crops(v1), "v2-paddle": crops(v2), "v3-parseq": v3,
            "v4-overall": v4, "v4-wide": v4}


def connections(sources, readers, dry):
    graph = defaultdict(set)

    def link(a, b):
        graph[a].add(b)
        graph[b].add(a)

    aliases = {row["id"]: row["archive_path"] for rows in dry.values() for row in rows}
    for file in ("pixel-evidence.jsonl", "matches.jsonl"):
        for row in jsonl(sources.input(f"v4/dryad-pairs/{file}")):
            for crop in [row["crop"], *(aliases.get(alias, alias) for alias in row.get("aliases", []))]:
                link(("photo", row["photo"]), ("crop", crop))
    for row in readers:
        if row.get("photo_id"):
            link(("photo", row["photo_id"]), ("crop", row["id"]))
    for row in jsonl(sources.input(f"{DIGITS}/manifest.jsonl")):
        if row["source"] != "dryad":
            link(("photo", row["source_key"]), ("crop", row["source_key"]))

    meters = defaultdict(set)
    for source in (BASE, MIXED, "prepared/localization", "prepared/localization-dryad"):
        for row in jsonl(sources.input(f"{source}/manifest.jsonl")):
            if row.get("meter_group"):
                meters[row["meter_group"]].add(id_for(row))
    decision_path = ROOT / REVIEW
    require(decision_path.is_file(), "Missing electricity overlap review decisions")
    review = read_json(sources.track(decision_path))
    require(review["audit_id"] == read_json(sources.input("prepared-clean/summary.json"))["audit_id"],
            "Electricity overlap review does not match cleaned inputs")
    overlap_actions = {"same_meter", "same_capture", "same_image"}
    reviewed = {row["case_id"] for row in review["decisions"] if row["action"] in overlap_actions}
    original_cases = decision_path.parent / "audit/review-cases.jsonl"
    groups = list(meters.values())
    if original_cases.is_file():
        cases = jsonl(sources.track(original_cases))
        require(reviewed <= {row["case_id"] for row in cases}, "Confirmed overlap cases are missing from original audit")
        groups.extend(set(row["source_keys"]) for row in cases if row["case_id"] in reviewed)
    else:
        exclusions = jsonl(sources.input("prepared-clean/exclusions.jsonl"))
        confirmed = [row for row in exclusions if row["reason"] == "confirmed_split_overlap"]
        require(confirmed or not reviewed, "Confirmed meter links are missing from cleaned export")
        groups.extend({row["source_key"], row["related_source_key"]} for row in confirmed)
    groups = sorted({tuple(sorted(group)) for group in groups})
    for i, group in enumerate(groups):
        for key in group:
            link(("photo", key), ("meter", str(i)))
    return graph, len(groups)


def reachable(graph, seeds):
    visited = set(seeds)
    queue = deque(seeds)
    while queue:
        for key in graph.get(queue.popleft(), ()):
            if key not in visited:
                visited.add(key)
                queue.append(key)
    return visited


def pixel_key(row, archives, stack):
    from PIL import Image, ImageOps

    if "archive" in row:
        path = LOCAL / row["archive"]
        if path not in archives:
            archives[path] = stack.enter_context(ZipFile(path))
        stream = archives[path].open(row["member"])
    else:
        stream = Path(row.get("path") or LOCAL / row["image"]).open("rb")
    with stream, Image.open(stream) as raw:
        oriented = ImageOps.exif_transpose(raw) if row["orientation"] == "exif" else raw
        pixels = oriented.convert("RGB")
        return pixels.size, sha256(pixels.tobytes()).digest()


def pixel_exposure(training, candidates, graph):
    hits = set()
    with ExitStack() as stack:
        archives = {}
        by_pixel = defaultdict(set)
        for node, row in candidates:
            by_pixel[pixel_key(row, archives, stack)].add(node)
        for nodes in by_pixel.values():
            if len(nodes) > 1:
                anchor, *aliases = sorted(nodes)
                graph[anchor].update(aliases)
                for alias in aliases:
                    graph[alias].add(anchor)
        processed = set()
        for row in training:
            if "archive" in row:
                locator = (row["archive"], row["member"])
            else:
                locator = normcase(abspath(row.get("path") or LOCAL / row["image"]))
            key = locator, row["orientation"]
            if key in processed:
                continue
            processed.add(key)
            hits.update(by_pixel.get(pixel_key(row, archives, stack), ()))
            if len(processed) % 2500 == 0:
                emit(stage="pixel_audit", images_checked=len(processed))
    return hits


def audit():
    sources = Sources()
    models = model_inputs(sources)

    def manifest(folder):
        return jsonl(sources.input(f"{folder}/manifest.jsonl"))

    base, mixed, digits = (manifest(folder) for folder in (BASE, MIXED, DIGITS))
    dry_photos = read_json(sources.input(f"{DRY_PHOTOS}/manifest.json"))
    dry_crops = read_json(sources.input(f"{DRY_CROPS}/manifest.json"))
    for name, path, config in (("detector", DETECTOR, V4 + "detector-inputs.json"),
                               ("reader", READER, V4 + "reader-20epoch/inputs.json")):
        expected = read_json(sources.input(config))["manifest_sha256"]
        require(sha(sources.input(path)) == expected, f"V4 {name} manifest differs from recorded training input")
    photos, readers = (jsonl(LOCAL / path) for path in (DETECTOR, READER))
    train_photos = photo_training(sources, base, mixed, dry_photos, photos)
    train_crops = crop_training(sources, digits, dry_crops, readers)
    graph, groups = connections(sources, readers, dry_crops)
    photo_ids = {r["id"] for rows in train_photos.values() for r in rows}
    crop_ids = {r["id"] for rows in train_crops.values() for r in rows}
    direct = {("photo", key) for key in photo_ids} | {("crop", key) for key in crop_ids}
    linked = reachable(graph, direct)
    valid_photos = [row for row in photos if row["split"] == "valid"]
    valid_crops = [row for row in readers if row["split"] == "valid"]
    photo_index = index(valid_photos, lambda row: row["id"])
    crop_index = index(valid_crops, lambda row: row["id"])
    pairs = {row["id"]: row["photo_id"] for row in valid_crops if row.get("photo_id") in photo_index}
    require(len(set(pairs.values())) == len(pairs), "Multiple labels for a verified validation photo")
    overlap_counts = {
        "mixed_yolo_photos": len(photo_index.keys() & {row["id"] for row in train_photos["mixed-yolo"]}),
        "v1_paddle_crops": len(crop_index.keys() & {row["id"] for row in train_crops["v1-paddle"]}),
    }
    emit(stage="metadata", validation_photos=len(valid_photos), validation_crops=len(valid_crops),
         verified_pairs=len(pairs), **overlap_counts)

    candidates = [(("photo", row["id"]), row) for row in valid_photos]
    candidates += [(("crop", row["id"]), {"path": LOCAL / row[view], "orientation": "exif"})
                   for row in valid_crops
                   for view in ("tight", "wide") if view in row]
    training = [r for model in train_photos.values() for r in model] + [r for model in train_crops.values() for r in model]
    pixel_hits = pixel_exposure(training, candidates, graph)
    excluded = reachable(graph, linked | pixel_hits)
    eligible_photos = [row for row in valid_photos if ("photo", row["id"]) not in excluded]
    eligible_crops = [row for row in valid_crops if ("crop", row["id"]) not in excluded]
    eligible_pairs = [{"reading_id": r["id"], "photo_id": pairs[r["id"]]} for r in eligible_crops
                      if r["id"] in pairs and ("photo", pairs[r["id"]]) not in excluded]
    require(eligible_photos and eligible_crops and eligible_pairs, "The shared validation cohort is empty")

    def reason(node):
        if node in direct:
            return "training_id"
        if node in linked:
            return "linked_to_training_or_reviewed_meter"
        if node in pixel_hits:
            return "same_pixels_as_training_image"
        return "linked_to_pixel_duplicate"

    exclusions = [{"kind": kind, "id": ident, "reason": reason((kind, ident))}
                  for kind, rows in (("photo", valid_photos), ("crop", valid_crops))
                  for row in rows if (ident := row["id"]) and (kind, ident) in excluded]
    return {"schema": 1, "split": "valid", "models": models, "fingerprints": sources.fingerprints,
            "photos": eligible_photos, "readings": eligible_crops, "pairs": eligible_pairs,
            "exclusions": exclusions, "known_overlaps": overlap_counts,
            "reviewed_meter_groups": groups,
            "counts_by_source": {"photos": Counter(row["source"] for row in eligible_photos),
                                 "readings": Counter(row["source"] for row in eligible_crops),
                                 "pairs": Counter(crop_index[row["reading_id"]]["source"] for row in eligible_pairs)},
            "limitations": ["Unidentified physical meters and unmatched Dryad photo–crop links remain possible.",
                            "The historical v3 reader has no frozen run manifest. Its full historical training lists are excluded.",
                            "The v1 and v2 training inputs were reconstructed from saved configs and materialized lists."]}
