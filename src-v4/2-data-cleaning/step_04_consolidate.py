"""Build consolidated detector and recognizer manifests without running training."""
import ast
import csv
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageChops

LOCAL = Path(__file__).resolve().parents[2] / ".local-data"
PREPARED = LOCAL / "prepared-clean"
DRYAD = LOCAL / "dryad-v2"
PAIRS = LOCAL / "v4/dryad-pairs"
OUT = LOCAL / "v4/consolidated"
SPLITS = ("train", "valid", "test")


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def load(path):
    return json.loads(path.read_bytes())


def local_path(path):
    return path.resolve().relative_to(LOCAL).as_posix()


def russian_rows():
    table = LOCAL / "v4/photo-audit/russian-registers.csv"
    with table.open(encoding="utf-8-sig", newline="") as stream:
        annotations = {r["photo_name"]: r for r in csv.DictReader(stream)}
    archive = LOCAL / "\u0441\u0447\u0435\u0442\u0447\u0438\u043a\u0438.zip"
    result = []
    checks = Counter()
    with ZipFile(archive) as source:
        for member in source.namelist():
            name = Path(member).name
            if not name.lower().endswith(".jpg"):
                continue
            row = annotations[name]
            image_id, whole, fraction = re.fullmatch(r"id_(\d+)_value_(\d+)_(\d+)\.jpg", name).groups()
            filename_value = whole + "." + fraction
            published_value = row["value"]
            error = abs(Decimal(filename_value) - Decimal(published_value))
            agreement = "exact" if error == 0 else "rounding" if error <= Decimal("0.00000001") else "different"
            checks[agreement] += 1
            info = source.getinfo(member)
            with source.open(info) as stream, Image.open(stream) as raw:
                w, h = raw.size
                if raw.getexif().get(274, 1) in {5, 6, 7, 8}:
                    w, h = h, w
            shape = ast.literal_eval(row["location"])
            vertices = [(p["x"], p["y"]) for p in shape["data"]]
            assert shape["type"] == "polygon" and len(vertices) >= 3
            assert all(0 <= p <= 1 for xy in vertices for p in xy)
            box = [math.floor(min(x for x, _ in vertices)*w), math.floor(min(y for _, y in vertices)*h),
                   math.ceil(max(x for x, _ in vertices)*w), math.ceil(max(y for _, y in vertices)*h)]
            assert 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
            fingerprint = f"{info.CRC:08x}:{info.file_size}"
            result.append(dict(id="russian/" + image_id, archive=local_path(archive), member=member,
                               source="russian", utility="water", size=[w,h], box=box, polygon=vertices,
                               filename_value=filename_value, published_value=published_value,
                               numeric_agreement=agreement, encoded_fingerprint=fingerprint, orientation="exif"))
    assert len(result) == len(annotations) == len({r["member"] for r in result})
    # Keep matching encoded files together and retain one row per photo.
    groups = defaultdict(list)
    for row in result:
        groups[row["encoded_fingerprint"]].append(row)
    first = [min(group, key=lambda row: row["id"]) for _,group in sorted(groups.items())]
    assert len({r["id"] for r in first}) == len(first)
    train_end = len(first)*8//10
    valid_end = len(first)*9//10
    for i,row in enumerate(first):
        row["split"] = "train" if i < train_end else "valid" if i < valid_end else "test"
    return first, dict(checks), len(result)-len(first)


def electricity_box(box):
    x,y,w,h = box
    return [math.floor(x),math.floor(y),math.ceil(x+w),math.ceil(y+h)]


def split_counts(rows):
    counts = Counter((row["source"], row["split"]) for row in rows)
    return {source: {split: counts[source, split] for split in SPLITS}
            for source in sorted({source for source, _ in counts})}


def main():
    loc = PREPARED / "localization"
    elec_photos = {row["source_key"]:row for row in json_lines(loc/"manifest.jsonl")}
    by_image = {row["image"]:row for row in elec_photos.values()}
    detect = []
    for split in SPLITS:
        coco = load(loc/split/"_annotations.coco.json")
        boxes = defaultdict(list)
        for annotation in coco["annotations"]:
            boxes[annotation["image_id"]].append(electricity_box(annotation["bbox"]))
        for photo in coco["images"]:
            relative = f"{split}/{photo['file_name']}"
            original = by_image[relative]
            detect.append(dict(id=original["source_key"], image=local_path(loc/relative),
                               source=original["source"], utility="electricity", split=split,
                               size=[photo["width"], photo["height"]], orientation="stored", boxes=boxes[photo["id"]]))
    dryad_det = {r["photo_member"]: (split, r) for group,rows in load(DRYAD/"detection-clean/manifest.json").items()
                 for split in [("valid" if group=="val" else group)] for r in rows}
    dryad_read = {r["archive_path"]: (split, r) for split,rows in load(DRYAD/"clean/manifest.json").items() for r in rows}
    # Quarantine known conflicts across stages to protect the held-out split.
    blocked_photos, blocked_crops = set(), set()
    aliases = {r["id"]:r["archive_path"] for _,r in dryad_read.values()}
    for key in ("pixel-evidence.jsonl", "matches.jsonl"):
        for r in json_lines(PAIRS/key):
            photo = r["photo"]
            if photo not in dryad_det:
                continue
            detector_split = dryad_det[photo][0]
            for crop in {r["crop"], *(aliases[a] for a in r.get("aliases", []) if a in aliases)}:
                if crop not in dryad_read:
                    continue
                reader_split = dryad_read[crop][0]
                if detector_split == "train" and reader_split != "train":
                    blocked_photos.add(photo)
                if reader_split == "train" and detector_split != "train":
                    blocked_crops.add(crop)
    for member,(split,row) in dryad_det.items():
        if member not in blocked_photos:
            detect.append(dict(id=member,image=local_path(DRYAD/"detection-clean"/row["image"]),
                               source="dryad",utility="water",split=split,size=[row["width"], row["height"]], orientation="stored", boxes=[row["box"]]))
    rus, numeric_checks, russian_duplicates = russian_rows()
    for item in rus:
        detect.append({key: item[key] for key in ("id", "archive", "member", "source", "utility", "split",
                                                   "size", "polygon", "orientation")} | {"boxes": [item["box"]]})
    widths = {r["reference_crop"]:r for r in json_lines(PAIRS/"wider-reader.jsonl")}
    reader = []
    for member,(split,row) in dryad_read.items():
        if member in blocked_crops:
            continue
        wide = widths.get(member)
        if wide:
            assert wide["split"] == split and wide["digits"] == row["digits"]
        reader.append(dict(id=member, source="dryad", utility="water", split=split, digits=row["digits"], display_type="rolling",
                           tight=local_path(DRYAD/"clean"/row["image"]),
                           **({"wide": local_path(PAIRS / wide["image"]), "photo_id": wide["photo"],
                               "wide_added_width_per_side": wide["added_width_per_side"],
                               "wide_evidence": wide["evidence"]} if wide else {})))
    electricity_without_wide = Counter()
    read_dir = PREPARED/"reading-digits"
    for row in json_lines(read_dir/"manifest.jsonl"):
        if row["source"] not in {"yuva-eb","sipl"}:
            continue
        photo_record = elec_photos[row["source_key"]]
        assert row["split"] == photo_record["split"]
        original = loc/photo_record["image"]
        tight = read_dir/row["image"]
        entry = dict(id=row["source_key"],source=row["source"],utility="electricity",split=row["split"],
                     digits=row["digits"], display_type=row["display_type"], photo_id=row["source_key"],
                     tight=local_path(tight), photo=local_path(original))
        with Image.open(original) as im, Image.open(tight) as ref:
            image = im.convert("RGB")
            bounds = electricity_box(row["crop_bbox_xywh"])
            actual = image.crop(bounds)
            match = actual.size==ref.size and ImageChops.difference(actual,ref.convert("RGB")).getbbox() is None
            l,t,r,b = bounds
            margin = max(1,round((r-l)*.25))
            wide = [max(0,l-margin),t,min(image.width,r+margin),b]
            if match and wide != bounds and t >= 0 and b <= image.height and l >= 0 and r <= image.width:
                dest = OUT/"electricity-wide"/Path(row["image"])
                dest.parent.mkdir(parents=True,exist_ok=True)
                image.crop(wide).save(dest)
                entry.update(wide=local_path(dest), wide_box=wide, wide_evidence="verified original pixels",
                             wide_added_width_per_side=[(l - wide[0]) / (r - l), (wide[2] - r) / (r - l)])
            else:
                electricity_without_wide[row["source"]]+=1
        reader.append(entry)
    OUT.mkdir(parents=True,exist_ok=True)
    for name,records in (("detector.jsonl",detect),("reader.jsonl",reader),("russian-numeric-audit.jsonl",rus)):
        assert len(records)==len({r["id"] for r in records})
        temporary = OUT / (name + ".tmp")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        temporary.replace(OUT / name)
    summary = dict(detector=split_counts(detect),reader_labeled_examples=split_counts(reader),
                   reader_wider_views=split_counts([r for r in reader if "wide" in r]),
                   russian_numeric_checks=numeric_checks,russian_exact_duplicates=russian_duplicates,
                   dryad_training_quarantined={"detector":len(blocked_photos),"reader":len(blocked_crops)},
                   electricity_without_wide=dict(electricity_without_wide),
                   reader_views=split_counts(reader + [row for row in reader if "wide" in row]))
    (OUT/"counts.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
