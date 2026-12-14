"""Replay the published Dryad digit_seg.py warp and compare with labeled crops."""
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / ".local-data"
DATA = ROOT / "dryad-v2"
ARCHIVE = ROOT / "dryad/Word-Wheel_Water_Meter_Dataset.zip"
OUT = ROOT / "v4/dryad-pairs"
TARGET = np.float32([[0, 0], [199, 0], [199, 59], [0, 59]])
workers = local()
cv2.setNumThreads(1)


def rows(folder):
    return json.loads((DATA / folder / "manifest.json").read_bytes())


def signature(im):
    # Small color thumbnail for candidate retrieval only.
    return cv2.resize(im, (12, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def rendered(photo):
    if not hasattr(workers, "archive"):
        workers.archive = ZipFile(ARCHIVE)
    def read(key, mode):
        data = workers.archive.read(photo[key])
        return cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    im = read("photo_member", 1)
    mask = read("mask_member", 0)
    if im is None or mask is None or im.shape[:2] != mask.shape:
        return
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < 2:
            continue
        points = cv2.boxPoints(rect).astype(np.int32).astype(np.float32)
        if rect[1][0] >= rect[1][1]:
            points = np.roll(points, 1, axis=0)
        matrix = cv2.getPerspectiveTransform(points, TARGET)
        yield cv2.warpPerspective(im, matrix, (200, 60)), points


def main():
    photos, crops = rows("detection-prepared"), rows("prepared")
    crop_splits = {r["id"]:s for s,rs in rows("clean").items() for r in rs}
    photo_splits = {r["id"]:("valid" if s == "val" else s) for s,rs in rows("detection-clean").items() for r in rs}
    aliases = defaultdict(list)
    features, representatives = [], []
    for c in crops:
        im = cv2.imread(str(DATA/"prepared"/c["image"]))
        digest = hashlib.sha256(im.tobytes()).digest()
        if digest not in aliases:
            features.append(signature(im))
            representatives.append(c)
        aliases[digest].append(c)
    by_query = list(aliases.values())
    index = cv2.flann_Index(np.stack(features), dict(algorithm=1,trees=4))
    def find(photo):
        found = {}
        for strip, corners in rendered(photo):
            for view, points in ((strip,corners),(strip[::-1,::-1], np.roll(corners,2,axis=0))):
                ids, dists = index.knnSearch(signature(view)[None,:], 5, params=dict(checks=128))
                for i, distance in zip(ids[0],dists[0]):
                    if distance > 144*25:
                        continue
                    ref = cv2.imread(str(DATA/"prepared"/representatives[i]["image"]))
                    if ref.shape != view.shape:
                        continue
                    error = cv2.absdiff(view,ref)
                    gray = cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
                    if gray.std()<10:
                        continue
                    corr = [float(cv2.matchTemplate(gray[:,a:b],cv2.cvtColor(ref[:,a:b],cv2.COLOR_BGR2GRAY),
                                  cv2.TM_CCOEFF_NORMED)[0,0]) for a,b in ((0,67),(67,133),(133,200))]
                    # Require agreement in color and local structure throughout the strip.
                    if error.mean()<=4 and np.percentile(error,95)<=13 and min(corr)>=0.98:
                        found[int(i)] = dict(corners=points.tolist(), mean_abs_error=round(float(error.mean()),3),
                                             minimum_third_correlation=round(min(corr),5))
        return photo,found
    matches=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,(photo,found) in enumerate(pool.map(find,photos)):
            for query,evidence in found.items():
                matches.append((photo,query,evidence))
            if i%5000==0:
                print("Replayed",i,"photos;",len(matches),"pixel matches",flush=True)
    counts=Counter(q for _,q,_ in matches)
    parent_counts=Counter(photo["id"] for photo,_,_ in matches)
    output=[]
    for photo,q,evidence in matches:
        aliases=by_query[q]
        clean=[c for c in aliases if c["id"] in crop_splits]
        crop=(clean or aliases)[0]
        split=photo_splits.get(photo["id"])
        reasons=[]
        if counts[q]!=1 or parent_counts[photo["id"]]!=1: reasons.append("ambiguous correspondence")
        if len({c["digits"] for c in aliases})!=1: reasons.append("conflicting labels")
        if not clean or split is None: reasons.append("outside cleaned splits")
        if any(crop_splits[c["id"]]!=split for c in clean): reasons.append("split mismatch")
        if len(crop["digits"])!=crop["wheel_count"]: reasons.append("invalid reading width")
        if (crop["wheel_count"]==6)!=("six-digit" in photo["flags"]): reasons.append("wheel-count disagreement")
        output.append(dict(photo=photo["photo_member"],crop=crop["archive_path"],aliases=[c["id"] for c in aliases],
                           digits=crop["digits"],split=split,box=photo.get("box"),exclusions=reasons,**evidence))
    OUT.mkdir(parents=True,exist_ok=True)
    for filename, records in [("pixel-evidence.jsonl",output),("reader-pairs.jsonl",[r for r in output if not r["exclusions"]])]:
        temp=OUT/(filename+".tmp")
        temp.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")
        temp.replace(OUT/filename)
    summary=dict(photos=len(photos),crops=len(crops),distinct_crop_images=len(by_query),pixel_matches=len(matches),
                 eligible=dict(Counter(r["split"] for r in output if not r["exclusions"])),
                 exclusions=dict(Counter(reason for r in output for reason in r["exclusions"])))
    (OUT/"replay-summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary,flush=True)

if __name__=="__main__":
    main()
