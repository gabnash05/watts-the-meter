"""Combine Dryad matching evidence and export wider strips with their original labels."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[2] / ".local-data"
PAIRS = DATA / "v4/dryad-pairs"


def load_lines(name):
    with (PAIRS/name).open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def wider_strip(image, corners):
    # Work along the register's own reading axis, including rotated meters.
    left_top,right_top,right_bottom,left_bottom = np.float32(corners)
    top = right_top-left_top
    bottom = right_bottom-left_bottom
    tight = np.float32(corners)
    h,w = image.shape[:2]
    def inside(points):
        return bool(np.all(points>=0) and np.all(points[:,0]<w) and np.all(points[:,1]<h))
    if not inside(tight):
        return None
    wide=tight.copy()
    margins=[]
    for indices,directions in [([0,3],[-top,-bottom]),([1,2],[top,bottom])]:
        for fraction in (0.25,0.20,0.15,0.10,0.05,0.0):
            side = tight[indices]+np.array(directions)*fraction
            if inside(side):
                wide[indices]=side
                margins.append(fraction)
                break
    if sum(margins)<0.05:
        return None
    width=round(max(np.linalg.norm(wide[1]-wide[0]),np.linalg.norm(wide[2]-wide[3])))
    height=round(max(np.linalg.norm(wide[3]-wide[0]),np.linalg.norm(wide[2]-wide[1])))
    if width<2 or height<2:
        return None
    target=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    warp=cv2.getPerspectiveTransform(wide,target)
    return cv2.warpPerspective(image,warp,(width,height)),wide.tolist(),margins


def main():
    photos={r["photo_member"]:r for r in json.loads((DATA/"dryad-v2/detection-prepared/manifest.json").read_bytes())}
    crops={r["archive_path"]:r for r in json.loads((DATA/"dryad-v2/prepared/manifest.json").read_bytes())}
    replay=load_lines("pixel-evidence.jsonl")
    geometric=load_lines("matches.jsonl")
    blocked_photos={r["photo"] for r in replay if r["exclusions"]}
    blocked_crops={alias for r in replay if r["exclusions"] for alias in r["aliases"]}
    candidates={}
    for source,records in [("geometric",geometric),("pixel replay",replay)]:
        for row in records:
            photo,crop=photos[row["photo"]],crops[row["crop"]]
            if row["photo"] in blocked_photos or crop["id"] in blocked_crops:
                continue
            if ("six-digit" in photo["flags"])!=(crop["wheel_count"]==6):
                continue
            candidates[row["photo"],row["crop"]]=dict(row,method=source)
    photos_per_crop=Counter(c for p,c in candidates)
    crops_per_photo=Counter(p for p,c in candidates)
    records=[]
    skips=Counter()
    for (photo,crop),row in sorted(candidates.items()):
        if photos_per_crop[crop]!=1 or crops_per_photo[photo]!=1:
            skips["competing pairs"]+=1
            continue
        src=photos[photo]
        im=cv2.imread(str(DATA/"dryad-v2/detection-prepared"/src["image"]))
        result=wider_strip(im,row["corners"])
        if result is None:
            skips["no safe horizontal context"]+=1
            continue
        strip,corners,margins=result
        dest=Path("wider")/row["split"]/(src["id"].replace("/","_")+".png")
        (PAIRS/dest).parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(PAIRS/dest),strip):
            raise IOError(dest)
        records.append(dict(image=dest.as_posix(),photo=photo,reference_crop=crop,digits=row["digits"],
                            split=row["split"],source_corners=corners,added_width_per_side=margins,
                            evidence=row["method"]))
    temp=PAIRS/"wider-reader.jsonl.tmp"
    temp.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")
    temp.replace(PAIRS/"wider-reader.jsonl")
    print("Wider crops:",dict(Counter(r["split"] for r in records)),"skips:",dict(skips),flush=True)

if __name__=="__main__":
    main()
