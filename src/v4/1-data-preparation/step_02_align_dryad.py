"""Find further Dryad pairs using full-corpus retrieval and high-detail alignment."""
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import local
from zipfile import ZipFile

import cv2
import numpy as np

from step_01_replay_dryad import ARCHIVE, OUT, TARGET, rows

workers = local()
cv2.setNumThreads(1)


def read_archive(member, mode):
    if not hasattr(workers, "archive"):
        workers.archive = ZipFile(ARCHIVE)
    raw = workers.archive.read(member)
    return cv2.imdecode(np.frombuffer(raw, np.uint8), mode)


def descriptor(gray):
    small = cv2.resize(gray,(24,8),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= small.mean()
    return small / max(1e-6,np.linalg.norm(small))


def photo_views(photo):
    if photo.get("issue"):
        return []
    im=read_archive(photo["photo_member"],0)
    mask=read_archive(photo["mask_member"],0)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    points=cv2.boxPoints(cv2.minAreaRect(np.concatenate(contours)))
    if np.linalg.norm(points[1]-points[0])<np.linalg.norm(points[2]-points[1]):
        points=np.roll(points,-1,axis=0)
    l,t,r,b=photo["box"]
    axis=np.float32([[l,t],[r-1,t],[r-1,b-1],[l,b-1]])
    result=[]
    for quad in (points,axis):
        transform=cv2.getPerspectiveTransform(quad,TARGET)
        view=cv2.warpPerspective(im,transform,(200,60))
        result.append((descriptor(view),cv2.imencode(".png",view)[1],quad))
    return result


def align(ref, view):
    # Refine the register crop against the original reference at its published size.
    try:
        _,matrix=cv2.findTransformECC(ref,view,np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,1e-4))
    except cv2.error:
        return
    singular=np.linalg.svd(matrix[:,:2],compute_uv=False)
    if np.linalg.det(matrix[:,:2])<=0 or min(singular)<0.65 or max(singular)>1.5:
        return
    aligned=cv2.warpAffine(view,matrix,(200,60),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    mask=cv2.warpAffine(np.ones_like(view),matrix,(200,60),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    scores=[]
    for a,b in ((5,67),(67,133),(133,195)):
        select=mask[4:-4,a:b]>0
        if select.mean()<0.80:
            return
        x,y=ref[4:-4,a:b][select],aligned[4:-4,a:b][select]
        if min(x.std(),y.std())<10:
            return
        scores.append(float(np.corrcoef(x,y)[0,1]))
    if min(scores)>=0.96:
        return matrix,min(scores)


def main():
    photos,crops=rows("detection-prepared"),rows("prepared")
    features, images, quads, owners=[],[],[],[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,views in enumerate(pool.map(photo_views,photos)):
            for vector,encoded,quad in views:
                features.extend((vector,vector[::-1]))
                images.append(encoded)
                quads.append(quad)
                owners.append(i)
            if i%10000==0: print("Indexed",i,flush=True)
    index=cv2.flann_Index(np.stack(features),dict(algorithm=1,trees=4))
    del features
    crop_split={r["id"]:s for s,rs in rows("clean").items() for r in rs}
    photo_split={r["id"]:("valid" if s=="val" else s) for s,rs in rows("detection-clean").items() for r in rs}
    groups=defaultdict(list)
    # Keep the pixels and all aliases together when deduplicating queries.
    refs={}
    for row in crops:
        gray=read_archive(row["archive_path"],0)
        key=hashlib.sha256(gray.tobytes()).digest()
        groups[key].append(row)
        if key not in refs:refs[key]=gray
    def check(item):
        key,aliases=item
        ref=refs[key]
        query=descriptor(ref)
        ids,dists=index.knnSearch(query[None,:],12,params=dict(checks=128))
        found={}
        for j,dist in zip(ids[0],dists[0]):
            # Unit-vector squared distance of 0.8 corresponds to correlation of 0.6.
            if dist>0.8:
                continue
            k=j//2
            owner=owners[k]
            if owner in found: continue
            view=cv2.imdecode(images[k],0)
            quad=quads[k]
            if j%2:
                view=cv2.rotate(view,cv2.ROTATE_180)
                quad=np.roll(quad,2,axis=0)
            result=align(ref,view)
            if result:
                affine,score=result
                mapped=cv2.transform(TARGET[None,:,:],affine)
                corners=cv2.perspectiveTransform(mapped,cv2.getPerspectiveTransform(TARGET,quad))[0]
                found[owner]=(corners,score)
        return aliases,found
    matches=[]
    excluded=Counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(aliases,found) in enumerate(pool.map(check,groups.items())):
            if i%2000==0:print("Checked",i,"distinct crops;",len(matches),"eligible proposals",flush=True)
            if len(found)!=1:
                excluded["unresolved_or_multiple"]+=len(aliases)
                continue
            owner,(corners,score)=next(iter(found.items()))
            photo=photos[owner]
            clean=[c for c in aliases if c["id"] in crop_split]
            if not clean or len({c["digits"] for c in aliases})!=1:
                excluded["unclean_or_conflicting"]+=len(aliases)
                continue
            crop=clean[0]
            split=photo_split.get(photo["id"])
            if not split or any(crop_split[c["id"]]!=split for c in clean):
                excluded["incompatible_splits"]+=len(aliases)
                continue
            matches.append(dict(photo=photo["photo_member"],crop=crop["archive_path"],digits=crop["digits"],
                                split=split,box=photo["box"],corners=corners.tolist(),minimum_third_correlation=score))
    counts=Counter(r["photo"] for r in matches)
    eligible=[r for r in matches if counts[r["photo"]]==1]
    OUT.mkdir(parents=True,exist_ok=True)
    temp=OUT/"matches.jsonl.tmp"
    temp.write_text("".join(json.dumps(r)+"\n" for r in eligible),encoding="utf8")
    temp.replace(OUT/"matches.jsonl")
    print("Aligned matches",dict(Counter(r["split"] for r in eligible)),"excluded",excluded,flush=True)


if __name__=="__main__":
    main()
