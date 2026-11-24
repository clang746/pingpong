"""在 ks2 生成单段三种候选轨迹。40 点对照直接用原 060 发布器 --n 40。"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

import tbl61_compare_geometry as geometry


ROOT = Path("/gemini/data-1/tbl50_human")
SOURCE = Path("/gemini/data-1/videos")
ZOO = Path("/gemini/code/zoo/tbl50")
sys.path.append(str(ZOO))


def ordered(quad, reference):
    return min((np.roll(p, i, axis=0) for p in (quad, quad[::-1]) for i in range(4)),
               key=lambda p: np.linalg.norm(p-reference, axis=1).sum())


def edge_points(mask, quad, detector):
    scale = max(np.linalg.norm(quad-np.roll(quad, 1, axis=0), axis=1))
    train, check = [], []
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        d = b-a
        n = np.array([-d[1],d[0]]) / max(np.linalg.norm(d), 1e-6)
        fit, test = [], []
        for j, t in enumerate(np.linspace(.06,.94,24)):
            point = a+t*d
            delta = detector.cross_offset(mask, point, n, -.06*scale, .06*scale, step=.75)
            if delta is not None:
                (test if (j//2)%3==1 else fit).append(point + delta*n)
        train.append(fit)
        check.append(test)
    return train, check


def focal_estimate(q, w, h):
    p = np.column_stack((q-[w/2,h/2],np.ones(4)))
    edges = np.cross(p,np.roll(p,-1,axis=0))
    a,b = np.cross(edges[0],edges[2]),np.cross(edges[1],edges[3])
    if abs(a[2]*b[2]) < 1e-8:
        return None
    squared = -(a[:2] @ b[:2])/(a[2]*b[2])
    return float(np.sqrt(squared)) if (.45*w)**2 < squared < (4*w)**2 else None


def middle_observations(image, q):
    # 独立检测图像内的亮直段，避开近边区域。两种台面方向都留作检验。
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask,np.int32(q),255)
    inside = cv2.erode(mask,np.ones((11,11),np.uint8))
    ridge = cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,np.ones((9,9),np.uint8))
    edge = np.uint8((inside>0)&(ridge>20))*255
    span = np.linalg.norm(q-np.roll(q,1,axis=0),axis=1).max()
    raw = cv2.HoughLinesP(edge,1,np.pi/180,18,minLineLength=max(14,.22*span),maxLineGap=5)
    if raw is None:
        return []
    candidates = []
    for x,y,u,v in raw[:,0,:]:
        pts = np.linspace([x,y],[u,v],7)
        err = min(geometry.centerline_residual(q,i,pts) for i in (0,1))
        if err < .03*span:
            candidates.append((np.hypot(x-u,y-v),pts))
    if not candidates:
        return []
    return max(candidates,key=lambda it:it[0])[1].tolist()


def sample(cap, indices, old, meta, model, detector, publisher):
    w = 960
    h = int(round(meta["H"]*w/meta["W"]/2))*2
    anchors = {}
    for k in indices:
        q0 = old["frames"].get(str(k))
        if q0 is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, im = cap.read()
        if not ok:
            raise IOError(f"读不到源帧 {k}")
        im = cv2.resize(im, (w,h), interpolation=cv2.INTER_AREA)
        pred = model.predict(im,imgsz=960,conf=.10,verbose=False,device=0,max_det=3)[0]
        if pred.masks is None:
            continue
        masks = pred.masks.data.cpu().numpy()
        if not len(masks):
            continue
        m = cv2.resize(max(masks,key=lambda x:np.count_nonzero(x>.5)).astype(np.float32),(w,h))
        q, diag = detector.edgefit(m,np.asarray(q0,float),w,h)
        if q is None:
            continue
        ev = publisher.evidence((m>.5).astype('uint8'),q,h,w)
        train, check = edge_points(m,q,detector)
        accepted = ev["cover"] >= .80 and ev["spill"] <= .25
        anchors[k] = dict(q=q, train=train, check=check, accepted=accepted, inliers=diag["nk"],
                          f=focal_estimate(q,w,h), middle=middle_observations(im,q), size=(w,h))
    return anchors


def assign_geometry(anchors, intrinsics, middle):
    for k, a in anchors.items():
        a["reason"] = "no_independent_K"
        a["restored"] = None
        K = intrinsics.get(str(k))
        a["intrinsics"] = "independent_input" if K is not None else "unavailable"
        if K is None:
            # 焦距由本镜头其他自动观测独立估计。相邻前后估计有明显变焦时放弃。
            fs = [v["f"] for j,v in sorted(anchors.items(),key=lambda item:abs(item[0]-k))
                  if j!=k and v["accepted"] and min(v["inliers"])>=10 and v["f"] is not None][:5]
            if len(fs)>=3 and np.ptp(fs)<.18*np.median(fs):
                w,h=a["size"];f=float(np.median(fs))
                K=[[f,0,w/2],[0,f,h/2],[0,0,1]]
                a["intrinsics"]="other_frames_pinhole"
        if K is not None:
            K = np.asarray(K,float)
            if K.shape != (3,3) or not np.isfinite(K).all() or np.linalg.det(K) <= 0:
                raise ValueError(f"无效内参 {k}")
            q, why, _ = geometry.select_rectangle(a["q"],a["train"],a["check"],K)
            a["restored"], a["reason"] = q, why
            a["combined"], _, _ = geometry.select_rectangle(
                a["q"],a["train"],a["check"],K,middle=middle.get(str(k),a["middle"]))
        else:
            a["combined"] = None


def anchor_series(anchors, mode, ticks, fixed, reference):
    # start/end are source-frame indices. Fixed vs moving here reproduces
    # the original temporal baseline for the geometry-only comparison.
    obs = {}
    for k,a in anchors.items():
        if mode == "geometry":
            q = a["restored"]
            if q is None and a["reason"] == "no_independent_K" and a["accepted"]:
                q = a["q"]
        elif mode == "transport":
            q = a["q"] if a["accepted"] else None
        else:
            q = a["combined"]
            if q is None and a["accepted"]:
                q = a["q"]
        if q is not None:
            obs[k] = ordered(q, reference)
    if mode != "geometry" or not obs:
        return obs
    keys = sorted(obs)
    if fixed:
        q = np.median([obs[k] for k in keys],axis=0)
        return {k:q for k in ticks}
    pts = np.asarray([obs[k] for k in keys]).reshape(-1,8)
    out = np.column_stack([np.interp(ticks,keys,pts[:,j]) for j in range(8)])
    return dict(zip(ticks,out.reshape(-1,4,2)))


def track_shot(cap, ticks, obs, anchors, occlusion):
    if not obs:
        return {}
    grid = sorted(set(ticks)|set(obs))
    limits = sorted({grid[0],grid[-1]}|set(obs))
    result = {k:obs[k] for k in obs}
    for start, stop in zip(limits,limits[1:]):
        keys = [k for k in grid if start<=k<=stop]
        # Bound memory even on long unobserved sections. Retain only the
        # observable neighborhoods at each end when no anchor spans the gap.
        runs = [keys] if len(keys)<=240 else [keys[:120],keys[-120:]]
        for run in runs:
            left, right = obs.get(run[0]), obs.get(run[-1])
            if left is None and right is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,run[0])
            grays = []
            cursor = run[0]
            for k in run:
                while cursor < k:
                    if not cap.grab():
                        raise IOError(f"解码中断 {cursor}")
                    cursor += 1
                ok, image = cap.read()
                if not ok:
                    raise IOError(f"解码中断 {k}")
                cursor += 1
                h = round(image.shape[0]*480/image.shape[1]/2)*2
                grays.append(cv2.cvtColor(cv2.resize(image,(480,h)),cv2.COLOR_BGR2GRAY))
            sx = np.array([.5, h/(round(image.shape[0]*960/image.shape[1]/2)*2)])
            scaled_l = None if left is None else left*sx
            scaled_r = None if right is None else right*sx
            suspect = None
            if occlusion:
                suspect = []
                for k in run:
                    nearest = min((x for x in (run[0],run[-1]) if x in obs),key=lambda x:abs(k-x))
                    a = anchors[nearest]
                    idx = int(np.argmin(a["inliers"]))
                    q = a["q"]
                    ends = [idx,(idx+1)%4]
                    edge = np.asarray(a["check"][idx])
                    if len(edge)>=2 and max(a["inliers"])-min(a["inliers"])>=3:
                        bad = max(ends,key=lambda j:np.min(np.linalg.norm(edge-q[j],axis=1)))
                        suspect.append(int(np.argmin(np.linalg.norm(obs[nearest]-q[bad],axis=1))))
                    else:
                        suspect.append(None)
            qs = geometry.track_between_anchors(grays,scaled_l,scaled_r,suspect=suspect)
            for k,q in zip(run,qs):
                if q is not None:
                    result[k] = q/sx
    return result


def main():
    import fcntl
    import tbl60_edgefit as detector
    import tbl60_publish_tracks as publisher
    from ultralytics import YOLO
    import torch
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vid",required=True)
    p.add_argument("--out",type=Path,required=True,help="新版本运行目录，每段只写一次")
    p.add_argument("--calibration",type=Path,help="独立证据 JSON，各视频含 K、middle、shots；K 和中线按源帧号给出，像素宽 960")
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    target = a.out / ("v"+str(int(a.vid))+".json")
    if target.exists():
        raise FileExistsError(target)
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    meta = next(v for v in read(ROOT/"vid_meta.json") if str(v["video_id"])==a.vid)
    old = read(ROOT/"tracks_v2.json")[a.vid]
    fixed = read(ROOT/"stab_clean.json").get(a.vid,{}).get("still",False)
    aux = read(a.calibration).get(a.vid,{}) if a.calibration else {}
    cap = cv2.VideoCapture(str(SOURCE/("v"+a.vid+".mp4")))
    if not cap.isOpened():
        raise IOError(a.vid)
    n = old["n"]
    ticks = list(range(0,n,max(1,round(meta["fps"]/10))))
    indices = sorted(set(np.rint(np.linspace(0,n-1,20)).astype(int).tolist()))
    cuts = sorted(set([0,n]+[int(k) for k in aux.get("shots",[]) if 0<int(k)<n]))
    try:
        with open("/gemini/code/zoo/gpu_big.lock","a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            model = YOLO(detector.MODEL)
            try:
                anchors = sample(cap,indices,old,meta,model,detector,publisher)
            finally:
                del model
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        for start,end in zip(cuts,cuts[1:]):
            assign_geometry({k:v for k,v in anchors.items() if start<=k<end},aux.get("K",{}),aux.get("middle",{}))
        output = {}
        for mode in ("geometry","transport","combined"):
            tracks = {}
            for start,end in zip(cuts,cuts[1:]):
                obs = {k:v for k,v in anchors.items() if start<=k<end}
                tt = [k for k in ticks if start<=k<end]
                if not obs or not tt:
                    continue
                series = anchor_series(obs,mode,tt,fixed,next(iter(obs.values()))["q"])
                if mode != "geometry":
                    series = track_shot(cap,tt,series,obs,mode=="combined")
                tracks.update(series)
            output[mode] = dict(ok=True,n=n,frames={str(k):np.round(tracks[k],2).tolist() for k in ticks if k in tracks},
                                show={str(k):int(k in tracks) for k in ticks})
    finally:
        cap.release()
    payload = {"vid":a.vid,"planned":indices,"anchors":{k:[v["reason"],v["intrinsics"]] for k,v in anchors.items()},"models":output}
    with tempfile.NamedTemporaryFile(mode="w",dir=a.out,encoding="utf-8",delete=False) as f:
        tmp = Path(f.name)
        json.dump(payload,f,ensure_ascii=False)
    try:
        os.link(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
