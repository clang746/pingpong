# -*- coding: utf-8 -*-
"""取角器初值与带宽的探针：只回答「哪种 q0/band 在扁四边形上不失败」。"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl60_edgefit as EF  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"


def order_quad(pts):
    p = np.asarray(pts, float)
    c = p.mean(0)
    ang = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    p = p[np.argsort(ang)]
    s = p[:, 0] + p[:, 1]
    return np.roll(p, -int(np.argmin(s)), axis=0)


def approx4(mask):
    cnts = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    per = cv2.arcLength(hull, True)
    best = None
    for eps in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1):
        ap = cv2.approxPolyDP(hull, eps * per, True).reshape(-1, 2)
        if len(ap) == 4:
            d = float(np.linalg.norm(ap - np.roll(ap, 1, axis=0), axis=1).sum())
            if best is None or d > best[0]:
                best = (d, ap)
    return None if best is None else order_quad(best[1])


def q0s(mask, W, H):
    out = {}
    cnts = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)[0]
    cnt = max(cnts, key=cv2.contourArea)
    out["rect"] = order_quad(cv2.boxPoints(cv2.minAreaRect(cnt)))
    a4 = approx4(mask)
    if a4 is not None:
        out["approx4"] = a4
    x, y, w, h = cv2.boundingRect(cnt)
    out["bbox"] = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
    return out


def main():
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in
         json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    cases = [("1", 371), ("1", 50), ("16", 687), ("18", 806), ("18", 260),
             ("22", 335), ("53", 312), ("55", 723), ("61", 370)]
    for vid, k in cases:
        meta = M[vid]
        W = 960
        H = int(round(float(meta["H"]) * W / float(meta["W"]) / 2.0)) * 2
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
        ok, fr = cap.read()
        cap.release()
        if not ok:
            print("v%s f%d 读帧失败" % (vid, k))
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        p = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=6)[0]
        if p.masks is None or len(p.masks.data) == 0:
            print("v%s f%d 无掩膜" % (vid, k))
            continue
        arr = p.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in arr]
        m = cv2.resize(arr[int(np.argmax(areas))].astype(np.float32), (W, H),
                       interpolation=cv2.INTER_LINEAR)
        g = np.asarray(GT["v%04d_f%07d" % (int(vid), k)], float)
        print("== v%s f%d 实例 %d 面积 %d" % (vid, k, len(arr), int((m > 0.5).sum())))
        for name, q0 in q0s(m, W, H).items():
            L0 = max(float(np.linalg.norm(q0[(i + 1) % 4] - q0[i])) for i in range(4))
            Ls = min(float(np.linalg.norm(q0[(i + 1) % 4] - q0[i])) for i in range(4))
            for bname, band in (("0.14", 0.14), ("0.10", 0.10),
                                ("fit", 0.55 * Ls / max(L0, 1.0)),
                                ("0.06", 0.06)):
                q, info = EF.edgefit(m, q0, W, H, band0=band)
                if q is None:
                    print("   q0=%-7s band=%-5s 失败 %s" % (name, bname, info.get("why")))
                    continue
                e, ew = EF.quad_err(q, g)
                print("   q0=%-7s band=%-5s 成功 平均%5.2f%% 最差%6.2f%% nk=%s" % (
                    name, bname, e, ew, info.get("nk")))
        # 直接用 approx4、minAreaRect 的量
        a4 = approx4(m)
        if a4 is not None:
            e, ew = EF.quad_err(a4, g)
            print("   [直接 approx4]        平均%5.2f%% 最差%6.2f%%" % (e, ew))
        r0 = q0s(m, W, H)["rect"]
        e, ew = EF.quad_err(r0, g)
        print("   [直接 minAreaRect]    平均%5.2f%% 最差%6.2f%%" % (e, ew))


if __name__ == "__main__":
    main()
