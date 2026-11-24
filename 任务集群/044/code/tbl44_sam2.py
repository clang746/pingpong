# -*- coding: utf-8 -*-
"""任务-044 路线 I：SAM2 掩膜 + 多边形拟合 → 四角（快速验证版）。"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tbl44_geom as G      # noqa: E402
import tbl44_index as IDX   # noqa: E402
from tbl44_posegrid import load_grays   # noqa: E402
import tbl44_sam as S       # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
EPS = (0.006, 0.010, 0.015, 0.022, 0.032, 0.045, 0.065, 0.09)


def quad_poly(mk):
    """掩膜 → 凸包 → approxPolyDP 到 4 点（多个 eps，按 IoU 选）。"""
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    if peri < 40:
        return None
    best = None
    for eps in EPS:
        ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
        if len(ap) != 4 or not cv2.isContourConvex(ap.astype(np.int32)):
            continue
        m2 = np.zeros(mk.shape, np.uint8)
        cv2.fillConvexPoly(m2, ap.astype(np.int32), 1)
        inter = float((m2 & (mk > 0)).sum())
        union = float((m2 | (mk > 0)).sum())
        if union < 1:
            continue
        iou = inter / union
        if best is None or iou > best[0]:
            best = (iou, IDX.canon(ap.astype(float)))
    return best


def main():
    from ultralytics import SAM
    m = SAM(os.path.join(OUT, "weights", "sam2.1_b.pt"))
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    bb = {r["sk"]: r for r in json.load(open(os.path.join(OUT, "diag", "bbox.json"),
                                            encoding="utf-8")) if r.get("ok")}
    sks = sys.argv[1:] or sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %-7s %6s %8s %8s" % ("场次", "prompt", "IoU", "误差px", "误差%"))
    for sk in sks:
        if sk not in bb:
            continue
        gs = load_grays(sk, 1)
        if not gs:
            continue
        H, W = gs[0].shape
        bgr = cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR)
        b = [x * (W / bb[sk]["W"]) for x in bb[sk]["bbox"]]
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        ms = S.masks_from_sam(m, bgr, b)
        best = None
        for mk, tag in ms:
            r = quad_poly(mk)
            if r is None:
                continue
            iou, q = r
            em = G.corner_err_px(qt, q)[0]
            sc = iou - 0.5 * em / L
            if best is None or sc > best[0]:
                best = (sc, tag, iou, q, em, mk)
        if best is None:
            print("%-26s %s" % (sk, "失败"))
            rows.append(dict(sk=sk, ok=False, L=L))
            continue
        _, tag, iou, q, em, mk = best
        print("%-26s %-7s %6.3f %8.1f %8.2f" % (sk, tag, iou, em, em / L * 100))
        rows.append(dict(sk=sk, ok=True, L=L, W=W, H=H, prompt=tag, iou=float(iou),
                         err_px=float(em), err_rel=float(em / L),
                         quad=q.tolist(), quad_truth=qt.tolist()))
        od = os.path.join(OUT, "diag", "sam2")
        os.makedirs(od, exist_ok=True)
        im = bgr.copy()
        im[mk > 0] = (0.6 * im[mk > 0] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
        cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
        cv2.polylines(im, [q.astype(np.int32)], True, (0, 255, 255), 2)
        G.imwrite_safe(os.path.join(od, G.dir_of(sk) + ".jpg"), im, 92)
    json.dump(rows, open(os.path.join(OUT, "diag", "sam2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    oks = [r for r in rows if r.get("ok")]
    if oks:
        e = [r["err_rel"] for r in oks]
        print("\n成功 %d/%d，误差中位 %.2f%% 台长；≤5%% %d 个，≤2%% %d 个"
              % (len(oks), len(rows), float(np.median(e)) * 100,
                 sum(1 for x in e if x <= 0.05), sum(1 for x in e if x <= 0.02)))


if __name__ == "__main__":
    main()
