# -*- coding: utf-8 -*-
"""050：验证用户 11-22 的约束「四角不应超出抠图像素」。

抠图掩膜已量过：边界离组员画线只差 1.09px（0.45% 台长），是准的。
若程序给的四角沿边滑移（v19 那种：边贴 0.8px、四角却差 19%），
四边形就盖不住整个掩膜，或者四角落在掩膜外。

数字判据（每条都可复算）：
  cover = 四边形∩掩膜 / 四边形面积     —— 框内有多少是真台面（应接近 1）
  spill = 掩膜在四边形外的比例          —— 台面有多少没被框住（应接近 0）
  corner_in = 四个角是否落在掩膜内      —— 滑移角可能出界

用法
  python tbl50_mask_cover.py --vids 19,9,74 --tracks /gemini/data-1/tbl50_human/tracks_v2.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_v2.json"))
    ap.add_argument("--vids", default="")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(D, "mask_cover.json"))
    a = ap.parse_args()
    T = json.load(open(a.tracks, encoding="utf-8"))
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    from ultralytics import YOLO
    model = YOLO(MODEL)
    res = {}
    for vid in sorted(T, key=int):
        if only and vid not in only:
            continue
        t = T[vid]
        n = int(t["n"])
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            continue
        W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        W = OUTW
        H = int(round(H0 * W / W0 / 2.0)) * 2
        rows = []
        for k in [int(x) for x in np.linspace(0, n - 1, a.n)]:
            q = t["frames"].get(str(k))
            if q is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            r = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
            if r.masks is None or len(r.masks.data) == 0:
                continue
            ms = r.masks.data.cpu().numpy()
            areas = [float((x > 0.5).sum()) for x in ms]
            mk = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                            interpolation=cv2.INTER_LINEAR)
            mb = (mk > 0.5).astype(np.uint8)
            q = np.asarray(q, float).reshape(4, 2)
            qb = np.round(q).astype(np.int32)
            qm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(qm, [qb], 1)
            qi = int((qm & mb).sum())
            qa = int(qm.sum())
            ma = int(mb.sum())
            cover = qi / max(qa, 1)
            spill = 1.0 - qi / max(ma, 1)
            # 四角是否在掩膜内（允许 4px 容差）
            near = cv2.dilate(mb, np.ones((9, 9), np.uint8)) > 0
            cin = [int(near[min(H - 1, max(0, y)), min(W - 1, max(0, x))]) for x, y in qb]
            rows.append(dict(k=k, cover=round(cover, 3), spill=round(spill, 3),
                             corners_in=cin, quad_area=qa, mask_area=ma))
        cap.release()
        if rows:
            res[vid] = rows
            cov = [x["cover"] for x in rows]
            spi = [x["spill"] for x in rows]
            cin = sum(x["corners_in"][i] for x in rows for i in range(4)) / (4.0 * len(rows))
            print("v%-3s 帧%d  cover 中位 %.3f  spill 中位 %.3f  四角在掩膜内 %.0f%%"
                  % (vid, len(rows), float(np.median(cov)), float(np.median(spi)), 100 * cin), flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
