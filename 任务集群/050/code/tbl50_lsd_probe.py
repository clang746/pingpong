# -*- coding: utf-8 -*-
"""050：直接检白线（LSD），看能不能给球台四条边定线。

背景：终版四角由 minAreaRect（掩膜最小外接矩形）得到 —— 矩形在像平面上永远是矩形，
不可能表示透视台面（近大远小）。v8 实测：右上角比真值多 91px、右下角少 202px，
框的梯形方向是反的。这是四角误差 16% 的结构性原因。

白线是画面里最锐的亮脊，且独立于掩膜。本脚本只做取证：在粗定位附近检线段，
按「与粗四边形的某条边接近平行 + 距离近」筛选，把选中的线画出来。

用法 python tbl50_lsd_probe.py --vid 8 --fno 206 --out /tmp/lsd_v8.jpg
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
OUTW = 960


def read_frame(vid, fno):
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    W = OUTW
    H = int(round(H0 * W / W0 / 2.0)) * 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(fno) - 1, 0))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)


def seg_params(x1, y1, x2, y2):
    """线段 → (角度 0..180, 长度, 中点, 单位法向)"""
    dx, dy = x2 - x1, y2 - y1
    L = float(np.hypot(dx, dy))
    ang = float(np.degrees(np.arctan2(dy, dx)) % 180.0)
    nrm = (-dy / max(L, 1e-9), dx / max(L, 1e-9))
    return ang, L, ((x1 + x2) / 2.0, (y1 + y2) / 2.0), nrm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", required=True)
    ap.add_argument("--fno", type=int, required=True)
    ap.add_argument("--out", default="/tmp/lsd.jpg")
    ap.add_argument("--minlen", type=float, default=60)
    a = ap.parse_args()
    img = read_frame(a.vid, a.fno)
    if img is None:
        print("读帧失败")
        return
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(g)[0]
    segs = []
    if lines is not None:
        for l in lines[:, 0, :]:
            x1, y1, x2, y2 = [float(v) for v in l]
            ang, L, mid, nrm = seg_params(x1, y1, x2, y2)
            if L >= a.minlen:
                segs.append((x1, y1, x2, y2, ang, L, mid, nrm))
    print("线段总数 %d（>=%.0fpx 的 %d 条）" % (0 if lines is None else len(lines), a.minlen, len(segs)))
    # 按角度聚一下，看有没有四个方向的强线
    segs.sort(key=lambda s: -s[5])
    print("最长 20 条：角度 长度 中点")
    for s in segs[:20]:
        print("  %6.1f° %6.1f  (%.0f,%.0f)" % (s[4], s[5], s[6][0], s[6][1]))
    vis = img.copy()
    for s in segs:
        cv2.line(vis, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "v%s f%d  %d segs" % (a.vid, a.fno, len(segs)), (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(a.out, vis)
    print("写出", a.out)


if __name__ == "__main__":
    main()
