# -*- coding: utf-8 -*-
"""任务-056：把标定的四边投影画回帧图（AI 不看画面，只生成叠加图给核对页）。"""
import json
import os

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human_all"
C = "/gemini/data-1/tbl56"
OUT = os.path.join(C, "overlays")
os.makedirs(OUT, exist_ok=True)

cal = json.load(open(os.path.join(C, "calib_edge.json"), encoding="utf-8"))
n = 0
for c in cal["calibrated"]:
    scale = c["orig_size"][0] / c["edge_size"][0]     # 原视频像素 / edge 像素
    for fr in c["frames"]:
        img_p = os.path.join(A, "frames", fr["frame_id"] + ".jpg")
        im = cv2.imread(img_p)
        if im is None:
            continue
        H, W = im.shape[:2]
        f = fr["f_orig"] / scale                       # edge 像素焦距
        cx = fr["cx_orig"] / scale
        cy = fr["cy_orig"] / scale
        R = np.array(fr["R_011"], float)
        t = np.array(fr["t_011"], float)
        L, WDT = 2.74, 1.525
        corners_obj = np.array([[0, 0, 0], [L, 0, 0], [L, WDT, 0], [0, WDT, 0]], float)
        Xc = corners_obj @ R.T + t
        z = np.clip(Xc[:, 2], 1e-6, None)
        pr = np.stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy], axis=1)
        # 中线（沿 x 方向的台面中线）
        mid_obj = np.array([[0, WDT / 2, 0], [L, WDT / 2, 0]], float)
        Xm = mid_obj @ R.T + t
        zm = np.clip(Xm[:, 2], 1e-6, None)
        pm = np.stack([f * Xm[:, 0] / zm + cx, f * Xm[:, 1] / zm + cy], axis=1)
        color = (60, 200, 60) if fr["tier"] == "4线" else (40, 120, 240)
        for i in range(4):
            a = tuple(np.round(pr[i]).astype(int))
            b = tuple(np.round(pr[(i + 1) % 4]).astype(int))
            cv2.line(im, a, b, color, 2, cv2.LINE_AA)
        cv2.line(im, tuple(np.round(pm[0]).astype(int)), tuple(np.round(pm[1]).astype(int)),
                 (200, 160, 40), 1, cv2.LINE_AA)
        for p in pr:
            cv2.circle(im, tuple(np.round(p).astype(int)), 4, (0, 0, 255), -1)
        tag = "%s %s err %.1fpx 线残差 %.1fpx 不确定度 %.2f%%" % (
            fr["frame_id"], fr["tier"], fr["err_corner_px"], fr["line_res_px"],
            fr["corner_unc_pct"] or -1)
        cv2.putText(im, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUT, fr["frame_id"] + ".jpg"), im,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        n += 1
print("OVERLAY_OK %d 张 → %s" % (n, OUT))
