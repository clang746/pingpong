# -*- coding: utf-8 -*-
"""任务-056 第二步：v2 的叠加图（AI 不看画面，只把四边投影画回去给核对页）。

颜色按 quality：绿=good、橙=ok、红=low（low 也画，方便用户看差在哪）。
角度按每帧自己的 obj_corners（both 帧是 v1 的 long01/y_sign 变体，ident_v2 帧是固定 OBJ4）。

用法：
  /gemini/code/envs/zs10/bin/python tbl56_overlay_v2.py
"""
import json
import os

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human_all"
C = "/gemini/data-1/tbl56"
OUT = os.path.join(C, "overlays_v2")
os.makedirs(OUT, exist_ok=True)

COL = {"good": (60, 200, 60), "ok": (40, 170, 250), "low": (60, 60, 230)}

cal = json.load(open(os.path.join(C, "calib_edge_v2.json"), encoding="utf-8"))
n, miss = 0, 0
for c in cal["calibrated"]:
    scale = c["orig_size"][0] / c["edge_size"][0]
    for fr in c["frames"]:
        im = cv2.imread(os.path.join(A, "frames", fr["frame_id"] + ".jpg"))
        if im is None:
            miss += 1
            continue
        f = fr["f_orig"] / scale
        cx = fr["cx_orig"] / scale
        cy = fr["cy_orig"] / scale
        R = np.array(fr["R_011"], float)
        t = np.array(fr["t_011"], float)
        obj = np.array(fr["obj_corners"], float)
        Xc = obj @ R.T + t
        z = np.clip(Xc[:, 2], 1e-6, None)
        pr = np.stack([f * Xc[:, 0] / z + cx, f * Xc[:, 1] / z + cy], axis=1)
        # 中线 = 两条短边中点相连（沿长边方向）
        e01 = float(np.linalg.norm(obj[1] - obj[0]))
        if abs(e01 - 2.74) < 0.05:            # 0->1 是长边 → 中线从 3-0 中点到 1-2 中点
            mid = np.array([(obj[0] + obj[3]) / 2.0, (obj[1] + obj[2]) / 2.0])
        else:                                  # 1->2 是长边
            mid = np.array([(obj[0] + obj[1]) / 2.0, (obj[2] + obj[3]) / 2.0])
        Xm = mid @ R.T + t
        zm = np.clip(Xm[:, 2], 1e-6, None)
        pm = np.stack([f * Xm[:, 0] / zm + cx, f * Xm[:, 1] / zm + cy], axis=1)

        color = COL.get(fr["quality"], (200, 200, 200))
        for i in range(4):
            cv2.line(im, tuple(np.round(pr[i]).astype(int)),
                     tuple(np.round(pr[(i + 1) % 4]).astype(int)), color, 2, cv2.LINE_AA)
        cv2.line(im, tuple(np.round(pm[0]).astype(int)), tuple(np.round(pm[1]).astype(int)),
                 (200, 160, 40), 1, cv2.LINE_AA)
        for p in pr:
            cv2.circle(im, tuple(np.round(p).astype(int)), 4, (0, 0, 255), -1)
        tag = "%s %s %s  σf %.1f%%  σc %.2fm  线残差 %.2fpx" % (
            fr["frame_id"], fr["method"], fr["quality"].upper(),
            fr["sigma_f_pct"] if fr["sigma_f_pct"] is not None else -1,
            fr["sigma_c_m"] if fr["sigma_c_m"] is not None else -1,
            fr["line_res_px"] if fr["line_res_px"] is not None else -1)
        cv2.putText(im, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, tag, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUT, fr["frame_id"] + ".jpg"), im,
                    [cv2.IMWRITE_JPEG_QUALITY, 86])
        n += 1
print("OVERLAY_V2_OK %d 张（缺帧图 %d）→ %s" % (n, miss, OUT))
