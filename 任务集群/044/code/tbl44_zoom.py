#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：放大看「精配准到底对到哪条边上了」。

裁四个角各一块 120px 见方，放大 6 倍，把
  · 红 = 人标四角连成的边
  · 绿 = 精配准四角连成的边
  · 青点 = 精配准的采样点（应该压在白线内沿上）
  · 黄 + = 实际检出的边缘位置
叠上去，人眼一眼能看出对没对。

    python analysis/tbl44_zoom.py --session ball_trajectory__back
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G      # noqa: E402
import tbl44_exp1 as E      # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def zoom_tiles(img, gray, qh, qr, f, pad=70, scale=5, n_per_edge=28):
    H, W = gray.shape[:2]
    F = G.EdgeField(gray)
    # 采样点 + 检出边缘
    P3, eidx = G._samples3d(G.L_INNER, G.W_INNER, n_per_edge)
    pose = G.pose_from_quad(qr, f, W, H)
    K = G.K_of(f, W, H)
    if pose is not None:
        pr, _ = cv2.projectPoints(P3, pose["rvec"], pose["tvec"], K, None)
        pts2d = pr.reshape(-1, 2)
        qin = G.project_rect(pose, f, W, H, G.L_INNER, G.W_INNER)
        nrm = G._normals2d(qin, eidx)
        d, w, obs = F.resid(pts2d, nrm, search=5.0)
    else:
        pts2d, obs, w = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)

    tiles = []
    for ci, c in enumerate(qr):
        x0 = int(np.clip(c[0] - pad, 0, W - 1))
        x1 = int(np.clip(c[0] + pad, 1, W))
        y0 = int(np.clip(c[1] - pad, 0, H - 1))
        y1 = int(np.clip(c[1] + pad, 1, H))
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        crop = img[y0:y1, x0:x1].copy()
        def M(p):
            return ((np.asarray(p, float) - [x0, y0]) * scale).astype(np.int32)
        z = cv2.resize(crop, ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_NEAREST)
        cv2.polylines(z, [np.array([M(p) for p in qh])], True, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.polylines(z, [np.array([M(p) for p in qr])], True, (0, 255, 0), 2, cv2.LINE_AA)
        if len(pts2d):
            for p, ww_ in zip(obs, w):
                if ww_ > 0:
                    cv2.drawMarker(z, tuple(M(p)), (255, 255, 0), cv2.MARKER_CROSS, 9, 1)
        for p in qr:
            cv2.circle(z, tuple(M(p)), 4, (0, 255, 0), -1)
        cv2.putText(z, "corner %d" % ci, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(z)
    if not tiles:
        return None
    h = max(t.shape[0] for t in tiles)
    w = sum(t.shape[1] for t in tiles)
    sheet = np.full((h, w, 3), 20, np.uint8)
    x = 0
    for t in tiles:
        sheet[:t.shape[0], x:x + t.shape[1]] = t
        x += t.shape[1]
    return sheet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--scale", type=int, default=5)
    ap.add_argument("--pad", type=int, default=70)
    a = ap.parse_args()

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    v = idx[a.session]
    img = cv2.imread(v["bg"])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    qh = np.asarray(v["corners"], float)
    if (W, H) != (v["W"], v["H"]):
        qh = qh * np.array([W / v["W"], H / v["H"]])
    qr, info = E.run_one(gray, qh)
    if qr is None:
        print("精配准失败", info)
        return
    em, ex, ds = G.corner_err_px(qh, qr)
    print("%s  f=%.0f(%s) 人标→精修 均%.2f 最大%.2f px 残差%.2f 覆盖%.2f 白线%.2f"
          % (a.session, info["f"], info["fsrc"], em, ex,
             info["info"]["res_med"], info["info"]["ok_ratio"], info["ws"]))
    sheet = zoom_tiles(img, gray, qh, qr, info["f"], pad=a.pad, scale=a.scale)
    if sheet is None:
        print("无角落可裁")
        return
    p = os.path.join(OUT, "diag", "zoom_%s.jpg" % a.session.replace("/", "_"))
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("->", p, sheet.shape)


if __name__ == "__main__":
    main()
