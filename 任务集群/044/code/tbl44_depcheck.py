#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：验证「米制深度能不能撑住球台的尺寸约束」。

思路：如果 DepthPro 的深度是准的，那么把台面区域（人标凸包内缩）的像素用
P = D * K^-1 * [u,v,1] 反投影成 3D 点云，这些点应该
  ① 落在一个平面上；
  ② 这个平面上点集的形状应该是 2.74 × 1.525 的矩形（误差 10% 以内）；
  ③ 平面法向应该接近"图像的上下方向"（相机 roll 不大）。

三条都成立 → 就可以**反过来**用"深度 + 矩形约束"去找台面，不需要训练检测器。

    python analysis/tbl44_depcheck.py --depth depth/f000024_dp.npy \
        --session matches__002_7fa8c6 --f 1623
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
import tbl44_geom as G       # noqa: E402
import tbl44_index as IDX    # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def fit_plane_ransac(P, thr=0.03, iters=600, seed=0):
    """点云 → 平面 (n(3,), d)，满足 n·x + d = 0，n 单位化。"""
    rng = np.random.RandomState(seed)
    N = len(P)
    best = (-1, None, None)
    for _ in range(iters):
        idx = rng.choice(N, 3, replace=False)
        p0, p1, p2 = P[idx]
        n = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n = n / ln
        d = -float(n @ p0)
        dist = np.abs(P @ n + d)
        inl = int((dist < thr).sum())
        if inl > best[0]:
            best = (inl, n, d)
    if best[1] is None:
        return None, None, np.zeros(N, bool)
    n, d = best[1], best[2]
    inl = np.abs(P @ n + d) < thr
    # 用内点做一次最小二乘精修
    if inl.sum() >= 3:
        Q = P[inl]
        c = Q.mean(0)
        u, s, vt = np.linalg.svd(Q - c)
        n = vt[-1]
        d = -float(n @ c)
        inl = np.abs(P @ n + d) < thr
    return n, d, inl


def plane_basis(n):
    """平面的一组正交基（e1,e2），用于把点降到 2D。"""
    a = np.array([1.0, 0, 0])
    if abs(float(n @ a)) > 0.9:
        a = np.array([0, 1.0, 0])
    e1 = a - (a @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def min_rect_2d(pts):
    """2D 点集的最小外接矩形 → (四角(4,2), 长, 宽)。"""
    rect = cv2.minAreaRect(pts.astype(np.float32))
    box = cv2.boxPoints(rect)
    w, h = rect[1]
    long_side, short_side = max(w, h), min(w, h)
    return box, float(long_side), float(short_side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--f", type=float, required=True)
    ap.add_argument("--inset", type=float, default=0.12)
    ap.add_argument("--sample", type=int, default=8000)
    a = ap.parse_args()

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    v = idx[a.session]
    D = np.load(a.depth).astype(np.float32)
    H, W = D.shape
    q = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
    cx, cy, f = W / 2.0, H / 2.0, a.f

    # 台面区域（往内缩，避开边缘的深度光晕）
    ctr = q.mean(0)
    inner = q + (ctr - q) * a.inset
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [inner.astype(np.int32)], 1)
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        print("掩膜太小")
        return
    if len(xs) > a.sample:
        sel = np.random.RandomState(0).choice(len(xs), a.sample, replace=False)
        xs, ys = xs[sel], ys[sel]
    Z = D[ys, xs]
    ok = np.isfinite(Z) & (Z > 0.2) & (Z < 30)
    xs, ys, Z = xs[ok], ys[ok], Z[ok]
    P = np.stack([(xs - cx) / f * Z, (ys - cy) / f * Z, Z], axis=1)

    n, d, inl = fit_plane_ransac(P)
    if n is None:
        print("拟合平面失败")
        return
    print("台面点云 %d 点，平面内点 %d（%.0f%%）" % (len(P), int(inl.sum()), inl.mean() * 100))
    # 法向统一朝"上"（相机系 y 向下，所以台面法向的 y 应该是负的）
    if n[1] > 0:
        n = -n
        d = -d
    print("  平面法向 n = (%.3f, %.3f, %.3f)   （期望 |nx|<0.3，ny<0，nz<0）" % tuple(n))
    print("  平面到相机原点距离 %.2f m" % abs(d))

    # 内点降到平面 2D → 最小外接矩形
    e1, e2 = plane_basis(n)
    Q = P[inl]
    uv = np.stack([Q @ e1, Q @ e2], axis=1)
    box, lo, sh = min_rect_2d(uv)
    # 只要凸包角点
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
    print("  平面内点凸包 %d 角" % len(hull))
    print("  最小外接矩形 长 %.3f m × 宽 %.3f m  长宽比 %.3f"
          % (lo, sh, lo / max(sh, 1e-6)))
    print("  目标 2.740 × 1.525（比 1.797）→ 长 %+.1f%%  宽 %+.1f%%  比 %+.1f%%"
          % ((lo / G.L_TABLE - 1) * 100, (sh / G.W_TABLE - 1) * 100,
             (lo / max(sh, 1e-6) / (G.L_TABLE / G.W_TABLE) - 1) * 100))

    # 深度本身的可信度：用平面拟合残差衡量
    res = np.abs(P[inl] @ n + d)
    print("  平面拟合残差 中位 %.1f mm，p90 %.1f mm"
          % (float(np.median(res)) * 1000, float(np.percentile(res, 90)) * 1000))


if __name__ == "__main__":
    main()
