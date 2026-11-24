#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：用「消失点正交约束」定焦距 —— 不依赖标注、不依赖人体模型。

## 为什么要另找一路焦距

3D 还原必须知道焦距 f：同一个 2D 四边形，f 不同解出的台面姿态完全不同。
现成两路来源都有短板：
  · `table_detect.rect_aspect`（矩形自标定）：台面接近"正对"时退化，实测
    ball_trajectory__back 给出 f/W=0.765，而四角重投影残差高达 12 px；
  · 人体模型（GVHMR/FlowHMR）的 focal：只有 7 个视频有。

## 这一路的原理

球台的**长边方向**在 3D 里是水平的，**竖直方向**垂直于台面。两者正交。
两条长边在图像上交于消失点 V1；场地里的竖直边（门框/柜子边/桌腿/墙脚立边）
交于消失点 V3。正交约束在针孔模型下是：

    V1 · V3 = 0        （V 取齐次坐标，第三分量 1，主点假设在画面中心）

展开就是   v1x*v3x + v1y*v3y - f² = 0   →   ** f = sqrt(v1x*v3x + v1y*v3y) **

所以只要能稳地拿到 V1 和 V3，f 就出来了。V1 由台面两条长边求，V3 由场地
竖直边求——两条完全独立的图像证据。

    python analysis/tbl44_vanish.py --session ball_trajectory__back
    python analysis/tbl44_vanish.py --all --groups train,val
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


# ---------------------------------------------------------------- 直线与消失点

def lsd_segments(gray, min_len=40):
    det = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = det.detect(gray)
    segs = []
    if lines is None:
        return segs
    arr = lines[0] if isinstance(lines, tuple) else lines
    for l in arr:
        x1, y1, x2, y2 = l[0]
        L = float(np.hypot(x2 - x1, y2 - y1))
        if L < min_len:
            continue
        segs.append((x1, y1, x2, y2, L))
    return segs


def seg_dir(seg):
    x1, y1, x2, y2, _ = seg
    d = np.array([x2 - x1, y2 - y1], float)
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def line_from_seg(seg):
    """线段 → 齐次直线 l = p1 × p2。"""
    x1, y1, x2, y2, _ = seg
    p1 = np.array([x1, y1, 1.0])
    p2 = np.array([x2, y2, 1.0])
    return np.cross(p1, p2)


def vanish_point(lines, weights=None):
    """多条直线的最小二乘交点（齐次）。

    解 min Σ (l_i^T v)²，v 为齐次坐标，取 l^T l 的最小奇异向量。
    返回 (v(3,), 残差角中位°)。
    """
    if len(lines) < 2:
        return None, 999.0
    L = np.stack(lines)
    if weights is not None:
        L = L * np.asarray(weights, float)[:, None]
    # 归一化（避免远近线段权重失衡）
    L = L / np.maximum(np.linalg.norm(L[:, :2], axis=1, keepdims=True), 1e-9)
    _, _, Vt = np.linalg.svd(L)
    v = Vt[-1]
    if abs(v[2]) < 1e-12:
        return None, 999.0
    v = v / v[2]
    # 残差：每条直线到 v 的角偏差
    ang = []
    for l in L:
        n = l[:2] / max(np.linalg.norm(l[:2]), 1e-9)
        d = abs(n @ v[:2] + l[2])
        ang.append(float(np.degrees(np.arctan(d))))
    return v, float(np.median(ang))


def focal_from_orthogonal(v1, v3):
    """f² = v1x*v3x + v1y*v3y（主点在画面中心）。→ f 或 None。"""
    if v1 is None or v3 is None:
        return None
    s = float(v1[0] * v3[0] + v1[1] * v3[1])
    if s <= 0:
        return None
    return float(np.sqrt(s))


# ---------------------------------------------------------------- 从台面拿 V1

def table_long_vp(q, long01=None):
    """台面两条长边的消失点。q 为 4 个角（环序）。

    返回 (V1, 用的是哪一对边, 两线夹角°)。长边对由"哪对更长"或给定 long01 决定。
    """
    q = np.asarray(q, float).reshape(4, 2)
    best = None
    for pair in ((0, 1, 2, 3), (1, 2, 3, 0)):
        a, b, c, d = pair                  # 边长 ab, cd 视为一组对边
        lab = np.linalg.norm(q[b] - q[a])
        lcd = np.linalg.norm(q[d] - q[c])
        l1 = np.cross(np.array([*q[a], 1.0]), np.array([*q[b], 1.0]))
        l2 = np.cross(np.array([*q[c], 1.0]), np.array([*q[d], 1.0]))
        v, res = vanish_point([l1, l2])
        if v is None:
            continue
        cand = dict(v=v, pair=pair, mean_len=(lab + lcd) / 2, res=res)
        if best is None or cand["mean_len"] > best["mean_len"]:
            best = cand
    if best is None:
        return None, None, 999.0
    # 两条平行线本来就不交（vf 无穷远）时，v 的第三分量接近 0
    return best["v"], best["pair"], best["res"]


# ---------------------------------------------------------------- 主流程

def vertical_segments(segs, tol_deg=12.0):
    out = []
    for s in segs:
        d = seg_dir(s)
        ang = abs(np.degrees(np.arctan2(d[1], d[0])))     # 0=水平, 90=竖直
        dev = min(abs(ang - 90.0), abs(ang - 90.0))       # 偏离竖直
        if dev <= tol_deg:
            out.append(s)
    return out


def analyze_frame(img, gray, q, verbose=True):
    H, W = gray.shape[:2]
    segs = lsd_segments(gray, min_len=max(30, int(0.04 * max(W, H))))
    vs = vertical_segments(segs)
    v1, pair, r1 = table_long_vp(q)
    lines3 = [line_from_seg(s) for s in vs]
    weights = [s[4] for s in vs]
    v3, r3 = vanish_point(lines3, weights) if lines3 else (None, 999.0)
    f = focal_from_orthogonal(v1, v3)
    res = dict(W=W, H=H, n_seg=len(segs), n_vert=len(vs),
               v1=None if v1 is None else v1[:2].round(2).tolist(),
               v3=None if v3 is None else v3[:2].round(2).tolist(),
               vp_res_vert=r3, f=f)
    if verbose:
        print("  线段 %3d 条（竖直 %2d）  V1=%s  V3=%s  f=%s"
              % (len(segs), len(vs),
                 "None" if v1 is None else np.round(v1[:2], 1),
                 "None" if v3 is None else np.round(v3[:2], 1),
                 "None" if f is None else "%.0f (%.2f*max)  竖直VP残差%.3f°"
                 % (f, f / max(W, H), r3)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--groups", default="train,val")
    ap.add_argument("--frames", type=int, default=4)
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    if a.session:
        todo = [a.session]
    else:
        gs = set(a.groups.split(","))
        todo = [k for k, v in idx.items() if v.get("corners") and v.get("group") in gs]

    allres = {}
    for sk in sorted(todo):
        v = idx[sk]
        d = os.path.join(OUT, "data", G.dir_of(sk))
        files = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:a.frames]
        if not files:
            print("%-28s 无清晰帧" % sk)
            continue
        print("\n=== %s ===" % sk)
        per = []
        for p in files:
            img = G.imread_safe(p)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            H, W = gray.shape[:2]
            q = np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]])
            r = analyze_frame(img, gray, q)
            per.append(r)
        fs = [r["f"] for r in per if r["f"]]
        allres[sk] = dict(per=per, f_med=float(np.median(fs)) if fs else None,
                          f_spread=(float(np.percentile(fs, 84) - np.percentile(fs, 16))
                                    if len(fs) > 1 else None))
        if fs:
            print("  → f 中位 %.0f（各帧 %s）"
                  % (np.median(fs), [int(x) for x in fs]))
    json.dump(allres, open(os.path.join(OUT, "diag", "vanish.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
