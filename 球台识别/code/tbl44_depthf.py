#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：用「米制深度」反解焦距 —— 检查它能不能补上 f 不可辨识的那些场次。

## 原理

DepthAnything V2 的 **metric（Hypersim）** 版本直接输出米制深度 Z。于是
台面四角的 3D 坐标就是

    P_i = Z_i * [ (u_i-cx)/f, (v_i-cy)/f, 1 ]

Z 已知、像素坐标已知，只剩 f 一个未知量。而"四角必须构成 2.74×1.525 的矩形"
给出 4 条边的长度约束 → 一维搜索 f 即可。

这跟"矩形自标定"是**两条独立的证据**：
  · 矩形自标定用 4 个角的**图像位置**（透视汇聚），近正面视角退化；
  · 米制深度用**绝对距离**，视角再正也不退化。
两者一致 → f 可信；不一致 → 至少知道哪个场次不能信。

    python analysis/tbl44_depthf.py --case matches__002_7fa8c6:f000024 \
                                     --case matches__008_6f0887:f000016
"""
import argparse
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402
import tbl44_index as IDX    # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
DEPTH = os.path.join(OUT, "depth")


def quad_depth(depth, q, r=9):
    """四角周围 (2r+1)² 的中值深度。返回 (Z(4,), 每角可用点数)。"""
    H, W = depth.shape[:2]
    out = np.zeros(4)
    cnt = np.zeros(4, int)
    for i, (x, y) in enumerate(np.asarray(q, float)):
        x0, x1 = max(0, int(x) - r), min(W, int(x) + r + 1)
        y0, y1 = max(0, int(y) - r), min(H, int(y) + r + 1)
        blk = depth[y0:y1, x0:x1]
        blk = blk[np.isfinite(blk) & (blk > 0.05)]
        if blk.size:
            out[i] = float(np.median(blk))
            cnt[i] = blk.size
    return out, cnt


def points_from_depth(q, Z, f, cx, cy):
    """深度 + 像素 → 相机系 3D 点。"""
    q = np.asarray(q, float)
    return np.stack([(q[:, 0] - cx) / f * Z, (q[:, 1] - cy) / f * Z, Z], axis=1)


def rect_cost(P):
    """四角 3D 点离"2.74×1.525 矩形"有多远（相对误差）。"""
    s = np.array([np.linalg.norm(P[(i + 1) % 4] - P[i]) for i in range(4)])
    # 长边两条应 = 2.74，短边两条应 = 1.525（允许哪一对是长边）
    best = 9e9
    for long_pair in ((0, 2), (1, 3)):
        e = []
        for i in range(4):
            tgt = G.L_TABLE if i in long_pair else G.W_TABLE
            e.append((s[i] / tgt - 1.0) ** 2)
        best = min(best, float(np.mean(e)))
    return best, s


def solve_f(q, Z, W, H, lo=0.25, hi=4.0, n=400):
    cx, cy = W / 2.0, H / 2.0
    fs = np.linspace(lo * max(W, H), hi * max(W, H), n)
    costs = []
    for f in fs:
        P = points_from_depth(q, Z, f, cx, cy)
        c, _ = rect_cost(P)
        costs.append(c)
    costs = np.array(costs)
    i = int(np.argmin(costs))
    # 抛物线细化
    if 0 < i < n - 1:
        a, b, c = costs[i - 1], costs[i], costs[i + 1]
        den = a - 2 * b + c
        sub = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        fbest = float(fs[i] + sub * (fs[1] - fs[0]))
    else:
        fbest = float(fs[i])
    return fbest, float(costs[i]), fs, costs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", default=[],
                    help="场次:文件名（不含 _d.npy），可多次")
    ap.add_argument("--f_known", default="", help="已知 f 的对照，形如 场次=1754,场次2=1013")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    known = {}
    for kv in a.f_known.split(","):
        if "=" in kv:
            k, v = kv.split("=")
            known[k.strip()] = float(v)

    print("%-30s %9s %9s %10s %8s" % ("场次:帧", "深度中位", "反解 f", "f/长边", "矩形残差"))
    rows = []
    for case in a.case:
        sk, stem = case.split(":")
        dpath = os.path.join(DEPTH, stem + "_d.npy")
        if not os.path.exists(dpath):
            print("缺深度文件", dpath)
            continue
        depth = np.load(dpath).astype(np.float32)
        H, W = depth.shape[:2]
        q = np.asarray(idx[sk]["corners"], float) * np.array([W / idx[sk]["W"], H / idx[sk]["H"]])
        q = IDX.canon(q)
        Z, cnt = quad_depth(depth, q)
        if (cnt < 20).any():
            print("  四角有落在无效深度上的：", cnt.tolist())
        f, cost, fs, costs = solve_f(q, Z, W, H)
        print("%-30s %8.2fm %9.0f %10.3f %8.4f" % (case, float(np.median(Z)), f, f / max(W, H), cost))
        rows.append(dict(sk=sk, frame=stem, Z=Z.tolist(), f=f, f_norm=f / max(W, H), cost=cost))
        if sk in known:
            kf = known[sk]
            print("   └ 已知 f=%.0f，差 %+.1f%%" % (kf, (f / kf - 1) * 100))
    if rows:
        p = os.path.join(OUT, "diag", "depth_focal.json")
        json.dump(rows, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("->", p)


if __name__ == "__main__":
    main()
