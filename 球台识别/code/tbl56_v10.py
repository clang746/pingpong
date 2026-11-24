# -*- coding: utf-8 -*-
"""任务-056 第二步 · v10 两帧深挖：固定机位下为什么解出两套差 43% 的 f？

背景 ORB 对齐只有 0.5 px 位移 → 机位确实没动。那么差异只能来自：
  (a) 「观测线 ↔ 世界边」的指派不同（5 条候选里有网线，指派错会系统性改 f）；
  (b) 真的结构性退化（多组指派都能低残差拟合，f 各不相同）；
  (c) 组员画的线本身有系统偏差。

做法：对 v10 的两帧，枚举全部 5P4 = 120 种指派，每种做 7 参数线残差拟合，
列出「残差低」的若干组，看它们的 f / 高度差多少。

用法：
  /gemini/code/envs/zs10/bin/python tbl56_v10.py [--vid 10]
"""
import argparse
import itertools
import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl56_sigma import (EDGES_C, L, WDT, assign, cam_center, edges_obj,  # noqa: E402
                         resid, sigma_of, theta_056)

LBL = "/gemini/data-1/tbl50_human_all/labels.json"
IDENT = "/gemini/data-1/tbl50_human_all/ident.json"
CALIB = "/gemini/data-1/tbl56/calib_edge.json"


def fit(th0, segs, sel, cx, cy, f_scale):
    try:
        r = least_squares(resid, np.asarray(th0, float), args=(segs, sel, cx, cy),
                          method="trf", x_scale=[1, 1, 1, 1, 1, 1, f_scale],
                          max_nfev=300, xtol=1e-11, ftol=1e-11, gtol=1e-11)
    except Exception:
        return None
    th = r.x
    if not np.isfinite(th).all() or th[6] <= 1.0:
        return None
    C = cam_center(th)
    if C[2] <= 0.05:
        return None
    return float(np.median(np.abs(r.fun))), th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", type=int, default=10)
    a = ap.parse_args()

    lbl = {r["frame_id"]: r for r in json.load(open(LBL, encoding="utf-8"))}
    ident = json.load(open(IDENT, encoding="utf-8"))
    cal = json.load(open(CALIB, encoding="utf-8"))
    v1 = {}
    for c in cal["calibrated"]:
        W0 = c["orig_size"][0]
        sc = W0 / c["edge_size"][0]
        for fr in c["frames"]:
            if fr.get("tier") == "4线":
                v1[fr["frame_id"]] = (fr, sc)

    fids = sorted(k for k, v in ident.items()
                  if v.get("ok") and v.get("tier") == "4线"
                  and str(v["video_id"]) == str(a.vid))
    print("v%d 的 4 线帧：%s" % (a.vid, [f.split("_")[1] for f in fids]))

    EDGES = EDGES_C
    for fid in fids:
        r = lbl[fid]
        W, H = r["W"], r["H"]
        cx, cy = W / 2.0, H / 2.0
        segs = [np.asarray(s, float) for s in r["lines"][:4]]
        th0 = np.array(ident[fid]["theta"], float)
        print("\n" + "=" * 74)
        print("%s  n_lines=%d  W=%d H=%d   初值 f=%.1f  f/W=%.3f  h=%.3f"
              % (fid, len(segs), W, H, th0[6], th0[6] / W, cam_center(th0)[2]))
        # 每条观测线到 5 条候选边的距离
        from tbl56_sigma import seg_dist
        print("  观测线 → 候选世界边 的距离矩阵（px，0-3=四边, 4=中线/网）：")
        for i, s in enumerate(segs):
            ds = [seg_dist(s, E, th0, cx, cy) for E in EDGES]
            print("    线%d %s   %s   argmin=%d" % (
                i, np.round(s, 0).tolist(), " ".join("%6.2f" % d for d in ds), int(np.argmin(ds))))

        # 枚举 120 种指派，各拟合一次
        res = []
        for perm in itertools.permutations(range(5), 4):
            sel = [EDGES[k] for k in perm]
            o = fit(th0, segs, sel, cx, cy, max(th0[6], 1.0))
            if o is None:
                continue
            med, th = o
            res.append((med, perm, float(th[6]), float(cam_center(th)[2]),
                        sigma_of(th, segs, sel, cx, cy)))
        res.sort(key=lambda x: x[0])
        print("  120 种指派里可解的 %d 种；线残差最小的 8 组：" % len(res))
        print("     %-16s %7s %6s %7s %8s %8s" % ("perm", "线残差", "f", "f/W", "高度", "σ(f)%"))
        for med, perm, f, h, sg in res[:8]:
            print("     %-16s %6.2fpx %6.0f %7.3f %7.3f m %8.1f"
                  % (str(perm), med, f, f / W, h, sg["sigma_f_pct"] if sg else -1))
        good = [x for x in res if x[0] <= max(1.0, 2 * res[0][0])]
        if len(good) > 1:
            fs = [x[2] for x in good]
            print("  ★ 残差≤%.2fpx 的指派有 %d 种，f 范围 %.0f–%.0f（差 %.1f 倍）"
                  % (max(1.0, 2 * res[0][0]), len(good), min(fs), max(fs), max(fs) / min(fs)))


if __name__ == "__main__":
    main()
