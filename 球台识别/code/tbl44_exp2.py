#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044 实验 2：多帧精配准 —— 量「精配准自己有多稳」。

每场取 12-16 张清晰帧，各自从**同一份人标**出发做精配准，然后看两件事：

1. **帧间一致性**：同一场次不同帧算出来的四角，逐点标准差是多少？
   镜头没动的话，真实台面在所有帧里的位置完全一样；所以帧间抖动纯粹是算法噪声。
   → 这个数说明「精配准的可重复精度」。

2. **相对人标的位移**：精修后四角与人标的距离。如果和「人标→边缘」的有符号
   距离（edge_align）量级一致、方向一致，说明精配准在纠正人标的偏差；
   如果大到 10 px 以上，说明它锁到别的东西上了。

    python analysis/tbl44_exp2.py --all
    python analysis/tbl44_exp2.py --session ball_trajectory__back --dump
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
import tbl44_exp1 as E       # noqa: E402
import tbl44_frames as FR    # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def run_session(sk, idx, use="drop", dump=False, max_frames=16):
    v = idx[sk]
    d = os.path.join(OUT, "data", G.dir_of(sk))
    files = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:max_frames]
    if not files:
        print("%-30s 没有清晰帧（先跑 tbl44_frames.py --build）" % sk)
        return None
    qh = np.asarray(v["corners"], float)
    quads, rows = [], []
    for p in files:
        img = G.imread_safe(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape[:2]
        q = qh * np.array([W / v["W"], H / v["H"]])
        qr, info = E.run_one(gray, q, use=use)
        if qr is None:
            continue
        em, ex, _ = G.corner_err_px(q, qr)
        ds, align = FR.edge_align_score(gray, q)
        quads.append(qr)
        rows.append(dict(file=os.path.basename(p), dx=em, dx_max=ex,
                         res=info["info"]["res_med"], ok=info["info"]["ok_ratio"],
                         ws=info["ws"], f=info["f"], align=align,
                         align_edges=ds))
    if not quads:
        print("%-30s 全部失败" % sk)
        return None
    A = np.stack(quads)                     # (F,4,2)
    std = float(np.mean(np.std(A, axis=0)))  # 帧间逐点标准差（px）
    span = float(np.mean(np.percentile(A, 95, axis=0) - np.percentile(A, 5, axis=0)))
    med = np.median(A, axis=0)               # 帧间中位数 = 最终建议值
    em, ex, ds = G.corner_err_px(qh, med)
    L = v["quad"]["len"]
    print("%-28s %2d帧  帧间std %4.2f px  P5-95跨距 %4.2f  人标→中位 均%5.2f 最大%5.2f "
          "(%4.2f%%台长)  残差%.2f  对齐%.1f"
          % (sk, len(A), std, span, em, ex, em / max(v["W"], v["H"]) * 1920 / L * 100,
             float(np.median([r["res"] for r in rows])),
             float(np.median([r["align"] for r in rows]))))
    out = dict(sk=sk, group=v["group"], n=len(A), std=std, span=span,
               dx_mean=em, dx_max=ex, L=L, rows=rows, quad_median=med.tolist())
    if dump:
        # 把所有帧的精修结果画到第一帧上：绿=各帧，红=人标，黄=中位
        p0 = files[0]
        img = G.imread_safe(p0)
        H, W = img.shape[:2]
        cv2.polylines(img, [(qh * np.array([W / v["W"], H / v["H"]])).astype(np.int32)],
                      True, (0, 0, 255), 2, cv2.LINE_AA)
        for q in A:
            cv2.polylines(img, [q.astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.polylines(img, [med.astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
        for p in med:
            cv2.circle(img, tuple(np.int32(p)), 4, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, "%s  n=%d std=%.2fpx  d=%.2fpx" % (sk, len(A), std, em),
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        G.imwrite_safe(os.path.join(OUT, "diag", "exp2_%s.jpg" % G.dir_of(sk)), img, 92)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--groups", default="train,val")
    ap.add_argument("--use", default="drop", choices=["drop", "ridge", "grad"])
    ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    if a.session:
        todo = [a.session]
    else:
        gs = set(a.groups.split(","))
        todo = [k for k, v in idx.items() if v.get("corners") and v.get("group") in gs]
    res = []
    for sk in sorted(todo):
        r = run_session(sk, idx, use=a.use, dump=a.dump)
        if r:
            res.append(r)
    if res:
        print("\n汇总 %d 场：帧间 std 中位 %.2f px　人标→中位 中位 %.2f px　残差中位 %.2f"
              % (len(res), float(np.median([r["std"] for r in res])),
                 float(np.median([r["dx_mean"] for r in res])),
                 float(np.median([np.median([x["res"] for x in r["rows"]]) for r in res]))))
        json.dump(res, open(os.path.join(OUT, "diag", "exp2_summary.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
