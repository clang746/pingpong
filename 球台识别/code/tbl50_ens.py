# -*- coding: utf-8 -*-
"""集成实验：4 个独立模型对同一帧的预测，中位数投票能提多少？一致性能不能当"把握度"？

回答用户 11-20 的问题「堆参数规模/种类/额度能不能解决精度」——
这里量的是「种类」（多模型集成）与「额度」（训练量 N=0/10/20/30）的实际收益，
不需要再训练，用已有的 pred 就能算。

用法：
  /gemini/code/envs/zs10/bin/python tbl50_ens.py
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_lineeval import frame_err  # noqa: E402

D = "/gemini/data-1/tbl50_cv"
A = "/gemini/data-1/tbl50_human_all"
NS = (0, 10, 20, 30)


def align(q, ref):
    """把四边形 q 旋转到与 ref 最接近的角序（4 种起点）。"""
    q = np.asarray(q, float).reshape(4, 2)
    best = None
    for k in range(4):
        qq = np.roll(q, -k, axis=0)
        d = float(np.mean(np.linalg.norm(qq - ref, axis=1)))
        if best is None or d < best[0]:
            best = (d, qq)
    return best[1]


def main():
    labels = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    P = {}
    for N in NS:
        p = os.path.join(D, "pred_curve2_%d.json" % N)
        if not os.path.exists(p):
            continue
        P[N] = json.load(open(p, encoding="utf-8"))["frames"]
    ns = sorted(P)
    print("可用档位：", ns)

    # 只在 N=30 的留出集上比：它的训练集包含 N=0/10/20 的全部训练场次，
    # 所以这 90 帧对四个模型都是「没训过」的干净面。
    ev30 = set(r["frame_id"] for r in json.load(open(os.path.join(D, "eval_curve2_30.json"), encoding="utf-8")))
    common = set(P[ns[0]]) & ev30
    for N in ns:
        common &= set(P[N])
    common = sorted(common)
    print("共同帧：%d" % len(common))

    def area(q):
        q = np.asarray(q, float).reshape(4, 2)
        return abs(0.5 * ((q[:, 0] * np.roll(q[:, 1], -1)).sum()
                          - (np.roll(q[:, 0], -1) * q[:, 1]).sum()))

    rows = []
    for f in common:
        r = labels.get(f)
        if r is None or not r.get("lines"):
            continue
        qs = []
        ref = np.asarray(P[ns[0]][f], float).reshape(4, 2)
        for N in ns:
            qs.append(align(P[N][f], ref))
        stack = np.stack(qs)                       # (n_model, 4, 2)
        ens = np.median(stack, axis=0)             # 逐角点中位数
        pcts = {}
        for j, N in enumerate(ns):
            e = frame_err(qs[j], r["lines"])
            pcts[N] = e[0]
        e_ens = frame_err(ens, r["lines"])
        ar = [area(q) for q in qs]
        # 一致性：角点散布（各模型相对中位数的平均距离 / 长边）+ 面积比
        spread = float(np.mean(np.linalg.norm(stack - ens[None], axis=2)))
        side = float(np.max(np.linalg.norm(ens[1:] - ens[:-1], axis=1)))
        spread_pct = 100.0 * spread / max(side, 1e-6)
        rows.append(dict(frame_id=f, pct_ens=e_ens[0], pct_single=pcts,
                         area_ratio=max(ar) / max(min(ar), 1e-6),
                         spread_pct=spread_pct))

    def stat(vals):
        v = np.array([x for x in vals if x is not None])
        return "n=%3d 中位 %5.2f%% ≤3%% %3d ≤5%% %3d（%3.0f%%）均值 %6.2f%%" % (
            len(v), np.median(v), (v <= 3).sum(), (v <= 5).sum(),
            100.0 * (v <= 5).mean(), v.mean())

    print("\n=== 单模型 vs 集成（同一批 %d 帧）===" % len(rows))
    for N in ns:
        print("  N=%-3d %s" % (N, stat([r["pct_single"][N] for r in rows])))
    print("  集成   %s  ← 逐角点取中位数" % stat([r["pct_ens"] for r in rows]))

    print("\n=== 一致性当把握度（按面积比分组）===")
    for lo, hi, tag in ((1.0, 1.15, "面积比 ≤1.15（四模型几乎一样）"),
                        (1.15, 1.5, "1.15–1.5"),
                        (1.5, 1e9, ">1.5（明显选了不同的台）")):
        sub = [r for r in rows if lo < r["area_ratio"] <= hi]
        if sub:
            print("  %-32s %s" % (tag, stat([r["pct_ens"] for r in sub])))

    print("\n=== 一致性当把握度（按角点散布分组）===")
    sp = np.array([r["spread_pct"] for r in rows])
    for q1, q2, tag in ((0, 50, "散布最小的 50%"), (50, 80, "50–80%"), (80, 100, "最差的 20%")):
        lo, hi = np.percentile(sp, [q1, q2])
        sub = [r for r in rows if lo <= r["spread_pct"] <= hi]
        if sub:
            print("  %-14s（%.2f–%.2f%%） %s" % (tag, lo, hi, stat([r["pct_ens"] for r in sub])))

    out = os.path.join(D, "ens_report.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nENS_OK ->", out)


if __name__ == "__main__":
    main()
