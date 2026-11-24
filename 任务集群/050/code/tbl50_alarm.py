# -*- coding: utf-8 -*-
"""任务-050 续单：主台报警验证（A 无报警 / B 前后时刻 / C 多模型复核）。

背景（058 负责人核对件）：41 个共同留出帧里 4 个坏帧；按四模型角点分歧取最大的 9 帧，
四模型中位只有 1/9 过关，而同 9 帧用 N=30 单模型有 7/9 过关 —— **一刀切拒掉会误拦 7 个好结果**。
所以要比的是「同样自动放行比例下，谁漏放的坏帧更少」。

主模型 = curve40（训练 40 个场次），考试面 = 它的留出集（对 5 个模型都是留出）。
坏帧定义：frame_err(q, 组员线) > 5%（组员线端点到最近预测台边的距离中位 / 预测长边 × 100）。

用法：
  /gemini/code/envs/zs10/bin/python tbl50_alarm.py [--stage table|sweep]
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_lineeval import frame_err  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
D = "/gemini/data-1/tbl50_cv"
MAIN = 40
OTHERS = (0, 10, 20, 30)


def load(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path, encoding="utf-8")).get("frames", {})


def align(q, ref):
    q = np.asarray(q, float).reshape(4, 2)
    best = None
    for k in range(4):
        qq = np.roll(q, -k, axis=0)
        d = float(np.mean(np.linalg.norm(qq - ref, axis=1)))
        if best is None or d < best[0]:
            best = (d, qq)
    return best[1]


def area(q):
    q = np.asarray(q, float).reshape(4, 2)
    return abs(0.5 * ((q[:, 0] * np.roll(q[:, 1], -1)).sum()
                      - (np.roll(q[:, 0], -1) * q[:, 1]).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="table", choices=["table", "sweep"])
    ap.add_argument("--out", default=os.path.join(A, "alarm_frames.json"))
    a = ap.parse_args()

    labels = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    P = {N: load(os.path.join(A, "pred_al%d.json" % N)) for N in (MAIN,) + OTHERS}
    if P[MAIN] is None:
        print("主模型 pred_al%d.json 还没生成" % MAIN)
        return
    # 考试面：N=40 的留出帧（对 5 个模型都是留出）
    exam = {r["frame_id"] for r in json.load(open(os.path.join(D, "eval_curve2_%d.json" % MAIN), encoding="utf-8"))}
    fids = sorted(f for f in exam if f in P[MAIN])
    print("考试面：%d 帧（N=%d 留出集 ∩ 有预测）" % (len(fids), MAIN))

    rows = []
    for f in fids:
        r = labels.get(f)
        if r is None or not r.get("lines"):
            continue
        q = np.asarray(P[MAIN][f], float).reshape(4, 2)
        e, L, _ = frame_err(q, r["lines"])
        if e is None:
            continue
        rec = dict(frame_id=f, video_id=str(r.get("video_id")),
                   session=r.get("session_key"), frame_no=int(r.get("frame_no", 0)),
                   err=round(float(e), 2), bad=bool(e > 5.0),
                   side=L, per_model={})
        for N in OTHERS:
            if P[N] is None or f not in P[N]:
                continue
            qo = align(P[N][f], q)
            d_pct = 100.0 * float(np.mean(np.linalg.norm(qo - q, axis=1))) / max(L, 1e-6)
            ar = float(area(qo) / max(area(q), 1e-9))
            rec["per_model"][N] = dict(d_pct=round(d_pct, 2), area_ratio=round(ar, 3))
        rows.append(rec)

    nbad = sum(1 for r in rows if r["bad"])
    print("坏帧（>5%%）：%d/%d" % (nbad, len(rows)))
    print("\n%-20s %6s %7s  %s" % ("frame", "err%", "bad", "其他模型 角点距离%/面积比"))
    for r in sorted(rows, key=lambda x: -x["err"])[:12]:
        s = "  ".join("N%d %.1f%%/%.2f" % (N, v["d_pct"], v["area_ratio"])
                      for N, v in sorted(r["per_model"].items()))
        print("%-20s %6.2f %7s  %s" % (r["frame_id"], r["err"], "坏" if r["bad"] else "", s))

    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nALARM_TABLE_OK -> %s（%d 行）" % (a.out, len(rows)))


if __name__ == "__main__":
    main()
