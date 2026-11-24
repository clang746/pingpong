#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 5 步第 4 小点：前后帧跳动（平台骨架 npz 版，balanced 同门）。

平台 npz（`/gemini/data-1/pose/v<vid>_persons.npz`）是**每 4 帧采样一次**
（帧号 0,4,8,…），所以：
  - 难画面帧不一定是采样点 → 取最近的采样点当中心，记下「差了几帧」；
  - 前后各取 4 帧（采样间隔），不是任务单写的 2 帧 —— 这一点在结果里写明。

跳动 = 中心帧的 12 关节离这 3 帧中位位置的 L2 距离中位，按躯干长归一。

另有一个 rtmlib 版 `judge34_temporal.py`（能算 performance / wholebody，
但 CPU 约 1 分钟/帧、GPU 也不见快，实测跑不完 83 帧）—— 这个文件是它的
可跑替代版，代价是只覆盖 balanced 一路。

命令（服务器）：
    python judge34_jitter_pose.py
"""

import collections
import csv
import json
import os

import numpy as np

CSV = "/gemini/code/zoo/judge34/code/挑中的画面.csv"
POSE = "/gemini/data-1/pose"
OUT = "/gemini/code/zoo/judge34/out/seq_jitter_balanced.csv"
STEP = 4
J12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
THR = 0.3


def torso(kp, sc):
    if min(sc[5], sc[6], sc[11], sc[12]) < THR:
        return None
    s = (kp[5] + kp[6]) / 2.0
    h = (kp[11] + kp[12]) / 2.0
    L = float(np.hypot(*(s - h)))
    if L < 5:
        return None
    return (s + h) / 2.0, L


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    cache = {}
    out = []
    for r in rows:
        vid = str(r["video_id"])
        f0 = int(r["frame"])
        p = os.path.join(POSE, "v%s_persons.npz" % vid)
        if not os.path.isfile(p):
            out.append(dict(category=r["category"], video_id=vid, frame=f0, center="",
                            offset="", jitter="", n_frames=0, note="没有 pose npz"))
            continue
        if vid not in cache:
            d = np.load(p)
            rec = {}
            for t in [int(x) for x in d["ids"]]:
                for j, f in enumerate(d["fr_%d" % t]):
                    rec[int(f)] = (np.asarray(d["kp_%d" % t][j], float),
                                   np.asarray(d["sc_%d" % t][j], float))
            cache[vid] = rec
        rec = cache[vid]
        if not rec:
            out.append(dict(category=r["category"], video_id=vid, frame=f0, center="",
                            offset="", jitter="", n_frames=0, note="npz 里没有轨迹"))
            continue
        cand = min(rec.keys(), key=lambda f: abs(f - f0))
        off = cand - f0
        if abs(off) > STEP:
            out.append(dict(category=r["category"], video_id=vid, frame=f0, center="",
                            offset="", jitter="", n_frames=0,
                            note="最近采样帧差 %d 帧，太远" % abs(off)))
            continue
        seq, idx0, L = [], None, None
        for f in (cand - STEP, cand, cand + STEP):
            if f not in rec:
                continue
            k, s = rec[f]
            t = torso(k, s)
            if t is None:
                continue
            if f == cand:
                idx0 = len(seq)
                L = t[1]
            seq.append(k[J12])
        if len(seq) < 3 or idx0 is None or not L:
            out.append(dict(category=r["category"], video_id=vid, frame=f0, center=cand,
                            offset=off, jitter="", n_frames=len(seq),
                            note="可用帧不足 3"))
            continue
        arr = np.stack(seq, 0)
        med = np.median(arr, 0)
        d = np.linalg.norm(arr[idx0] - med, axis=1)
        out.append(dict(category=r["category"], video_id=vid, frame=f0, center=cand,
                        offset=off, jitter="%.4f" % (float(np.median(d)) / L),
                        n_frames=len(seq), note=""))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "frame", "center",
                                          "offset", "jitter", "n_frames", "note"])
        w.writeheader()
        w.writerows(out)

    byc = collections.defaultdict(list)
    for r in out:
        if r["jitter"]:
            byc[r["category"]].append(float(r["jitter"]))
    allv = [x for v in byc.values() for x in v]
    offs = [abs(int(r["offset"])) for r in out if r["offset"] != ""]
    print(json.dumps({"rows": len(out), "with_jitter": len(allv),
                      "median_by_class": {k: round(float(np.median(v)), 4)
                                          for k, v in sorted(byc.items())},
                      "overall_median": round(float(np.median(allv)), 4) if allv else None,
                      "offset_median": round(float(np.median(offs)), 2) if offs else None,
                      "notes": dict(collections.Counter(
                          r["note"] for r in out if r["note"]))},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
