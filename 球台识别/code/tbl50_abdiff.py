# -*- coding: utf-8 -*-
"""A/B 归因：score vs area+lock 在同一模型、同一批帧上，到底改了多少帧、改对还是改错。

精配准还没跑完也能算（直接比原始 quad 与真值线的误差）。

用法：
  /gemini/code/envs/zs10/bin/python tbl50_abdiff.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_lineeval import frame_err  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"


def align(q, ref):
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
    B = json.load(open(os.path.join(A, "pred_abscore.json"), encoding="utf-8"))["frames"]
    N = json.load(open(os.path.join(A, "pred_arealock.json"), encoding="utf-8"))["frames"]
    common = sorted(set(B) & set(N))
    print("两套都有预测的帧：%d" % len(common))

    rows = []
    for f in common:
        r = labels.get(f)
        if r is None or not r.get("lines"):
            continue
        qb = np.asarray(B[f], float).reshape(4, 2)
        qn = align(N[f], qb)
        side = float(np.max(np.linalg.norm(qb[1:] - qb[:-1], axis=1)))
        diff_pct = 100.0 * float(np.mean(np.linalg.norm(qn - qb, axis=1))) / max(side, 1e-6)
        eb = frame_err(qb, r["lines"])[0]
        en = frame_err(qn, r["lines"])[0]
        if eb is None or en is None:
            continue
        rows.append(dict(fid=f, diff_pct=diff_pct, eb=eb, en=en))

    changed = [r for r in rows if r["diff_pct"] > 5.0]
    print("四角改动 >5%% 台长的帧：%d/%d（%.0f%%）" % (len(changed), len(rows), 100.0 * len(changed) / max(len(rows), 1)))
    if changed:
        better = [r for r in changed if r["en"] < r["eb"] - 0.5]
        worse = [r for r in changed if r["en"] > r["eb"] + 0.5]
        print("   改好 %d 帧、改坏 %d 帧、基本不变 %d 帧"
              % (len(better), len(worse), len(changed) - len(better) - len(worse)))
        print("   样例（前 10）：")
        for r in sorted(changed, key=lambda x: -(x["eb"] - x["en"]))[:10]:
            print("     %-20s 改动 %6.1f%%   score %6.1f%% → area %6.1f%%  %s"
                  % (r["fid"], r["diff_pct"], r["eb"], r["en"],
                     "改好" if r["en"] < r["eb"] - 0.5 else ("改坏" if r["en"] > r["eb"] + 0.5 else "")))
    for tag, key in (("score（baseline）", "eb"), ("area+lock", "en")):
        v = np.array([r[key] for r in rows])
        print("  %-16s 中位 %5.2f%% ≤3%% %3d ≤5%% %3d（%3.0f%%）均值 %6.2f%%"
              % (tag, np.median(v), (v <= 3).sum(), (v <= 5).sum(), 100.0 * (v <= 5).mean(), v.mean()))


if __name__ == "__main__":
    main()
