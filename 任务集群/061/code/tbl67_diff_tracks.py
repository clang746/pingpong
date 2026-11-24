# -*- coding: utf-8 -*-
"""任务-061：两版逐帧轨迹的差异报告（不看画面，只比几何）。

回答「切换模型后用户会看到什么变化」：
  - 有多少帧两版都画、但角点不同（平均/最大位移，按画面宽 %）
  - 有多少帧一版画一版不画
  - 有多少帧两版都不画
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--la", default="A")
    ap.add_argument("--lb", default="B")
    a = ap.parse_args()
    TA = json.load(open(a.a, encoding="utf-8"))
    TB = json.load(open(a.b, encoding="utf-8"))
    rows, both_move = [], []
    n_both = n_shift = n_onlyA = n_onlyB = n_none = 0
    for vid in sorted(set(TA) & set(TB), key=int):
        fa, fb = TA[vid]["frames"], TB[vid]["frames"]
        sa, sb = TA[vid].get("show", {}), TB[vid].get("show", {})
        n = min(len(fa), len(fb))
        shifts = []
        for k in range(n):
            qa, qb = fa.get(str(k)), fb.get(str(k))
            xa = int(sa.get(str(k), 1)); xb = int(sb.get(str(k), 1))
            if qa is None or qb is None:
                continue
            if xa and xb:
                n_both += 1
                d = float(np.mean(np.linalg.norm(np.asarray(qa, float) - np.asarray(qb, float), axis=1)))
                p = 100.0 * d / 960.0
                shifts.append(p)
                if p > 1.0:
                    n_shift += 1
            elif xa and not xb:
                n_onlyA += 1
            elif xb and not xa:
                n_onlyB += 1
            else:
                n_none += 1
        if shifts:
            rows.append(dict(vid=vid, n=n, mean=round(float(np.mean(shifts)), 2),
                             p95=round(float(np.percentile(shifts, 95)), 2),
                             max=round(float(np.max(shifts)), 2),
                             big=int(sum(1 for x in shifts if x > 2.0))))
    print("== %s → %s ==" % (a.la, a.lb))
    print("两版都画 %d 帧；其中角点位移 >1%% 宽 %d 帧" % (n_both, n_shift))
    print("只 %s 画 %d 帧；只 %s 画 %d 帧；都不画 %d 帧" % (a.la, n_onlyA, a.lb, n_onlyB, n_none))
    rows.sort(key=lambda r: -r["mean"])
    print("位移最大的段：")
    for r in rows[:12]:
        print("  v%-3s 均 %5.2f%%  p95 %5.2f%%  最大 %5.2f%%   >2%% 的帧 %d" %
              (r["vid"], r["mean"], r["p95"], r["max"], r["big"]))


if __name__ == "__main__":
    main()
