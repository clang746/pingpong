# -*- coding: utf-8 -*-
"""参考真值的敏感性试验（负责人 11-22 第五节）。

对每帧的 4 条手画线，给 8 个端点加零均值高斯扰动（σ=1、2 px，固定种子，重复 R 次），
重新求四线交点，量四角位移（占参考最长边 L 的百分比）。
同时报每帧的**参考质量诊断**：相邻线夹角、交点到已画线段端点的外推距离、交点是否在画面外。
输出 /gemini/data-1/tbl50_human_all/truth_sens.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_lines2quad import quad_from_lines, line_of, meet, convex  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"


def pair(a, b):
    best = None
    for rev in (False, True):
        bb = b[::-1] if rev else b
        for s in range(4):
            d = float(np.mean(np.linalg.norm(a - np.roll(bb, s, axis=0), axis=1)))
            if best is None or d < best[0]:
                best = (d, np.roll(bb, s, axis=0))
    return best[1]


def diag(lines, q, W, H):
    """相邻线夹角（度）、交点到线段端点的外推距离（px）、画外角数。"""
    angs, extr = [], []
    for i in range(4):
        L1, L2 = line_of(lines[i]), line_of(lines[(i + 1) % 4])
        if L1 is None or L2 is None:
            continue
        n1, n2 = L1[:2], L2[:2]
        c = float(np.clip(abs(n1 @ n2), -1, 1))
        angs.append(float(np.degrees(np.arccos(c))))
        p = meet(L1, L2)
        if p is None:
            continue
        d = min(float(np.linalg.norm(p - np.asarray(s, float).reshape(2, 2)[k])) for s in lines for k in (0, 1))
        extr.append(d)
    outside = int(sum(1 for x in q if x[0] < 0 or x[0] > W or x[1] < 0 or x[1] > H))
    return dict(min_angle=round(min(angs), 1) if angs else None,
                med_angle=round(float(np.median(angs)), 1) if angs else None,
                extrap_med=round(float(np.median(extr)), 1) if extr else None,
                outside=outside)


def main():
    LAB = json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))
    GT = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    rows = []
    for r in LAB:
        f = r["frame_id"]
        if f not in GT or len(r["lines"]) != 4:
            continue
        W, H = float(r["W"]), float(r["H"])
        base = np.asarray(GT[f], float).reshape(4, 2)
        L = max(float(np.linalg.norm(base[i] - base[(i + 1) % 4])) for i in range(4))
        rec = dict(frame_id=f, video_id=str(r["video_id"]), L=round(L, 1), **diag(r["lines"], base, W, H))
        rng = np.random.default_rng(20261122)
        for sig in (1.0, 2.0):
            dis, fail = [], 0
            for _ in range(30):
                ls = []
                for s in r["lines"]:
                    seg = np.asarray(s, float).reshape(2, 2)
                    seg = seg + rng.normal(0, sig, seg.shape)
                    ls.append(seg.tolist())
                q, err = quad_from_lines(ls)
                if q is None:
                    fail += 1
                    continue
                qp = pair(base, q)
                dis.append(100.0 * float(np.mean(np.linalg.norm(qp - base, axis=1))) / L)
            dis = np.array(dis) if dis else np.array([np.nan])
            rec["sig%d_med" % int(sig)] = round(float(np.nanmedian(dis)), 2)
            rec["sig%d_p90" % int(sig)] = round(float(np.nanpercentile(dis, 90)), 2)
            rec["sig%d_fail" % int(sig)] = fail
        rows.append(rec)

    def col(k):
        return np.array([r[k] for r in rows if r.get(k) is not None], float)

    out = dict(n=len(rows), sigma=[1, 2], reps=30, seed=20261122,
               sig1=dict(median=round(float(np.median(col("sig1_med"))), 2),
                         p90=round(float(np.percentile(col("sig1_med"), 90)), 2),
                         fail_rate=round(float(np.mean(col("sig1_fail")) / 30.0), 4)),
               sig2=dict(median=round(float(np.median(col("sig2_med"))), 2),
                         p90=round(float(np.percentile(col("sig2_med"), 90)), 2),
                         fail_rate=round(float(np.mean(col("sig2_fail")) / 30.0), 4)),
               min_angle_p10=round(float(np.percentile(col("min_angle"), 10)), 1),
               extrap_p90=round(float(np.percentile(col("extrap_med"), 90)), 1),
               outside_any=int(sum(1 for r in rows if r["outside"] > 0)),
               rows=rows)
    json.dump(out, open(os.path.join(A, "truth_sens.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("帧数 %d" % len(rows))
    print("σ=1px：四角位移中位 %.2f%%、p90 %.2f%%、无解率 %.2f%%"
          % (out["sig1"]["median"], out["sig1"]["p90"], 100 * out["sig1"]["fail_rate"]))
    print("σ=2px：四角位移中位 %.2f%%、p90 %.2f%%、无解率 %.2f%%"
          % (out["sig2"]["median"], out["sig2"]["p90"], 100 * out["sig2"]["fail_rate"]))
    print("参考诊断：最小夹角 p10 %.1f°、外推距离 p90 %.0f px、有画外角的帧 %d"
          % (out["min_angle_p10"], out["extrap_p90"], out["outside_any"]))
    worst = sorted(rows, key=lambda r: -(r["sig2_med"] or 0))[:8]
    print("最敏感帧：", [(r["frame_id"], r["sig2_med"], r["min_angle"], r["extrap_med"]) for r in worst])
    print("TRUTH_SENS_OK")


if __name__ == "__main__":
    main()
