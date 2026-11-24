# -*- coding: utf-8 -*-
"""任务-050 第十七轮：学习曲线汇总（N=10/20/30/40 的留出成绩）。

读 /gemini/data-1/tbl50_cv/eval_curve{N}.json（lineeval 产物）和 curve_manifest.json，
打印每档的中位/≤5%/均值，并判断「还在下降还是已经平了」。

用法：
  python tbl50_curve_report.py
"""
import argparse
import json
import os

import numpy as np

D = "/gemini/data-1/tbl50_cv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=D)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "curve_manifest.json"), encoding="utf-8"))
    pts = []
    print("%-4s %8s %6s %8s %10s %8s" % ("N", "评估帧", "场次", "中位", "≤5%", "均值"))
    for p in sorted(man["points"], key=lambda x: x["n"]):
        n = p["n"]
        f = os.path.join(a.dir, "eval_curve%d.json" % n)
        if not os.path.exists(f):
            print("N=%-3d 缺 %s" % (n, os.path.basename(f)))
            continue
        rows = json.load(open(f, encoding="utf-8"))
        pct = np.array([r["pct"] for r in rows])
        pts.append((n, len(pct), float(np.median(pct)), float((pct <= 5).mean())))
        print("N=%-3d %8d %6d %7.2f%% %5d/%-4d %7.2f%%"
              % (n, len(pct), len(p["eval_sessions"]), np.median(pct),
                 int((pct <= 5).sum()), len(pct), pct.mean()))
    if len(pts) >= 2:
        drop = (pts[0][2] - pts[-1][2]) / max(pts[0][2], 1e-9)
        print("\n中位误差从 N=%d 的 %.2f%% 到 N=%d 的 %.2f%%（降 %.0f%%）"
              % (pts[0][0], pts[0][2], pts[-1][0], pts[-1][2], 100 * drop))
        last3 = [p[2] for p in pts[-3:]]
        if len(last3) == 3 and (last3[2] - last3[0]) / max(last3[0], 1e-9) < 0.1:
            print("→ 最后三档基本持平（<10%）：**扩组员标注的收益已经不大**，瓶颈在别处。")
        else:
            print("→ 还在明显下降：扩数据（我们自己视频的伪标签）值得做。")
    print("CURVEREPORT_OK")


if __name__ == "__main__":
    main()
