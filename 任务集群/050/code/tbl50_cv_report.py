# -*- coding: utf-8 -*-
"""任务-050 第十六轮：交叉验证结果汇总（每折 + 全量 + 最差场次）。

输入：`tbl50_cv_subset.py` 产出的 pred_cv_*，以及 `tbl50_lineeval.py --out` 的 eval json。
这里只做汇总，不重新定义尺子（尺子始终是 `tbl50_lineeval.frame_err`）。

用法：
  python tbl50_cv_report.py --dir /gemini/data-1/tbl50_cv
"""
import argparse
import json
import os

import numpy as np

D = "/gemini/data-1/tbl50_cv"


def stat(rows):
    p = np.array([r["pct"] for r in rows])
    return dict(n=len(p), med=float(np.median(p)) if len(p) else None,
                le3=int((p <= 3).sum()), le5=int((p <= 5).sum()),
                mean=float(p.mean()) if len(p) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=D)
    ap.add_argument("--tag", default="_ref")
    ap.add_argument("--holdout", default="ball_trajectory__front_side,school_team__closeup,matches__004")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "manifest.json"), encoding="utf-8"))
    hold = {x.strip() for x in a.holdout.split(",") if x.strip()}
    print("== 每折（留出场次的帧，模型训练时一张没见过）")
    print("  %-6s %5s %6s %8s %10s %8s" % ("fold", "帧", "场次", "中位", "≤5%", "均值"))
    tot = []
    for f in man["folds"]:
        k = f["fold"]
        p = os.path.join(a.dir, "eval_cv_fold%d_ho%s.json" % (k, a.tag))
        if not os.path.exists(p):
            print("  fold%d 缺 %s" % (k, os.path.basename(p)))
            continue
        rows = json.load(open(p, encoding="utf-8"))
        s = stat(rows)
        tot += rows
        print("  fold%-2d %5d %6d %7.2f%% %6d/%-3d %7.2f%%"
              % (k, s["n"], len(f["sessions"]), s["med"], s["le5"], s["n"], s["mean"]))
    if tot:
        s = stat(tot)
        print("  %-6s %5d %6s %7.2f%% %6d/%-3d %7.2f%%  ← 拼起来就是「每帧都来自没见过场次」"
              % ("合计", s["n"], "-", s["med"], s["le5"], s["n"], s["mean"]))
        verdict = "达标" if (s["med"] <= 3 and (s["le5"] / max(s["n"], 1)) >= 0.8) else "未达标"
        print("  判定：%s（中位≤3%% 且 ≥80%% 帧≤5%%）" % verdict)

    # 原来那 3 个留出场次在 CV 下的表现（跟第十轮的 0.55%/17-18 对比用）
    ho = [r for r in tot if r["sk"] in hold]
    if ho:
        s = stat(ho)
        strict = [r for r in ho if r["sk"] != "matches__004"]
        ss = stat(strict)
        print("== 原留出 2 场馆（CV 口径）：%d 帧 中位 %.2f%% ≤5%% %d/%d；严格 18 帧 中位 %.2f%% ≤5%% %d/%d"
              % (s["n"], s["med"], s["le5"], s["n"], ss["med"], ss["le5"], ss["n"]))

    # 最差场次
    by = {}
    for r in tot:
        by.setdefault(r["sk"], []).append(r["pct"])
    worst = sorted(by.items(), key=lambda kv: -np.median(kv[1]))[:8]
    print("== 最差场次（按中位）")
    for sk, ps in worst:
        p = np.array(ps)
        print("   %-32s %2d 帧  中位 %6.2f%%  ≤5%% %d/%d  最大 %.1f%%"
              % (sk, len(p), np.median(p), int((p <= 5).sum()), len(p), p.max()))
    print("CVREPORT_OK")


if __name__ == "__main__":
    main()
