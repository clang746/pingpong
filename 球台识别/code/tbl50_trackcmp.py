# -*- coding: utf-8 -*-
"""任务-050 第十三轮：把「单帧 960+精配准」和「视频级持续标注」在同一批帧上配对比较。

口径：
  · 只按 frame_id 配对，**不跨视频、不跨场次**（同 session_key 不同机位差 3–28%）。
  · 两份 eval json 都由 tbl50_lineeval.py 产出（同一把尺子：组员的线）。
  · 单帧基准覆盖 100 帧（有 1 帧模型没出结果），视频级覆盖 101 帧；
    主对比用**两者都有的帧**（配对样本），覆盖率差异单独报。

用法：
  python tbl50_trackcmp.py --base eval_seg960_ref.json --new eval_track_all.json \
      --holdout ball_trajectory__front_side,school_team__closeup,matches__004
"""
import argparse
import json

import numpy as np

D = "/gemini/data-1/tbl50_human"


def load(p):
    rows = json.load(open(p, encoding="utf-8"))
    return {r["frame_id"]: r for r in rows}


def stat(pcts):
    p = np.asarray(pcts, float)
    return dict(n=len(p), med=float(np.median(p)) if len(p) else None,
                le3=int((p <= 3).sum()), le5=int((p <= 5).sum()),
                mean=float(p.mean()) if len(p) else None,
                p90=float(np.percentile(p, 90)) if len(p) else None)


def line(tag, s):
    if not s["n"]:
        print("  %-26s 无帧" % tag)
        return
    print("  %-26s %3d 帧  中位 %5.2f%%  ≤3%% %3d  ≤5%% %3d（%3.0f%%）  均值 %5.2f%%"
          % (tag, s["n"], s["med"], s["le3"], s["le5"],
             100.0 * s["le5"] / s["n"], s["mean"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=D + "/eval_seg960_ref.json")
    ap.add_argument("--new", default=D + "/eval_track_all.json")
    ap.add_argument("--holdout", default="ball_trajectory__front_side,school_team__closeup,matches__004")
    ap.add_argument("--list-bad", type=float, default=0.0,
                    help="把单帧基线 > 这个百分数的帧全部列出来（看坏帧修好/没修好）")
    a = ap.parse_args()
    B, N = load(a.base), load(a.new)
    hold = {x.strip() for x in a.holdout.split(",") if x.strip()}
    common = sorted(set(B) & set(N))
    print("== 配对比较（同一帧、同一把尺子）")
    print("   单帧基准覆盖 %d 帧，视频级覆盖 %d 帧，两者都有 %d 帧"
          % (len(B), len(N), len(common)))
    if len(N) > len(common):
        extra = sorted(set(N) - set(B))
        print("   视频级多出 %d 帧（单帧没出结果）：%s" % (len(extra), extra[:5]))

    line("单帧 960+精配准（配对）", stat([B[k]["pct"] for k in common]))
    line("视频级持续标注（配对）", stat([N[k]["pct"] for k in common]))
    line("单帧（全部它覆盖的）", stat([B[k]["pct"] for k in B]))
    line("视频级（全部 101 帧）", stat([N[k]["pct"] for k in N]))

    ho = [k for k in common if N[k]["sk"] in hold]
    if ho:
        print("== 留出场次（配对 %d 帧）" % len(ho))
        line("单帧", stat([B[k]["pct"] for k in ho]))
        line("视频级", stat([N[k]["pct"] for k in ho]))
        strict = [k for k in ho if N[k]["sk"] != "matches__004"]
        if len(strict) != len(ho):
            print("== 严格留出（去掉 matches__004 的 %d 帧，剩 %d 帧）" % (len(ho) - len(strict), len(strict)))
            line("单帧", stat([B[k]["pct"] for k in strict]))
            line("视频级", stat([N[k]["pct"] for k in strict]))

    # 逐帧变化
    dif = [(k, B[k]["pct"], N[k]["pct"]) for k in common]
    better = [d for d in dif if d[2] < d[1] - 0.2]
    worse = [d for d in dif if d[2] > d[1] + 0.2]
    same = len(dif) - len(better) - len(worse)
    print("== 逐帧变化（阈值 0.2 个百分点，避免抖动算成变化）")
    print("   变好 %d 帧、变差 %d 帧、基本不变 %d 帧" % (len(better), len(worse), same))
    if better:
        print("   变好最多：%s" % ", ".join("%s %.1f%%→%.1f%%" % (k, b, n)
                                       for k, b, n in sorted(better, key=lambda x: x[2] - x[1])[:6]))
    if worse:
        print("   变差最多：%s" % ", ".join("%s %.1f%%→%.1f%%" % (k, b, n)
                                       for k, b, n in sorted(worse, key=lambda x: x[2] - x[1])[:6]))

    if a.list_bad > 0:
        bad = [(k, B[k]["pct"], N[k]["pct"]) for k in common if B[k]["pct"] > a.list_bad]
        bad.sort(key=lambda x: -x[1])
        print("== 单帧基线 >%.0f%% 的帧（%d 帧）" % (a.list_bad, len(bad)))
        for k, b, n in bad:
            print("   %-22s 单帧 %6.1f%% → 视频级 %6.1f%%   %s"
                  % (k, b, n, "修好" if n <= 5 < b else ("更差" if n > b else "没变")))
        if bad:
            print("   这批中位：单帧 %.1f%% → 视频级 %.1f%%"
                  % (np.median([x[1] for x in bad]), np.median([x[2] for x in bad])))

    # 按场次看（只报有 >=2 帧或中位 >5% 的）
    by = {}
    for k in common:
        by.setdefault(N[k]["sk"], []).append((N[k]["pct"], B[k]["pct"]))
    print("== 按场次（视频级中位 >5% 的排前面）")
    for sk in sorted(by, key=lambda s: -np.median([x[0] for x in by[s]])):
        v = np.array(by[sk])
        if len(v) < 2 and np.median(v[:, 0]) <= 5:
            continue
        print("   %-32s %2d 帧  单帧中位 %5.2f%% → 视频级 %5.2f%%"
              % (sk, len(v), np.median(v[:, 1]), np.median(v[:, 0])))
    print("TRACKCMP_OK")


if __name__ == "__main__":
    main()
