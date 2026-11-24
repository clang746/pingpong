# -*- coding: utf-8 -*-
"""任务-050 第十七轮：扩展真值上的分档汇总（4 线 vs 3 线、CV 折、留出场次）。

输入：lineeval --out 的 rows（eval_ext_fold{k}.json / eval_ext_insample.json）+ tier.json。

用法：
  python tbl50_tier_report.py --dir /gemini/data-1/tbl50_human_all
"""
import argparse
import glob
import json
import os

import numpy as np


def stat(rows):
    p = np.array([r["pct"] for r in rows])
    return dict(n=len(p), med=float(np.median(p)) if len(p) else None,
                le3=int((p <= 3).sum()), le5=int((p <= 5).sum()),
                mean=float(p.mean()) if len(p) else None)


def line(tag, s):
    if not s["n"]:
        print("  %-34s 无帧" % tag)
        return
    print("  %-34s %3d 帧  中位 %5.2f%%  ≤3%% %3d  ≤5%% %3d（%3.0f%%）  均值 %5.2f%%"
          % (tag, s["n"], s["med"], s["le3"], s["le5"],
             100.0 * s["le5"] / s["n"], s["mean"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/gemini/data-1/tbl50_human_all")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    tier = json.load(open(os.path.join(a.dir, "tier.json"), encoding="utf-8"))

    print("== CV 合并（每帧来自没见过该场次的折模型，扩展真值）")
    merged = []
    for k in range(a.folds):
        f = os.path.join(a.dir, "eval_ext_fold%d.json" % k)
        if os.path.exists(f):
            merged += json.load(open(f, encoding="utf-8"))
    if merged:
        s = stat(merged)
        line("全部", s)
        verdict = "达标" if (s["med"] <= 3 and s["le5"] / max(s["n"], 1) >= 0.8) else "未达标"
        print("  判定：%s（中位≤3%% 且 ≥80%% 帧≤5%%）" % verdict)
        for t in ("4线", "3线"):
            line(t, stat([r for r in merged if tier.get(r["frame_id"], {}).get("tier") == t]))
        for grp in (True, False):
            line("%s" % ("老 43 场次" if grp else "新场次（所有折都没见过）"),
                 stat([r for r in merged
                       if tier.get(r["frame_id"], {}).get("old_session") == grp]))
        hset = {"ball_trajectory__front_side", "school_team__closeup", "matches__004"}
        ho_rows = [r for r in merged
                   if tier.get(r["frame_id"], {}).get("session_key", "") in hset
                   or tier.get(r["frame_id"], {}).get("session_key", "").startswith("matches__004_")]
        if ho_rows:
            s = stat(ho_rows)
            line("原留出 2 场馆+1 场（%d 帧）" % s["n"], s)

    f = os.path.join(a.dir, "eval_ext_insample.json")
    if os.path.exists(f):
        print("== 单帧 960+精配准（in-sample，扩展真值）——只看 3 线档是不是真的被救回来")
        rows = json.load(open(f, encoding="utf-8"))
        for grp in (True, False):
            line("%s" % ("老 43 场次" if grp else "新场次（没见过）"),
                 stat([r for r in rows
                       if tier.get(r["frame_id"], {}).get("old_session") == grp]))
        for t in ("4线", "3线"):
            line(t, stat([r for r in rows if tier.get(r["frame_id"], {}).get("tier") == t]))
        bad3 = sorted(((r["pct"], r["frame_id"]) for r in rows
                       if tier.get(r["frame_id"], {}).get("tier") == "3线"), reverse=True)[:8]
        if bad3:
            print("  3 线里最差：%s" % ", ".join("%s %.1f%%" % (x[1], x[0]) for x in bad3))
    print("TIERREPORT_OK")


if __name__ == "__main__":
    main()
