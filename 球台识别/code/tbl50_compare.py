# -*- coding: utf-8 -*-
"""任务-050 · 把 eval/ 下几条链路的评分汇总成一张对照表（给结果文件和核对用）。"""
import glob
import json
import os
import sys
from paths import DATA_ROOT

OUT50 = DATA_ROOT + "/_wb_050"
ORDER = ["baseline_rI", "baseline_rI_polish", "qwenJ_c0", "model", "r2", "r2zoom",
         "model_c10", "r1zoom", "fuse", "baseline_rI_c10"]

tags = []
for p in glob.glob(os.path.join(OUT50, "eval", "eval_*.json")):
    t = os.path.basename(p)[len("eval_"):-len(".json")]
    tags.append(t)
tags = sorted(set(ORDER) & set(tags)) + sorted(set(tags) - set(ORDER))
print("%-22s %5s %5s %6s %6s %8s %8s" % ("链路", "过门", "ok", "IoU≥.85", "res≤2", "IoU中位", "res中位"))
for t in tags:
    d = json.load(open(os.path.join(OUT50, "eval", "eval_%s.json" % t), encoding="utf-8"))
    s = d["summary"]
    print("%-22s %5s %5s %6s %6s %8s %8s" % (
        t, "%d/%d" % (s["passed"], s["n"]), s["ok"], s["iou_ge_085"], s["res_le_2"],
        "%.3f" % s["iou_median"] if s["iou_median"] is not None else "-",
        "%.2f" % s["res_median"] if s["res_median"] is not None else "-"))
    print("%-22s   未过关: %s" % ("", ", ".join(
        "%s(%s)" % (f["sk"][:14],
                    "-" if f.get("iou") is None else "%.2f/%s" % (
                        f["iou"], "-" if f.get("res_med") is None else "%.1f" % f["res_med"]))
        for f in s["failed"][:20])))
