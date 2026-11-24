# -*- coding: utf-8 -*-
"""给终版视频轨迹打分：在组员标注帧上算四角误差（与旧轨迹、精配准同口径对比）。

输入 /gemini/data-1/tbl50_human_final/tracks_final.json
输出 /gemini/data-1/tbl50_human_final/eval_final.json + 控制台表
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_corner_eval import agg, frame_metrics  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
F = "/gemini/data-1/tbl50_human_final"


def main():
    GT = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    T = json.load(open(os.path.join(F, "tracks_final.json"), encoding="utf-8"))
    META = {r["video_id"]: r for r in json.load(open("/gemini/data-1/tbl50_human/vid_meta.json", encoding="utf-8"))}
    rows = []
    for fid, r in LAB.items():
        vid = str(r["video_id"])
        if fid not in GT or vid not in T or not T[vid].get("ok"):
            continue
        n = str(int(r["frame_no"]))
        q = T[vid]["frames"].get(n)
        if q is None:
            continue
        q = np.asarray(q, float).reshape(4, 2)
        # tracks_final 的四角在原视频像素；参考在标注图像系（labels 的 W/H）
        Wv = float(META.get(int(vid), {}).get("W") or 0)
        if Wv <= 0:
            Wv = float(r.get("W", 960))
        sc = float(r.get("W", 960)) / Wv
        q = q * sc
        rows.append(dict(frame_id=fid, video_id=vid,
                         **frame_metrics(q, GT[fid], r["lines"])))
    ok = [x for x in rows if x.get("mean") is not None]
    out = dict(n_paired=len(rows), n_invalid=len(rows) - len(ok),
               line=agg(rows, "line"), mean=agg(ok, "mean"), worst=agg(ok, "worst"),
               all_le5=int(sum(1 for x in ok if x["worst"] <= 5.0)), rows=rows)
    json.dump(out, open(os.path.join(F, "eval_final.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("终版轨迹在标注帧上：配对 %d、无效 %d、线中位 %.2f%%、角中位 %.2f%%（p90 %.2f）、最差角中位 %.2f%%、全≤5%% %d/%d"
          % (out["n_paired"], out["n_invalid"], out["line"].get("median", -1),
             out["mean"].get("median", -1), out["mean"].get("p90", -1),
             out["worst"].get("median", -1), out["all_le5"], len(ok)))


if __name__ == "__main__":
    main()
