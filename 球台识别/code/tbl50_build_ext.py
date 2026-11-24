# -*- coding: utf-8 -*-
"""任务-050 第十七轮：把 3 线帧（可辨识度够的）收进真值，产出扩展评估包。

口径（负责人 11-18 第 3 条）：
  · 4 线帧：真值照旧（`gt_quad_all.json`，穷举凸四边形）；
  · 3 线帧：只有当「可辨识度」够好（角点不确定度 ≤ ident-thr % 台长）且线距残差小，才收进真值——
    这些帧的 quad 是从已知矩形 + 位姿**推出来的**，不是画的，所以单独立档；
  · 每帧记 tier（4线/3线）和 ident_pct，评估时分开报。

产出：
  /gemini/data-1/tbl50_human_all/labels_ext.json      全部可评估帧（含 img 相对路径，帧图未必在服务器）
  /gemini/data-1/tbl50_human_all/tier.json            frame_id → {tier, ident_pct, video_id, session_key}
  /gemini/data-1/tbl50_human_all/ext_fold{k}.txt      CV 第 k 折该考的 frame_id 清单（按场次留出）

用法（CPU）：
  /gemini/code/envs/zs10/bin/python tbl50_build_ext.py \
      --manifest /gemini/data-1/tbl50_cv/manifest.json
"""
import argparse
import json

import numpy as np

A = "/gemini/data-1/tbl50_human_all"
CV = "/gemini/data-1/tbl50_cv"


def base_key(sk):
    if not sk:
        return ""
    p = sk.rsplit("_", 1)
    return p[0] if len(p) == 2 and len(p[1]) == 6 and all(c in "0123456789abcdef" for c in p[1]) else sk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=CV + "/manifest.json")
    ap.add_argument("--ident", default=A + "/ident.json")
    ap.add_argument("--ident-thr", type=float, default=2.0)
    ap.add_argument("--med-thr", type=float, default=6.0)
    a = ap.parse_args()
    rows = json.load(open(A + "/labels.json", encoding="utf-8"))
    ident = json.load(open(a.ident, encoding="utf-8"))
    man = json.load(open(a.manifest, encoding="utf-8"))
    old_sessions = set()
    for f in man["folds"]:
        old_sessions |= set(f["sessions"])

    ext, tier, kept, dropped = [], {}, 0, 0
    for r in rows:
        fid = r["frame_id"]
        v = ident.get(fid, {})
        if not v.get("ok"):
            dropped += 1
            continue
        t = v["tier"]
        if t != "4线" and (v.get("ident_pct") is None
                           or v["ident_pct"] > a.ident_thr or v["med"] > a.med_thr):
            dropped += 1
            continue
        kept += 1
        ext.append(dict(frame_id=fid, session_key=r["session_key"], video_id=r["video_id"],
                        orig_name=r["orig_name"], frame_no=r["frame_no"], t_sec=r.get("t_sec"),
                        W=r["W"], H=r["H"], img="frames/%s.jpg" % fid, lines=r["lines"]))
        tier[fid] = dict(tier=t, ident_pct=v.get("ident_pct"),
                         video_id=str(r["video_id"]), session_key=r["session_key"],
                         old_session=(base_key(r["session_key"]) in old_sessions))
    json.dump(ext, open(A + "/labels_ext.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(tier, open(A + "/tier.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n3 = sum(1 for x in tier.values() if x["tier"] != "4线")
    print("扩展真值 %d 帧（4线 %d + 3线救回 %d），丢弃 %d 帧" % (kept, kept - n3, n3, dropped))

    # CV 折的评估清单：按**场次**留出（扩展帧也要按场次算，不能只按原来 101 帧）
    for f in man["folds"]:
        hold = set(f["sessions"])
        fids = [r["frame_id"] for r in ext if base_key(r["session_key"]) in hold]
        with open(A + "/ext_fold%d.txt" % f["fold"], "w") as fh:
            fh.write("\n".join(fids) + "\n")
        n3 = sum(1 for fid in fids if tier[fid]["tier"] != "4线")
        print("fold%d 留出 %d 帧（3线 %d）" % (f["fold"], len(fids), n3))
    print("BUILDEXT_OK")


if __name__ == "__main__":
    main()
