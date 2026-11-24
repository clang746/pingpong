# -*- coding: utf-8 -*-
"""任务-050 第十六轮：把每折的预测切成本折自己的帧，再合并成「每帧都来自没见过场次」的全量。

为什么需要：`tbl50_segrun.py` 会把 101 帧全跑一遍（便宜），但评一折时只能算**这一折留出的帧**。
直接拿全量去评会把「训练见过的帧」混进来——正是负责人这次指出不能当成绩的那种。

产出（都在 /gemini/data-1/tbl50_cv/）：
  pred_cv_fold{k}_ho.json   只含 fold k 的帧
  pred_cv_all.json          5 折拼起来，101 帧全在、每帧都来自没见过该场次的模型

用法：
  python tbl50_cv_subset.py --manifest /gemini/data-1/tbl50_cv/manifest.json \
      --tag _ref          # 原始预测就去掉这个参数
"""
import argparse
import json
import os

D = "/gemini/data-1/tbl50_cv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(D, "manifest.json"))
    ap.add_argument("--dir", default=D)
    ap.add_argument("--tag", default="_ref", help="预测文件后缀：''=原始，'_ref'=精配准后")
    ap.add_argument("--merged", default="pred_cv_all%s.json")
    a = ap.parse_args()
    man = json.load(open(a.manifest, encoding="utf-8"))
    merged, stat = {}, []
    for f in man["folds"]:
        k = f["fold"]
        src = os.path.join(a.dir, "pred_cv_fold%d%s.json" % (k, a.tag))
        p = json.load(open(src, encoding="utf-8"))
        frames = p["frames"] if isinstance(p, dict) and "frames" in p else p
        keep = {fid: frames[fid] for fid in f["frame_ids"] if fid in frames}
        out = dict(frames=keep)
        if isinstance(p, dict) and "diag" in p:
            out["diag"] = [d for d in p["diag"] if d.get("frame_id") in keep]
        dst = os.path.join(a.dir, "pred_cv_fold%d_ho%s.json" % (k, a.tag))
        json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        merged.update(keep)
        missing = [fid for fid in f["frame_ids"] if fid not in frames]
        stat.append((k, len(f["frame_ids"]), len(keep), missing))
        print("fold%d 留出 %d 帧，取到 %d%s" % (k, len(f["frame_ids"]), len(keep),
              ("，缺 %s" % missing) if missing else ""))
    p = os.path.join(a.dir, a.merged % a.tag)
    json.dump(dict(frames=merged), open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tot = sum(x[1] for x in stat)
    print("CVSUBSET_OK 合并 %d/%d 帧 → %s" % (len(merged), tot, p))


if __name__ == "__main__":
    main()
