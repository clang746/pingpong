# -*- coding: utf-8 -*-
"""新场次（36 个全新场次 / 66 帧 4 线）评估——绕开 tbl50_subset_frames.py。

那个脚本对「清单里的帧在预测里找不到」一律报「没有可比帧（预测格式 frame，留出 全部）」，
这里直接按 frame_id 过滤预测字典，再交给 lineeval 保持口径一致。

用法：
  /gemini/code/envs/zs10/bin/python tbl56_newscene2.py [--fold 0]
"""
import argparse
import json
import os
import subprocess

A = "/gemini/data-1/tbl50_human_all"
P = "/gemini/code/envs/zs10/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()

    tier = json.load(open(os.path.join(A, "tier.json"), encoding="utf-8"))
    new4 = sorted(f for f, v in tier.items()
                  if v.get("tier") == "4线" and not v.get("old_session", True))
    src = os.path.join(A, "pred_ext_fold%d_ref.json" % a.fold)
    d = json.load(open(src, encoding="utf-8"))
    frames = d["frames"] if isinstance(d, dict) and "frames" in d else d
    keep = {k: v for k, v in frames.items() if k in set(new4)}
    print("新场次 %d 帧，预测里有 %d 帧" % (len(new4), len(keep)))
    if not keep:
        print("没有交集，换一折")
        return
    out = os.path.join(A, "pred_ext_new_ref.json")
    dd = dict(d) if isinstance(d, dict) else {}
    dd["frames"] = keep
    dd["diag"] = [x for x in dd.get("diag", []) if x.get("frame_id") in keep]
    json.dump(dd, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("子集 -> %s（%d 帧）" % (out, len(keep)))

    ev = os.path.join(A, "eval_ext_new.json")
    r = subprocess.run([P, "/gemini/code/zoo/tbl50/tbl50_lineeval.py", "--pred", out,
                        "--human", os.path.join(A, "labels_ext.json"),
                        "--tag", "新场次（36 个全新场次，fold%d 模型）" % a.fold,
                        "--out", ev], capture_output=True, text=True)
    print(r.stdout[-1200:] if r.stdout.strip() else r.stderr[-600:])
    print("NEW2_OK ->", ev)


if __name__ == "__main__":
    main()
