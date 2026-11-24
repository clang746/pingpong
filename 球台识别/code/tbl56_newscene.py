# -*- coding: utf-8 -*-
"""补评「新场次」（36 个全新场次 / 66 帧 4 线）——这些场次不属于交叉验证的任何一折，
所以 stage4 的 ext_fold{0-4}.txt 都没包含它们，报告里显示「无帧」。

做法：直接用 fold0 的推理结果（推理是全量 168 帧，新场次也在里面），按 tier.json 的
old_session=false 筛出来评分。新场次对所有折模型都是「没见过」，用哪一折的模型都可以。
纯 CPU（精配准也是 CPU），GPU 被收回也能跑。

用法：
  /gemini/code/envs/zs10/bin/python tbl56_newscene.py [--fold 0]
"""
import argparse
import json
import os
import subprocess
import sys

A = "/gemini/data-1/tbl50_human_all"
P = "/gemini/code/envs/zs10/bin/python"


def load_rows(path):
    d = json.load(open(path, encoding="utf-8"))
    if isinstance(d, list):
        return d
    for k in ("pred", "rows", "preds", "data"):
        if k in d and isinstance(d[k], list):
            return d[k]
    # 兜底：找第一个 list 值
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return v
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()

    tier = json.load(open(os.path.join(A, "tier.json"), encoding="utf-8"))
    new4 = sorted(f for f, v in tier.items()
                  if v.get("tier") == "4线" and not v.get("old_session", True))
    print("新场次 4 线帧：%d" % len(new4))

    pred = os.path.join(A, "pred_ext_fold%d.json" % a.fold)
    ref = os.path.join(A, "pred_ext_fold%d_ref.json" % a.fold)
    rows = load_rows(ref if os.path.exists(ref) else pred)
    got = {r["frame_id"] for r in rows}
    print("fold%d 预测 %d 帧；覆盖新场次 %d/%d"
          % (a.fold, len(rows), len(set(new4) & got), len(new4)))
    if not (set(new4) & got):
        print("（fold%d 的推理没覆盖新场次，换一折或重跑推理）" % a.fold)
        return

    lst = os.path.join(A, "ext_new.txt")
    open(lst, "w").write("\n".join(new4) + "\n")
    src = ref if os.path.exists(ref) else pred
    sub = os.path.join(A, "pred_ext_new_ref.json")
    subprocess.run([P, "/gemini/code/zoo/tbl50/tbl50_subset_frames.py",
                    "--pred", src, "--frames", lst, "--out", sub],
                   check=True, capture_output=True)
    out = os.path.join(A, "eval_ext_new.json")
    r = subprocess.run([P, "/gemini/code/zoo/tbl50/tbl50_lineeval.py",
                        "--pred", sub, "--tag", "新场次（36 个全新场次，fold%d 模型）" % a.fold,
                        "--out", out], capture_output=True, text=True)
    print(r.stdout[-1500:] if r.stdout else "")
    if r.returncode != 0:
        print("评分失败：", r.stderr[-800:])
    print("NEW_OK -> %s" % out)


if __name__ == "__main__":
    main()
