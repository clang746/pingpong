# -*- coding: utf-8 -*-
"""任务-050 第十七轮：**学习曲线**的数据准备（用户 11-18 补定第 1 条）。

问题：往里加场次标注还有没有用？做法——只用 N=10/20/30/40 个场次的组员标注（+ Roboflow）各训一次，
在「没用来训练的那 43-N 个场次」的帧上量中位误差和 ≤5% 比例。还在明显下降 → 值得扩数据；
已经平了 → 瓶颈在别处（分辨率、遮挡），扩数据没用。

口径：
  · 场次顺序用固定种子洗牌（seed=0），保证每次重跑曲线一致；
  · val 永远只用 Roboflow 的 cutseg38（不用我们任何一帧，避免拿考题挑模型）；
  · 评估集 = 43-N 个场次的所有帧。⚠️ N 越大评估集越小（101→约 75 帧），点与点之间只能看趋势。

产出（复用第十六轮的 pool，不重算掩膜）：
  /tmp/tbl50_cv/lists/curve{N}_train.txt / curve{N}_val.txt
  /tmp/tbl50_cv/curve{N}.yaml
  /gemini/data-1/tbl50_cv/curve_manifest.json   （每档 N 的评估帧清单）

用法（CPU）：
  /gemini/code/envs/tbl36/bin/python tbl50_curve_prep.py
"""
import argparse
import glob
import json
import os
import random

HUMAN = "/gemini/data-1/tbl50_human_all/labels_ext.json"   # 11-19 起真值 167 帧（原 101）
CV = "/gemini/data-1/tbl50_cv"
DST = "/tmp/tbl50_cv"


def base_key(sk):
    if not sk:
        return ""
    p = sk.rsplit("_", 1)
    return p[0] if len(p) == 2 and len(p[1]) == 6 and all(c in "0123456789abcdef" for c in p[1]) else sk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="0,10,20,30,40")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = json.load(open(HUMAN, encoding="utf-8"))
    by_sk = {}
    for r in rows:
        by_sk.setdefault(base_key(r["session_key"]), []).append(r)
    sessions = sorted(by_sk)
    rng = random.Random(a.seed)
    order = sessions[:]
    rng.shuffle(order)
    print("场次顺序（seed=%d）：%s" % (a.seed, order))

    # ★ 11-19 修 bug：原来只排除 cutseg38_，把 ours_* 全算进了 rf_train，
    #   第二项又按场次筛 ours_（文件名只有 frame_id，匹配不上）→ 4 档训练集完全相同。
    rf_train, rf_val, ours_all = [], [], []
    for ip in sorted(glob.glob(os.path.join(DST, "pool", "images", "*.jpg"))):
        tag = os.path.splitext(os.path.basename(ip))[0]
        if tag.startswith("cutseg38_"):
            rf_val.append(ip)
        elif tag.startswith("ours_"):
            ours_all.append(ip)
        else:
            rf_train.append(ip)
    fid2sk = {r["frame_id"]: base_key(r["session_key"]) for r in rows}

    def ours_sk(ip):
        return fid2sk.get(os.path.basename(ip)[5:-4])   # ours_<frame_id>.jpg

    manifest = dict(seed=a.seed, order=order, points=[])
    for N in [int(x) for x in a.ns.split(",") if x.strip()]:
        use = order[:N]
        rest = [s for s in order if s not in use]
        eval_fids = sorted(r["frame_id"] for s in rest for r in by_sk[s])
        tr = list(rf_train) + [ip for ip in ours_all if ours_sk(ip) in use]
        lt = os.path.join(DST, "lists", "curve%d_train.txt" % N)
        lv = os.path.join(DST, "lists", "curve%d_val.txt" % N)
        with open(lt, "w") as f:
            f.write("\n".join(tr) + "\n")
        with open(lv, "w") as f:
            f.write("\n".join(rf_val) + "\n")
        yml = os.path.join(DST, "curve%d.yaml" % N)
        open(yml, "w").write("path: %s\ntrain: lists/curve%d_train.txt\nval: lists/curve%d_val.txt\nnames:\n  0: table\n"
                             % (DST, N, N))
        manifest["points"].append(dict(n=N, train_sessions=use, eval_sessions=rest,
                                       eval_frame_ids=eval_fids, n_train_img=len(tr)))
        with open(os.path.join(CV, "curve_eval%d.txt" % N), "w") as f:
            f.write("\n".join(eval_fids) + "\n")
        print("N=%2d：训练 %d 场次（图 %d = Roboflow %d + 组员 %d），评估 %d 场次 %d 帧"
              % (N, N, len(tr), len(rf_train), len(tr) - len(rf_train), len(rest), len(eval_fids)))
    json.dump(manifest, open(os.path.join(CV, "curve_manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("CURVEPREP_OK → %s/curve_manifest.json" % CV)


if __name__ == "__main__":
    main()
