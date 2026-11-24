# -*- coding: utf-8 -*-
"""任务-050 第十六轮：**按场次 5 折交叉验证**的数据准备。

为什么这么做（负责人 11-18 核对件第 1 条）
------------------------------------------
现在只有 18 张留出帧、且 14 张来自同一个场馆，证明不了「没见过的地方也行」。
把 43 个场次分 5 份，每次留一份、其余 + Roboflow 一起微调，跑 5 次，
**101 帧每一帧都会在"训练没见过的场次"上被考一次**。

两条纪律（和第十轮不同，故意的）
--------------------------------
1. **val 只用 Roboflow 的 `cutseg38`（另一个场馆）**，不用我们任何一帧。
   第十轮把留出帧放进了 val，`best.pt` 是按这些帧的 val fitness 挑的 → 那 18 张其实
   参与过模型选择。这一轮不留这个口子。
2. 折内场次的帧**既不进 train 也不进 val**，只用来最后考。

产出
----
  /gemini/data-1/tbl50_cv/pool/{images,labels}      全量图 + 标签（软链，不占空间）
  /gemini/data-1/tbl50_cv/fold{k}/{images,labels}/{train,val}
  /gemini/data-1/tbl50_cv/fold{k}/data.yaml
  /gemini/data-1/tbl50_cv/manifest.json             每折的场次与帧清单（评分时用）

用法（CPU，不碰 torch）：
  /gemini/code/envs/tbl36/bin/python tbl50_cv_prep.py --folds 5
"""
import argparse
import glob
import json
import os
import shutil

import cv2
import numpy as np

RF = "/gemini/data-1/tbl50_rf_prep"
HUMAN = "/gemini/data-1/tbl50_human/labels.json"
GTQ = "/gemini/data-1/tbl50_human/gt_quad.json"
OUT = "/gemini/data-1/tbl50_cv"
VAL_RF = "cutseg38"          # 唯一当 val 的 Roboflow 数据集（不同场馆）


def base_key(sk):
    parts = sk.rsplit("_", 1)
    if len(parts) == 2 and len(parts[1]) == 6 and all(c in "0123456789abcdef" for c in parts[1]):
        return parts[0]
    return sk


def polys_from_mask(m, min_frac=0.01):
    H, W_ = m.shape[:2]
    cnts, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_frac * W_ * H:
            continue
        ap = cv2.approxPolyDP(c, 0.003 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(ap) >= 3:
            out.append(ap.astype(float))
    return out


def write_label(path, polys, W_, H_):
    lines = []
    for p in polys:
        p = np.clip(p, 0, [W_ - 1, H_ - 1])
        lines.append("0 " + " ".join("%.5f %.5f" % (x / W_, y / H_) for x, y in p))
    open(path, "w").write("\n".join(lines))


def link(src, dst):
    if os.path.lexists(dst):
        os.unlink(dst)
    os.symlink(os.path.abspath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-frac", type=float, default=0.01)
    a = ap.parse_args()
    pool_img = os.path.join(a.out, "pool", "images")
    pool_lab = os.path.join(a.out, "pool", "labels")
    for d in (pool_img, pool_lab):
        os.makedirs(d, exist_ok=True)

    # ---------- 1. 建 pool（Roboflow + 我们的 101 帧） ----------
    rf = []            # [(tag, img_path, split)]  split ∈ train/val
    for d in sorted(glob.glob(os.path.join(RF, "*"))):
        name = os.path.basename(d)
        split = "val" if name == VAL_RF else "train"
        k = 0
        for ip in sorted(glob.glob(os.path.join(d, "imgs", "*"))):
            stem = os.path.splitext(os.path.basename(ip))[0]
            mp = os.path.join(d, "masks", stem + ".png")
            if not os.path.exists(mp):
                continue
            m = cv2.imread(mp, 0)
            if m is None:
                continue
            polys = polys_from_mask(m, a.min_frac)
            if not polys:
                continue
            tag = "%s_%s" % (name, stem)
            write_label(os.path.join(pool_lab, tag + ".txt"), polys, m.shape[1], m.shape[0])
            link(ip, os.path.join(pool_img, tag + ".jpg"))
            rf.append((tag, split))
            k += 1
        print("RF %-14s %-5s %4d 张" % (name, split, k))

    rows = json.load(open(HUMAN, encoding="utf-8"))
    gt = json.load(open(GTQ, encoding="utf-8"))
    base = os.path.dirname(HUMAN)
    ours = []          # [(tag, img_path, session, frame_id)]
    for r in rows:
        fid = r["frame_id"]
        if fid not in gt:
            continue
        tag = "ours_" + fid
        write_label(os.path.join(pool_lab, tag + ".txt"),
                    [np.asarray(gt[fid], float)], r["W"], r["H"])
        link(os.path.join(base, r["img"]), os.path.join(pool_img, tag + ".jpg"))
        ours.append((tag, base_key(r["session_key"]), fid))
    print("我们场馆 %d 帧 / %d 个场次"
          % (len(ours), len({o[1] for o in ours})))

    # ---------- 2. 按场次分折（按帧数贪心均衡） ----------
    by_sk = {}
    for tag, sk, fid in ours:
        by_sk.setdefault(sk, []).append((tag, fid))
    order = sorted(by_sk, key=lambda s: -len(by_sk[s]))
    buckets = [[] for _ in range(a.folds)]
    for sk in order:
        i = min(range(a.folds), key=lambda j: sum(len(by_sk[x]) for x in buckets[j]))
        buckets[i].append(sk)
    folds = []
    for j, sks in enumerate(buckets):
        fids = [fid for sk in sks for _, fid in by_sk[sk]]
        folds.append(dict(fold=j, sessions=sorted(sks), frame_ids=sorted(fids)))
        print("fold%d：%2d 场次 %2d 帧  %s" % (j, len(sks), len(fids), sorted(sks)))

    # ---------- 3. 建每折的数据集（软链） ----------
    for f in folds:
        j = f["fold"]
        hold = set(f["sessions"])
        root = os.path.join(a.out, "fold%d" % j)
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            d = os.path.join(root, sub)
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d)
        n_tr = n_va = 0
        for tag, split in rf:
            sub = "val" if split == "val" else "train"
            link(os.path.join(pool_img, tag + ".jpg"), os.path.join(root, "images", sub, tag + ".jpg"))
            link(os.path.join(pool_lab, tag + ".txt"), os.path.join(root, "labels", sub, tag + ".txt"))
            n_tr += (sub == "train")
            n_va += (sub == "val")
        n_us = 0
        for tag, sk, fid in ours:
            if sk in hold:           # 折内场次：train/val 都不放
                continue
            link(os.path.join(pool_img, tag + ".jpg"), os.path.join(root, "images", "train", tag + ".jpg"))
            link(os.path.join(pool_lab, tag + ".txt"), os.path.join(root, "labels", "train", tag + ".txt"))
            n_tr += 1
            n_us += 1
        open(os.path.join(root, "data.yaml"), "w").write(
            "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: table\n" % root)
        f["n_train"] = n_tr
        f["n_val"] = n_va
        f["n_ours_train"] = n_us
        print("fold%d 数据集：train %d（含我们 %d）/ val %d" % (j, n_tr, n_us, n_va))

    json.dump(dict(folds=folds, val_rf=VAL_RF, n_ours=len(ours)),
              open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("CVPREP_OK %d 折 → %s/manifest.json" % (a.folds, a.out))


if __name__ == "__main__":
    main()
