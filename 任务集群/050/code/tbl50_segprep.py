# -*- coding: utf-8 -*-
"""任务-050 第十轮 第 2 步：给"通用分割模型"准备微调数据（YOLO-seg 格式）。

思路（负责人意见 11-17）
----------------------
底子用通用大模型（零样本已量：中位 3.7% 台长、≤5% 61%）。微调**只教它"台面边缘的准确定义"**，
不让它重新学"什么是桌子"——所以：
  · 主料是 Roboflow 那 8 个数据集的真多边形/掩膜（2081 张、跨场馆）；
  · 加我们场馆组员画线解出的四角（101 帧，扣掉留出场次）；
  · OpenTT 不放（它只有一个场馆，正是前八轮"背下一张台子"的病根）。
留出场次（front_side / school_team__closeup / matches__004）**一张都不进训练**，
只用来量"没见过的场馆/机位"。

输出（YOLO 标准结构，图用软链接不占空间）：
  /gemini/data-1/tbl50_seg/images/{train,val}/*.jpg
  /gemini/data-1/tbl50_seg/labels/{train,val}/*.txt
  /gemini/data-1/tbl50_seg/data.yaml

用法（CPU，不碰 torch）：
  /gemini/code/envs/tbl36/bin/python tbl50_segprep.py
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

RF = "/gemini/data-1/tbl50_rf_prep"
HUMAN = "/gemini/data-1/tbl50_human/labels.json"
GTQ = "/gemini/data-1/tbl50_human/gt_quad.json"
OUT = "/gemini/data-1/tbl50_seg"
HOLDOUT = ["ball_trajectory__front_side", "school_team__closeup", "matches__004_17961f"]
VAL_RF = ["cutseg38"]          # 一个整数据集当验证：不同场馆，能反映"换地方还认不认得"


def polys_from_mask(m, min_frac=0.01):
    """掩膜 → 多边形列表（归一化前，像素坐标）。只要足够大的块。"""
    H, W_ = m.shape[:2]
    cnts, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_frac * W_ * H:
            continue
        eps = 0.003 * cv2.arcLength(c, True)
        ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(ap) >= 3:
            out.append(ap.astype(float))
    return out


def write_label(path, polys, W_, H_):
    lines = []
    for p in polys:
        p = np.clip(p, 0, [W_ - 1, H_ - 1])
        s = " ".join("%.5f %.5f" % (x / W_, y / H_) for x, y in p)
        lines.append("0 " + s)
    open(path, "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-frac", type=float, default=0.01)
    a = ap.parse_args()
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    n_tr = n_va = 0
    # ---- Roboflow ----
    for d in sorted(glob.glob(os.path.join(RF, "*"))):
        name = os.path.basename(d)
        imgs = sorted(glob.glob(os.path.join(d, "imgs", "*")))
        split = "val" if name in VAL_RF else "train"
        k = 0
        for ip in imgs:
            stem = os.path.splitext(os.path.basename(ip))[0]
            mp = os.path.join(d, "masks", stem + ".png")
            if not os.path.exists(mp):
                continue
            m = cv2.imread(mp, 0)
            if m is None:
                continue
            H_, W_ = m.shape[:2]
            polys = polys_from_mask(m, a.min_frac)
            if not polys:
                continue
            tag = "%s_%s" % (name, stem)
            lp = os.path.join(a.out, "labels", split, tag + ".txt")
            write_label(lp, polys, W_, H_)
            dst = os.path.join(a.out, "images", split, tag + ".jpg")
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(ip), dst)
            k += 1
        if split == "val":
            n_va += k
        else:
            n_tr += k
        print("RF %-14s %-5s %4d 张" % (name, split, k))
    # ---- 我们场馆（组员的线解出的四角）----
    lab = json.load(open(HUMAN, encoding="utf-8"))
    gt = json.load(open(GTQ, encoding="utf-8"))
    base = os.path.dirname(HUMAN)
    n_us, n_us_ho = 0, 0
    for r in lab:
        fid = r["frame_id"]
        if fid not in gt:
            continue
        ho = any(r["session_key"].startswith(h) for h in HOLDOUT)
        split = "val" if ho else "train"
        tag = "ours_" + fid
        lp = os.path.join(a.out, "labels", split, tag + ".txt")
        write_label(lp, [np.asarray(gt[fid], float)], r["W"], r["H"])
        dst = os.path.join(a.out, "images", split, tag + ".jpg")
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(os.path.join(base, r["img"])), dst)
        n_us += 1
        if ho:
            n_us_ho += 1
    print("我们场馆 %d 张（训练 %d / 留出只验收 %d）" % (n_us, n_us - n_us_ho, n_us_ho))
    yml = os.path.join(a.out, "data.yaml")
    open(yml, "w").write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: table\n"
                         % a.out)
    print("SEGPREP_OK train %d 张 / val %d 张 → %s"
          % (n_tr + n_us - n_us_ho, n_va + n_us_ho, a.out))


if __name__ == "__main__":
    main()
