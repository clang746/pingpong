#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 8 步抽查：每个数据集随机抽 6 个片段，在击球那一帧把骨架画到原图上。

在服务器上跑（视频在服务器）：
    python pub_check.py --segments seg_have.csv --root /gemini/data-1/.../raw \
        --npz /gemini/data-1/.../keypoints --out /gemini/code/pub017/check --n 6
"""
import argparse
import csv
import glob
import os
import random

import cv2
import numpy as np

SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
MIN_SCORE = 0.3


def draw(frame, kpts, ks):
    for a, b in SKELETON:
        if ks[a] >= MIN_SCORE and ks[b] >= MIN_SCORE:
            cv2.line(frame, tuple(np.round(kpts[a]).astype(int)),
                     tuple(np.round(kpts[b]).astype(int)), (0, 255, 0), 2)
    for i in range(26):
        if ks[i] >= MIN_SCORE:
            cv2.circle(frame, tuple(np.round(kpts[i]).astype(int)), 3,
                       (0, 0, 255) if i < 17 else (255, 128, 0), -1)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="seg_have.csv")
    ap.add_argument("--root", default="/gemini/data-1/public_datasets/t3set/raw")
    ap.add_argument("--npz", default="/gemini/data-1/public_datasets/t3set/keypoints")
    ap.add_argument("--out", default="/gemini/code/pub017/check")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    rows = {r["clip_id"]: r for r in csv.DictReader(open(a.segments, encoding="utf-8-sig"))}
    files = sorted(glob.glob(os.path.join(a.npz, "*_keypoints.npz")))
    random.seed(a.seed)
    # 优先按类各挑一张（每张尽量换一个受试者），保证 6 张不全是同一个人同一个动作
    by_cls = {}
    for f in files:
        cid = os.path.basename(f).split("_")
        by_cls.setdefault(cid[2], []).append(f)
    cls_list = sorted(by_cls)
    random.shuffle(cls_list)
    used, pick = set(), []
    for cls in cls_list:
        if len(pick) >= a.n:
            break
        cands = [f for f in by_cls[cls] if os.path.basename(f).split("_")[1] not in used]
        f = random.choice(cands or by_cls[cls])
        used.add(os.path.basename(f).split("_")[1])
        pick.append(f)
    os.makedirs(a.out, exist_ok=True)
    for f in pick:
        d = np.load(f, allow_pickle=False)
        clip = str(d["clip_id"])
        r = rows.get(clip)
        if r is None:
            print("跳过（片段表里没有）", clip)
            continue
        frames = d["frames"]
        mid = len(frames) // 2
        cap = cv2.VideoCapture(os.path.join(a.root, r["src_video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[mid]))
        ok, img = cap.read()
        cap.release()
        if not ok:
            print("读帧失败", clip)
            continue
        draw(img, d["kpts"][mid], d["scores"][mid])
        h, w = img.shape[:2]
        img = cv2.resize(img, (640, int(640 * h / w)))
        p = os.path.join(a.out, f"{clip}.jpg")
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(p)
        print("画好", p)


if __name__ == "__main__":
    main()
