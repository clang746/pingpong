#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 7 步：新视频一条命令出提议。

服务器上（有 GPU）：

    source /gemini/code/zoo/tbl36/env.sh
    /gemini/code/envs/tbl36/bin/python tbl36_run.py \
        --video /gemini/data-1/videos/v123.mp4 --out /gemini/code/zoo/tbl36/out/v123

它做四件事：合成背景帧（25 帧中位数）→ 读 5 张备用帧 → dav2_l 深度 → SAM 网格候选，
每个场次一个目录，写 `<图名>.npz`（深度）和 `<图名>.json`（候选掩膜）。

本机（CPU）出 json 提议：

    python analysis/tbl36_propose.py --out_dir <服务器 out 目录拉回来的位置> --sessions v123

一次点击模式（兜底）：加 `--click x,y`，用这一点当正点再抠一次，候选里多一条；
**评估里那一列是"模拟点击"，用真值中心模拟，只代表上限。**

本文件属于出提议一侧：不读库、不读真值。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD          # 允许 import 的旧模块（任务单核过）
import tbl36_depth as DP
import tbl36_sam as SM
import tbl36_server as SV


def frames_from_video(path, n_alt=5):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    bg = TD.background(path, 25)
    alts = []
    for i, a in enumerate(SV.ALT_AT[:n_alt], 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(a * (total - 1))))
        ok, fr = cap.read()
        if ok:
            alts.append(("备用%d" % i, fr, int(round(a * (total - 1)))))
    cap.release()
    return bg, alts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--click", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or os.path.splitext(os.path.basename(a.video))[0]

    dm = DP.load_model("/gemini/code/zoo/tbl36/weights/depth_anything_v2_vitl.pth")
    pred = SM.load_predictor()
    bg, alts = frames_from_video(a.video)
    items = ([("背景", bg, "服务器现合成")] if bg is not None else []) + \
            [(n, f, "视频现读") for n, f, _ in alts]
    for name, im, src in items:
        H, W = im.shape[:2]
        dep = DP.infer(dm, im)
        ms = SM.run_grid(pred, im)
        if a.click:
            x, y = [float(v) for v in a.click.split(",")]
            ms += SM.run_points(pred, im, np.array([[x, y]], np.float32))
        np.savez_compressed(os.path.join(a.out, name + ".npz"), depth=dep, W=W, H=H)
        json.dump({"image": name, "src": src, "W": W, "H": H, "masks": ms},
                  open(os.path.join(a.out, name + ".json"), "w"), ensure_ascii=False)
        print("%-22s %-8s %4dx%-4d 候选 %2d" % (tag, name, W, H, len(ms)), flush=True)
    print("完成。本机跑：python analysis/tbl36_propose.py --out_dir <拉回的目录> --sessions %s" % tag)


if __name__ == "__main__":
    main()
