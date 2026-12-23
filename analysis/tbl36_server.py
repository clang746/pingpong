#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 3 步（服务器）：每个场次 6 张图 → 深度 + 候选掩膜。

**只读 `sessions.json`**（场次名、视频号、宽高），不读库、不读真值。
给它的背景帧是"人点角用的那一张"（本机原样复制过去），备用帧按 ALT_AT 现读。
输出 per 场次一个 npz：每张图的深度（float16）+ 候选掩膜（RLE，json 字符串）。

用法：
  source /gemini/code/zoo/tbl36/env.sh
  /gemini/code/envs/tbl36/bin/python tbl36_server.py sessions.json out  [--sessions a,b]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbl36_depth as DP
import tbl36_sam as SM

VID = "/gemini/data-1/videos/v%d.mp4"
ALT_AT = [0.10, 0.28, 0.46, 0.64, 0.82]
BG = "/gemini/code/zoo/tbl36/inputs/bg"
OUT = "/gemini/code/zoo/tbl36/out"


def alt_frames(vid, n=5):
    """按 ALT_AT 取帧（不转正 —— 视频本身是转正过的，和 table_bg 一致）。"""
    p = VID % vid
    if not os.path.exists(p):
        return []
    cap = cv2.VideoCapture(p)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for i, a in enumerate(ALT_AT, 1):
        if total < 2:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(a * (total - 1))))
        ok, fr = cap.read()
        if ok:
            out.append(("备用%d" % i, fr))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions_json")
    ap.add_argument("out_dir")
    ap.add_argument("--sessions", default="")
    ap.add_argument("--nx", type=int, default=6)
    ap.add_argument("--ny", type=int, default=4)
    a = ap.parse_args()

    sessions = json.load(open(a.sessions_json, encoding="utf-8"))
    want = [s for s in a.sessions.split(",") if s] or list(sessions)
    os.makedirs(a.out_dir, exist_ok=True)

    dm = DP.load_model("/gemini/code/zoo/tbl36/weights/depth_anything_v2_vitl.pth")
    pred = SM.load_predictor()
    import torch
    free, total = torch.cuda.mem_get_info()
    print("GPU 空闲 %.1f / %.1f GB" % (free / 1e9, total / 1e9), flush=True)

    for sk in want:
        d = sessions[sk]
        vid = d["video_id"]
        odir = os.path.join(a.out_dir, sk)
        os.makedirs(odir, exist_ok=True)
        items = []
        bgp = os.path.join(BG, "%d.jpg" % vid)
        if os.path.exists(bgp):
            im = cv2.imread(bgp)
            if im is not None:
                items.append(("背景", im, "本机原图"))
        else:
            items.append(("背景", None, "本机没有背景帧"))
        for name, fr in alt_frames(vid):
            items.append((name, fr, "视频现读"))

        for name, im, src in items:
            if im is None:
                json.dump({"image": name, "skip": "没有这张图"},
                          open(os.path.join(odir, name + ".json"), "w"))
                continue
            H, W = im.shape[:2]
            t0 = time.time()
            dep = DP.infer(dm, im)
            t1 = time.time()
            ms = SM.run_grid(pred, im, a.nx, a.ny)
            t2 = time.time()
            np.savez_compressed(os.path.join(odir, name + ".npz"),
                                depth=dep, W=W, H=H)
            json.dump({"image": name, "src": src, "W": W, "H": H,
                       "masks": ms, "t_depth": round(t1 - t0, 2),
                       "t_sam": round(t2 - t1, 2)},
                      open(os.path.join(odir, name + ".json"), "w"), ensure_ascii=False)
            print("%-30s %-6s %4dx%-4d 掩膜 %2d  深度 %.1fs  SAM %.1fs"
                  % (sk, name, W, H, len(ms), t1 - t0, t2 - t1), flush=True)
        del items
    free, total = torch.cuda.mem_get_info()
    print("GPU 收尾空闲 %.1f / %.1f GB" % (free / 1e9, total / 1e9))


if __name__ == "__main__":
    main()
