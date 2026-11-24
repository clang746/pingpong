#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 3 步：服务器上跑 Depth-Anything-V2（dav2_l），存深度。

**自己写的最小加载器**，不 import 任务-027 的 `depth27_run.py`
（任务单不许：那文件里有真值字样，而且不许引用别人的目录）。

权重：`depth_anything_v2_vitl.pth`（sha256 a7ea19fa…9345，cc-by-nc-4.0，校内科研用）
仓库：`zoo/tbl36/repos/Depth-Anything-V2`，提交 a561b84。

用法：python tbl36_depth.py <img_or_list.txt> <out.npz> [--long 640]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

REPO = "/gemini/code/zoo/tbl36/repos/Depth-Anything-V2"


def load_model(weight, device="cuda"):
    sys.path.insert(0, REPO)
    from depth_anything_v2.dpt import DepthAnythingV2
    cfg = {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]}
    m = DepthAnythingV2(**cfg)
    sd = torch.load(weight, map_location="cpu")
    m.load_state_dict(sd)
    return m.to(device).eval()


def infer(model, bgr, long_side=640, device="cuda"):
    """→ 深度图（float32，与输入同尺寸；数值越大越近，dav2 的相对深度）。"""
    h, w = bgr.shape[:2]
    with torch.no_grad():
        d = model.infer_image(bgr)          # 原图尺寸的 float32
    if max(h, w) > long_side:
        s = long_side / max(h, w)
        d = cv2.resize(d, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                       interpolation=cv2.INTER_AREA)
    return d.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="图片路径或每行一个路径的 txt")
    ap.add_argument("out")
    ap.add_argument("--long", type=int, default=640)
    ap.add_argument("--weight", default="/gemini/code/zoo/tbl36/weights/depth_anything_v2_vitl.pth")
    a = ap.parse_args()
    files = ([l.strip() for l in open(a.src)] if a.src.endswith(".txt") else [a.src])
    files = [f for f in files if f]
    model = load_model(a.weight)
    out = {}
    for f in files:
        im = cv2.imread(f)
        if im is None:
            print("读不到", f, flush=True)
            continue
        out[os.path.basename(f)] = infer(model, im, a.long)
        print("深度 %s %s" % (os.path.basename(f), out[os.path.basename(f)].shape), flush=True)
    np.savez_compressed(a.out, **out)
    print("写出", a.out, len(out), "张")


if __name__ == "__main__":
    main()
