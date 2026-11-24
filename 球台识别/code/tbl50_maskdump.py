# -*- coding: utf-8 -*-
"""把 167 帧的主台掩膜 dump 下来（供「可见边支持」拟合实验复用，不重复推理）。

选择与交付链路一致：YOLO11-seg 960px，取面积最大的实例（也就是「近处=主台」）。
输出 /gemini/data-1/tbl50_human_all/masks/<frame_id>.npz（packed bits + 元信息）。
"""
import json
import os
import sys
import time

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human_all"
OUT = os.path.join(A, "masks")
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
LOCK = "/gemini/code/zoo/gpu_big.lock"


def hold_lock(path, wait=1800):
    import fcntl
    f = open(path, "w")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if time.time() - t0 > wait:
                print("LOCK_TIMEOUT", flush=True)
                sys.exit(2)
            time.sleep(5)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))
    have = {f[:-4] for f in os.listdir(OUT) if f.endswith(".npz")}
    todo = [r for r in rows if r["frame_id"] not in have]
    print("待 dump %d 帧（已有 %d）" % (len(todo), len(have)), flush=True)
    if not todo:
        return
    import torch
    if not torch.cuda.is_available():
        print("CUDA 不可用", flush=True)
        sys.exit(2)
    hold_lock(LOCK)
    from ultralytics import YOLO
    m = YOLO(MODEL)
    for i, r in enumerate(todo):
        p = os.path.join(A, r["img"])
        im = cv2.imread(p)
        if im is None:
            print("读不到", p, flush=True)
            continue
        H, W = im.shape[:2]
        out = m.predict(im, imgsz=960, conf=0.05, verbose=False, device=0)[0]
        if out.masks is None or len(out.masks) == 0:
            continue
        ms = out.masks.data.cpu().numpy()
        cs = out.boxes.conf.cpu().numpy()
        best = None
        for k in range(min(3, len(ms))):
            mk = ms[k]
            if mk.shape[:2] != (H, W):
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
            a = int((mk > 0.5).sum())
            if best is None or a > best[0]:
                best = (a, mk, float(cs[k]))
        if best is None:
            continue
        _a, mk, cf = best
        np.savez_compressed(os.path.join(OUT, r["frame_id"] + ".npz"),
                            mask=(mk > 0.5).astype(np.uint8), conf=cf, W=W, H=H)
        if i % 20 == 0:
            print("  %d/%d %s conf %.2f 面积 %d" % (i, len(todo), r["frame_id"], cf, int((mk > 0.5).sum())),
                  flush=True)
    print("MASKS_OK")


if __name__ == "__main__":
    main()
