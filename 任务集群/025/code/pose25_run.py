#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 2/3 步（b）：在一批整帧上跑多个 rtmlib 骨架模型（服务器端）。

用法（服务器）：
    XDG_CACHE_HOME=/gemini/code/pps025/cache ./venv/bin/python pose25_run.py <frames_dir> <out_dir>

产出：
    <out_dir>/<model>.npz     kpts (N,K,2) / scores (N,K) / files
    <out_dir>/timing.json     每张每模型的耗时、输入尺寸
"""
import json
import os
import sys
import time

import cv2
import numpy as np


DEVICE = os.environ.get("POSE25_DEVICE", "cpu")


def build(name):
    import onnxruntime as ort
    dev = DEVICE if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    from rtmlib import BodyWithFeet, Wholebody
    if name == "balanced":
        return BodyWithFeet(mode="balanced", backend="onnxruntime", device=dev)
    if name == "performance":
        return BodyWithFeet(mode="performance", backend="onnxruntime", device=dev)
    if name == "wholebody":
        return Wholebody(mode="balanced", backend="onnxruntime", device=dev)
    raise ValueError(name)


def main(frames_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    imgs = []
    for f in files:
        im = cv2.imread(os.path.join(frames_dir, f))
        imgs.append(im)
    print("帧 %d 张" % len(files), flush=True)

    timing = {}
    for name in ("balanced", "performance", "wholebody"):
        t0 = time.time()
        m = build(name)
        load_s = time.time() - t0
        kk, ss, per = [], [], []
        for f, im in zip(files, imgs):
            t1 = time.time()
            try:
                k, s = m(im[:, :, ::-1])
                k = np.asarray(k, dtype=np.float32)
                s = np.asarray(s, dtype=np.float32)
                if k.ndim == 3:
                    k, s = k[0], s[0]
            except Exception as e:
                print("  %s %s 失败：%s" % (name, f, e), flush=True)
                k = np.zeros((0, 2), np.float32)
                s = np.zeros((0,), np.float32)
            per.append(round(time.time() - t1, 3))
            kk.append(k)
            ss.append(s)
        K = max(x.shape[0] for x in kk)
        kpts = np.zeros((len(kk), K, 2), np.float32)
        scores = np.zeros((len(kk), K), np.float32)
        for i, (k, s) in enumerate(zip(kk, ss)):
            kpts[i, :len(k)] = k
            scores[i, :len(s)] = s
        np.savez(os.path.join(out_dir, "%s.npz" % name), kpts=kpts, scores=scores,
                 files=np.array(files))
        timing[name] = {"load_s": round(load_s, 2), "n_kpts": int(K),
                        "ms_per_frame_median": float(np.median(per) * 1000),
                        "ms_per_frame_p90": float(np.percentile(per, 90)),
                        "fps": round(len(files) / max(sum(per), 1e-6), 2)}
        print("%-12s K=%3d 载入 %.1fs  中位 %.0f ms/帧  %.1f 帧/秒"
              % (name, K, load_s, timing[name]["ms_per_frame_median"],
                 timing[name]["fps"]), flush=True)

    import rtmlib
    timing["_meta"] = {"rtmlib": getattr(rtmlib, "__version__", "?"),
                       "frames": len(files)}
    with open(os.path.join(out_dir, "timing.json"), "w") as f:
        json.dump(timing, f, ensure_ascii=False, indent=1)
    print("写出 %s" % out_dir)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
