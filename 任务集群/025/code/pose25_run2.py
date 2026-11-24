#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025：重跑 performance / wholebody，**按平台跟踪的那个人选人**。

问题：直接取第一个人（k[0]）时，performance 在 25/83 帧锁到了对面那位，
整行对比就没意义了。这里读平台 balanced 的单人骨架当锚点，
从模型返回的所有人里挑**离锚点最近**的那个。

用法（服务器）：
    XDG_CACHE_HOME=... ./venv/bin/python pose25_run2.py <frames_dir> <anchor.npz> <out_dir>
"""
import json
import os
import sys
import time

import cv2
import numpy as np


def pick_person(k, s, anchor_c):
    """从多个人里挑离锚点最近的；没有锚点就挑包围框最大的。"""
    if k.ndim == 2:
        return k, s
    best, bi = -1e18, 0
    for i in range(len(k)):
        ok = s[i] > 0.3
        if ok.sum() < 4:
            continue
        c = k[i][ok].mean(axis=0)
        if anchor_c is not None:
            sc = -float(np.linalg.norm(c - anchor_c))
        else:
            sc = float(np.prod(k[i][ok].max(axis=0) - k[i][ok].min(axis=0)))
        if sc > best:
            best, bi = sc, i
    return k[bi], s[bi]


def main(frames_dir, anchor_npz, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    import onnxruntime as ort
    dev = os.environ.get("POSE25_DEVICE", "cuda")
    if dev == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
        print("没有 CUDA provider，回退 CPU", flush=True)
        dev = "cpu"
    print("device =", dev, "providers =", ort.get_available_providers(), flush=True)
    from rtmlib import BodyWithFeet, Wholebody
    a = np.load(anchor_npz, allow_pickle=True)
    afiles = [str(x) for x in a["files"]]
    aik = {f: i for i, f in enumerate(afiles)}

    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".jpg"))
    imgs = [cv2.imread(os.path.join(frames_dir, f)) for f in files]
    print("帧 %d 张" % len(files), flush=True)

    timing = {}
    for name, mk in (("balanced", lambda: BodyWithFeet(mode="balanced",
                                                       backend="onnxruntime", device=dev)),
                     ("performance", lambda: BodyWithFeet(mode="performance",
                                                          backend="onnxruntime", device=dev)),
                     ("wholebody", lambda: Wholebody(mode="balanced",
                                                     backend="onnxruntime", device=dev))):
        t0 = time.time()
        m = mk()
        load_s = time.time() - t0
        kk, ss, per = [], [], []
        for f, im in zip(files, imgs):
            c = None
            if f in aik:
                i = aik[f]
                ok = a["scores"][i] > 0.3
                if ok.sum() >= 4:
                    c = a["kpts"][i][ok].mean(axis=0)
            t1 = time.time()
            k, s = m(im[:, :, ::-1])
            k, s = pick_person(np.asarray(k, np.float32), np.asarray(s, np.float32), c)
            per.append(time.time() - t1)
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
        timing[name] = {"load_s": round(load_s, 1),
                        "ms_per_frame_median": float(np.median(per) * 1000)}
        print("%-12s K=%3d 载入 %.1fs 中位 %.0f ms/帧"
              % (name, K, load_s, timing[name]["ms_per_frame_median"]), flush=True)

    with open(os.path.join(out_dir, "timing2.json"), "w") as f:
        json.dump(timing, f, indent=1)
    print("写出 %s" % out_dir)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
