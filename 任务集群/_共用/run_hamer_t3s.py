# -*- coding: utf-8 -*-
"""T3Set 用手部裁剪跑 HaMeR（服务器侧，通用目录名）。

跟 Claude 的 out/run_hamer.py 一样的推理与质量闸，只是段目录名不限定 H_hum40_*，
每张 jpg 名字末尾 _k<0|1> 决定左右手。

用法：
  python run_hamer_t3s.py --crops /gemini/code/zoo/exam44/t3s_crops --out /gemini/code/zoo/exam44/t3s_hamer
"""
import argparse
import fcntl
import glob
import os
import sys
import time

import numpy as np

LOCK = "/gemini/code/zoo/gpu_big.lock"


def acquire():
    lf = open(LOCK, "a")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lf
        except IOError:
            if time.time() - t0 > 7200:
                print("LOCK_TIMEOUT", flush=True)
                sys.exit(2)
            time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lock = acquire()
    try:
        import torch
        import cv2
        from hamer.models import load_hamer, DEFAULT_CHECKPOINT
        from hamer.datasets.vitdet_dataset import ViTDetDataset
        from hamer.utils import recursive_to
        model, cfg = load_hamer(DEFAULT_CHECKPOINT)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(dev).eval()
        print("模型载入完成 device=%s" % dev, flush=True)
        segs = sorted(d for d in os.listdir(a.crops) if os.path.isdir(os.path.join(a.crops, d)))
        for seg in segs:
            op = os.path.join(a.out, "hamer_%s.npz" % seg)
            if os.path.exists(op) and os.path.getsize(op) > 10000:
                print("  %-40s 已有，跳过" % seg, flush=True)
                continue
            jpgs = sorted(glob.glob(os.path.join(a.crops, seg, "*.jpg")))
            J, meta, names = [], [], []
            bad = 0
            t0 = time.time()
            for jpg in jpgs:
                stem = os.path.splitext(os.path.basename(jpg))[0]
                k = int(stem.rsplit("_k", 1)[1])
                img = cv2.imread(jpg)
                if img is None:
                    bad += 1
                    continue
                h, w = img.shape[:2]
                boxes = np.array([[0, 0, w - 1, h - 1]], dtype=np.float64)
                right = np.array([1 if k == 1 else 0])
                ds = ViTDetDataset(cfg, img, boxes, right, rescale_factor=1.2)
                for batch in torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0):
                    batch = recursive_to(batch, dev)
                    with torch.no_grad():
                        out = model(batch)
                    j = out["pred_keypoints_3d"][0].float().cpu().numpy()
                    j[:, 0] *= 2.0 * float(batch["right"][0]) - 1.0
                    fi = int(stem.rsplit("_f", 1)[1].split("_")[0])
                    J.append(j - j[0:1]); meta.append({"i": fi, "k": k}); names.append(stem)
            np.savez_compressed(op,
                                joints=np.asarray(J, np.float32) if J else np.zeros((0, 21, 3), np.float32),
                                meta=np.asarray(meta, object) if meta else np.zeros((0,)),
                                names=np.asarray(names, object) if names else np.zeros((0,)))
            print("  %-40s %d 张（坏 %d）%.0fs" % (seg, len(J), bad, time.time() - t0), flush=True)
        print("ALL_DONE", flush=True)
    finally:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        except Exception:
            pass


if __name__ == "__main__":
    main()
