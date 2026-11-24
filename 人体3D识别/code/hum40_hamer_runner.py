#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HaMeR 批量推理（ks2 侧）：吃 hum40_hamer.py 裁好的手部 jpg，出 21 点腕相对坐标。

- 拿 /gemini/code/zoo/gpu_big.lock（fd flock，等锁超时退出码 2，崩溃退出码 3）；
- 左手（k=0）：ViTDetDataset 按 right=0 自动翻转载图，输出 x 再乘 -1 还原；
- 质量闸：手长（腕→中指尖）0.03–0.30 m 才算有效，不合理的帧在本地 attach 阶段被丢弃。

用法：
  python out/run_hamer.py --crops /gemini/code/zoo/hamer/crops --out /gemini/code/zoo/hamer/hamer_out
"""
import argparse
import fcntl
import glob
import os
import sys
import time

import numpy as np

LOCK_PATH = "/gemini/code/zoo/gpu_big.lock"
LOCK_TIMEOUT = 7200  # 等 GPU 锁最多 2 小时；超时退出码 2（不许因为等锁就收工）


def acquire_lock():
    lf = open(LOCK_PATH, "a")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            wait = time.time() - t0
            if wait > 5:
                print("拿到锁（等了 %.0f 分钟）" % (wait / 60), flush=True)
            return lf
        except IOError:
            if time.time() - t0 > LOCK_TIMEOUT:
                print("LOCK_TIMEOUT：%s 等锁超 %.0fs，退出码 2" % (LOCK_PATH, LOCK_TIMEOUT),
                      flush=True)
                sys.exit(2)
            if int(time.time() - t0) % 300 == 0:
                print("锁被占，继续等（已 %.0f 分钟）" % ((time.time() - t0) / 60), flush=True)
            time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()

    lock = acquire_lock()
    try:
        import torch
        import cv2
        from hamer.models import load_hamer, DEFAULT_CHECKPOINT
        from hamer.datasets.vitdet_dataset import ViTDetDataset
        from hamer.utils import recursive_to

        model, model_cfg = load_hamer(DEFAULT_CHECKPOINT)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()
        print("模型载入完成 device=%s" % device, flush=True)

        segs = sorted(glob.glob(os.path.join(a.crops, "H_hum40_*")))
        os.makedirs(a.out, exist_ok=True)
        for seg_dir in segs:
            seg = os.path.basename(seg_dir)
            out_path = os.path.join(a.out, "hamer_%s.npz" % seg)
            if os.path.exists(out_path):
                print("  %-28s 已有结果，跳过" % seg, flush=True)
                continue
            jpgs = sorted(glob.glob(os.path.join(seg_dir, "*.jpg")))
            joints_all, meta_all, names_all = [], [], []
            t0 = time.time()
            bad = 0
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
                ds = ViTDetDataset(model_cfg, img, boxes, right, rescale_factor=1.2)
                loader = torch.utils.data.DataLoader(ds, batch_size=1,
                                                     shuffle=False, num_workers=0)
                for batch in loader:
                    batch = recursive_to(batch, device)
                    with torch.no_grad():
                        out = model(batch)
                    j = out["pred_keypoints_3d"][0].float().cpu().numpy()
                    mult = 2.0 * float(batch["right"][0]) - 1.0
                    j[:, 0] *= mult                        # 左手还原镜像
                    rel = j - j[0:1]                       # 腕原点
                    joints_all.append(rel)
                    meta_all.append({"i": int(stem.rsplit("_f", 1)[1].split("_")[0]),
                                     "k": k})
                    names_all.append(stem)
            np.savez_compressed(
                out_path,
                joints=np.asarray(joints_all, np.float32) if joints_all else np.zeros((0, 21, 3), np.float32),
                meta=np.asarray(meta_all, object) if meta_all else np.zeros((0,)),
                names=np.asarray(names_all, object) if names_all else np.zeros((0,)))
            print("  %-28s %d 张（坏图 %d）%.0fs" % (seg, len(joints_all), bad,
                                                    time.time() - t0), flush=True)
        print("ALL_DONE", flush=True)
        return 0
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("CRASH: %s: %s" % (type(e).__name__, e), flush=True)
        return 3
    finally:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
