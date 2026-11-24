#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_hamer_exam · 任务-043 第 4 步：HaMeR 在 DexYCB 变体帧上的批量推理（ks2 服务器跑）。

改编自 Claude 的 /gemini/code/zoo/hamer/out/run_hamer.py（040 十三段用的同一个推理循环），
差异只在三处：段目录名 <seq>__<hand>；meta 的 i 从文件名 _f<帧号> 取；额外存 global_orient。

- 拿 /gemini/code/zoo/gpu_big.lock（fd flock，等锁超时退出码 2，崩溃退出码 3）；
- 输入 crops 目录：/gemini/code/zoo/exam44/crops/<seq>__<hand>/<seq>__<hand>_f<帧>_<variant>.jpg
  （每张图=整图即手部裁剪，框=整图；hand 为 left 时 ViTDetDataset 自动翻转载图，输出 x 还原）；
- 输出 /gemini/code/zoo/exam44/pred/hamer/<seq>__<hand>.npz：
    joints (N,21,3) 腕相对米制、global_orient (N,3,3)（有则存）、meta [{i,k}]、names（stem）

用法（hamer env，GPU 可用时）：
  python run_hamer_exam.py --crops /gemini/code/zoo/exam44/crops --out /gemini/code/zoo/exam44/pred/hamer
"""
import argparse
import fcntl
import glob
import os
import re
import sys
import time

import numpy as np

LOCK_PATH = "/gemini/code/zoo/gpu_big.lock"
LOCK_TIMEOUT = 7200


def acquire_lock():
    lf = open(LOCK_PATH, "a")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if time.time() - t0 > 5:
                print("拿到锁（等了 %.0f 分钟）" % ((time.time() - t0) / 60), flush=True)
            return lf
        except IOError:
            if time.time() - t0 > LOCK_TIMEOUT:
                print("LOCK_TIMEOUT：等锁超 %.0fs，退出码 2" % (time.time() - t0), flush=True)
                sys.exit(2)
            time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lock = acquire_lock()
    try:
        import torch
        import cv2
        if os.path.isdir("/gemini/code/zoo/hamer/_DATA"):
            os.chdir("/gemini/code/zoo/hamer")       # HaMeR 的 _DATA 等相对路径以 repo 根为基准
        from hamer.models import load_hamer, DEFAULT_CHECKPOINT
        from hamer.datasets.vitdet_dataset import ViTDetDataset
        from hamer.utils import recursive_to

        model, model_cfg = load_hamer(DEFAULT_CHECKPOINT)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()
        print("模型载入完成 device=%s" % device, flush=True)

        segs = sorted(glob.glob(os.path.join(a.crops, "*__*")))
        os.makedirs(a.out, exist_ok=True)
        for seg_dir in segs:
            seg = os.path.basename(seg_dir)
            out_path = os.path.join(a.out, "hamer_%s.npz" % seg)
            if os.path.exists(out_path):
                print("  %-40s 已有结果，跳过" % seg, flush=True)
                continue
            hand = seg.rsplit("__", 1)[1]
            k = 1 if hand == "right" else 0
            jpgs = sorted(glob.glob(os.path.join(seg_dir, "*.jpg")))
            joints_all, go_all, meta_all, names_all = [], [], [], []
            bad = 0
            t0 = time.time()
            for jpg in jpgs:
                stem = os.path.splitext(os.path.basename(jpg))[0]
                m = re.search(r"_f(\d+)", stem)
                if not m:
                    bad += 1
                    continue
                fi = int(m.group(1))
                img = cv2.imread(jpg)
                if img is None:
                    bad += 1
                    continue
                h, w = img.shape[:2]
                boxes = np.array([[0, 0, w - 1, h - 1]], dtype=np.float64)
                right = np.array([1 if k == 1 else 0])
                ds = ViTDetDataset(model_cfg, img, boxes, right, rescale_factor=1.2)
                loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
                for batch in loader:
                    batch = recursive_to(batch, device)
                    with torch.no_grad():
                        out = model(batch)
                    j = out["pred_keypoints_3d"][0].float().cpu().numpy()
                    mult = 2.0 * float(batch["right"][0]) - 1.0
                    j[:, 0] *= mult
                    rel = j - j[0:1]
                    if not (0.03 <= float(np.linalg.norm(j[9] - j[0])) <= 0.30):
                        bad += 1                                  # 手长质量闸（照搬 040）
                        continue
                    joints_all.append(rel)
                    go = out.get("pred_mano_params", {}).get("global_orient")
                    if go is not None:
                        g = go[0].float().cpu().numpy().reshape(3, 3)
                        if k == 0:                                 # 左手还原：M·R·M
                            g = np.diag([-1.0, 1.0, 1.0]) @ g @ np.diag([-1.0, 1.0, 1.0])
                        go_all.append(g)
                    meta_all.append({"i": fi, "k": k})
                    names_all.append(stem)
            np.savez_compressed(
                out_path,
                joints=np.asarray(joints_all, np.float32) if joints_all else np.zeros((0, 21, 3), np.float32),
                global_orient=np.asarray(go_all, np.float32) if go_all else np.zeros((0, 3, 3), np.float32),
                meta=np.asarray(meta_all, object) if meta_all else np.zeros((0,)),
                names=np.asarray(names_all, object) if names_all else np.zeros((0,)))
            print("  %-40s %d 张（坏图 %d）%.0fs" % (seg, len(joints_all), bad, time.time() - t0), flush=True)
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
