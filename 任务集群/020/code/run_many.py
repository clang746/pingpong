#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-020：一次载入 4D-Humans、连续跑多段片段（放服务器自己的目录，不改 tools/）。

逐帧处理那一段和 `tools/run_video_batch.py` 的 main() 完全一样，只是把「载入模型」
挪到循环外面 —— 每段单独跑要 55 秒载模型，63 段就白等一小时。

用法：python run_many.py <clips_dir> <out_dir> [batch]
"""
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "/gemini/code/4D-Humans/tools")
import run_video_batch as rv            # noqa: E402  只借它的函数，不跑它的 main


def process(model, cfg, dev, video, kpz, out, batch=16):
    d = np.load(kpz)
    kpts, scores, frames = d["kpts"], d["scores"], d["frames"]

    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    imgs = {}
    for i in range(min(n, len(frames))):
        ok, img = cap.read()
        if not ok:
            break
        imgs[i] = img
    cap.release()

    focal = float(os.environ.get("REAL_FOCAL", 0))
    J, CAM, BOX, IMG, T = [], [], [], [], []
    n_nofire = 0
    t0 = time.time()
    keys = sorted(imgs)
    for s in range(0, len(keys), batch):
        chunk = keys[s:s + batch]
        samples = []
        for i in chunk:
            bx = rv.person_box(kpts[i], scores[i])
            if not np.isfinite(bx).all():
                samples.append(None)
                continue
            ds = rv.ViTDetDataset(cfg, imgs[i][:, :, ::-1].copy(),
                                  np.array([bx], np.float32), train=False)
            samples.append(ds[0])
        good = [(i, sm) for i, sm in zip(chunk, samples) if sm is not None]
        n_nofire += len(chunk) - len(good)
        if not good:
            continue
        b = torch.utils.data.default_collate([sm for _, sm in good])
        b = rv.recursive_to(b, dev)
        with torch.no_grad():
            o = model(b)
        ct = rv.cam_crop_to_full(
            o["pred_cam"], b["box_center"], b["box_size"], b["img_size"],
            focal if focal else cfg.EXTRA.FOCAL_LENGTH / cfg.MODEL.IMAGE_SIZE * b["img_size"].max())
        for k, (i, _) in enumerate(good):
            J.append((o["pred_keypoints_3d"][k] + ct[k]).cpu().numpy().astype(np.float32))
            CAM.append(o["pred_cam"][k].cpu().numpy().astype(np.float32))
            BOX.append(np.array([b["box_center"][k, 0].item(), b["box_center"][k, 1].item(),
                                 b["box_size"][k].item()], np.float32))
            IMG.append(np.array([b["img_size"][k, 0].item(), b["img_size"][k, 1].item()],
                                np.float32))
            T.append(float(frames[i] / fps_src))

    el = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    np.savez(out, joints3d=np.stack(J), cam=np.stack(CAM), box=np.stack(BOX),
             img_size=np.stack(IMG), t=np.array(T), fps=fps_src, focal=float(focal),
             n_frames=len(keys), n_nofire=n_nofire, sec=el, fps_run=len(J) / el,
             peak_gb=peak)
    return len(J), el, n_nofire, peak


def main(root, out_dir, batch=16):
    os.makedirs(out_dir, exist_ok=True)
    model, cfg = rv.load_hmr2(rv.DEFAULT_CHECKPOINT)
    dev = torch.device("cuda")
    model = model.to(dev).eval()
    print("模型载入完成", flush=True)

    clips = sorted(glob.glob(os.path.join(root, "*.mp4")))
    t_start = time.time()
    ok = fail = 0
    for f in clips:
        base = os.path.basename(f)[:-4]
        out = os.path.join(out_dir, base + "_3d.npz")
        if os.path.exists(out):
            continue
        kpz = os.path.join(root, base + "_kp.npz")
        try:
            n, el, nofire, peak = process(model, cfg, dev, f, kpz, out, batch)
            ok += 1
            print("%-12s %3d 帧 / %5.1f 秒 / %.1f 帧每秒 / 锁不到人 %d / 显存 %.2f GB"
                  % (base, n, el, n / max(el, 1e-6), nofire, peak), flush=True)
        except Exception as e:
            fail += 1
            print("%-12s 失败：%s" % (base, e), flush=True)
    print("完成 %d 段，失败 %d 段，总用时 %.1f 秒" % (ok, fail, time.time() - t_start))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
