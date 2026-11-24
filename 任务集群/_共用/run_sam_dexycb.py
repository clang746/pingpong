#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_sam_dexycb · 任务-043 第 4 步：SAM 3D Body 在 DexYCB 整帧上的推理（ks2 服务器）。

与 13 段版的差别（用户 11-12 拍板）：SAM 是全身模型，喂裁手小图用不上「手朝向受整条
胳膊约束」的价值——所以喂 **DexYCB 整帧**（color_*.jpg 640×480 原图不裁），
bboxes=labels 真值框（prep/gt.npz 的 box），cam_int=836 内参整帧口径
（fx/fy/ppx/ppy，主点即画面内参中心，无裁剪偏移）。inference_type=full。

锁：整个任务结束才放（gpu_big.lock）。
输出 pred/sam_dexycb/sam_<seq>__right.npz：kpts70 (N,70,3)、global_rot (N,3) axis-angle、
hand_pose_params (N,45)、meta [{i,k}]、names。

用法（flowhmr env）：
  python run_sam_dexycb.py --prep /gemini/code/zoo/exam44/prep \
      --ckpt /gemini/code/zoo/flowhmr/repo/ckpts/sam-3d-body-dinov3/model.ckpt \
      --mhr /gemini/code/zoo/flowhmr/repo/ckpts/sam-3d-body-dinov3/assets/mhr_model.pt \
      --out /gemini/code/zoo/exam44/pred/sam_dexycb
"""
import argparse
import fcntl
import json
import os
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
                print("LOCK_TIMEOUT，退出码 2", flush=True)
                sys.exit(2)
            time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mhr", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    lock = acquire_lock()
    try:
        import torch
        import cv2
        SAM_ROOT = "/gemini/code/zoo/flowhmr/repo/third_party/sam-3d-body"
        for p in (SAM_ROOT,):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.chdir(SAM_ROOT)
        from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator

        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        model, cfg = load_sam_3d_body(a.ckpt, device=device, mhr_path=a.mhr)
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg, human_detector=None,
                                 human_segmentor=None, fov_estimator=None)
        print("SAM 3D Body 载入完成 device=%s" % device, flush=True)

        gt = np.load(os.path.join(a.prep, "gt.npz"), allow_pickle=True)
        N = len(gt["seq"])
        k70_all, gr_all, hp_all, meta_all, names_all = [], [], [], [], []
        bad = 0
        t0 = time.time()
        for n in range(N):
            seq = str(gt["seq"][n]); fi = int(gt["frame"][n])
            out_path = os.path.join(a.out, "sam_%s__right.npz" % seq)
            # 每段独立 npz：攒内存太占——改为按段即时落盘
            img_path = str(gt["img"][n])
            if not os.path.isabs(img_path):
                img_path = os.path.join("/gemini/code/zoo/exam44", img_path)
            box = np.asarray(gt["box"][n], float).reshape(-1)
            img = cv2.imread(img_path)
            if img is None:
                bad += 1
                continue
            h, w = img.shape[:2]
            K = torch.tensor([[616.640869140625, 0, 308.548095703125],
                              [0, 616.2581787109375, 248.52310180664062],
                              [0, 0, 1.0]], dtype=torch.float32, device=device).unsqueeze(0)
            bboxes = box.reshape(1, 4)
            try:
                outputs = est.process_one_image(img, bboxes=bboxes, cam_int=K,
                                                bbox_thr=0.0, inference_type="full")
                res = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
                k70 = np.asarray(res["pred_keypoints_3d"], float).reshape(-1, 3)
                gr = np.asarray(res["global_rot"], float).reshape(-1)[:3]
                hp = np.asarray(res["hand_pose_params"], float).reshape(-1)
                if not np.isfinite(k70).all():
                    bad += 1
                    continue
                k70_all.append(k70); gr_all.append(gr); hp_all.append(hp)
                meta_all.append({"i": fi, "k": 1}); names_all.append("%s_f%06d" % (seq, fi))
            except Exception as e:
                import traceback
                tb = traceback.format_exc().strip().split("\n")[-2:]
                print("  %s#%d 异常 %s: %s | %s" % (seq, fi, type(e).__name__, e, " || ".join(tb)), flush=True)
                bad += 1
            # 段结束（下一帧 seq 变了或最后）→ 落盘
            nxt = gt["seq"][n + 1] if n + 1 < N else None
            if str(nxt) != seq:
                np.savez_compressed(
                    os.path.join(a.out, "sam_%s__right.npz" % seq),
                    kpts70=np.asarray(k70_all, np.float32),
                    global_rot=np.asarray(gr_all, np.float32),
                    hand_pose_params=np.asarray(hp_all, np.float32),
                    meta=np.asarray(meta_all, object), names=np.asarray(names_all, object))
                print("  %-28s %d 帧（坏 %d 累计）%.0fs" % (seq, len(k70_all), bad, time.time() - t0), flush=True)
                k70_all, gr_all, hp_all, meta_all, names_all = [], [], [], [], []
        print("ALL_DONE 坏 %d" % bad, flush=True)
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
