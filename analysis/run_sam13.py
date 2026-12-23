#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_sam13 · 任务-043 第 3 步：SAM 3D Body 逐帧跑 040 的 13 段手部 crops（ks2 服务器）。

- 拿 /gemini/code/zoo/gpu_big.lock（fd flock，超时退出码 2，崩溃退出码 3；大显存一段一把锁——
  本脚本每段拿/放一次锁）；
- detector/segmentor/fov 全部不用（crops 手部图直接给 bboxes=整图、cam_int=H 的 focal +
  裁剪图中心主点；fov_estimator=None 时 Estimator 走传入 cam_int 分支）；
- inference_type=full（任务单口径）；输出里 pred_keypoints_3d (70,3) 就是 MHR70 关节
  （本 repo 版本 outputs 已带，无需再走 issue #139 的 mhr_forward 绕法）；
- 手部索引（任务单）：右 21–41、左 42–62；
- 输出 /gemini/code/zoo/exam44/sam13/<seg>.npz：
    kpts70 (N,70,3) 相机系、global_rot (N,3,3)、hand_pose_params (N,45)、
    meta [{i,k}]、names

用法（hamer env 或 flowhmr env）：
  python run_sam13.py --crops /gemini/code/zoo/hamer/crops --focal /gemini/code/zoo/exam44/focal13.json \
      --ckpt /gemini/code/zoo/flowhmr/repo/ckpts/sam-3d-body-dinov3/model.ckpt \
      --mhr /gemini/code/zoo/flowhmr/repo/ckpts/sam-3d-body-dinov3/assets \
      --out /gemini/code/zoo/exam44/sam13 [--one H_hum40_v74_1034_1103]
"""
import argparse
import fcntl
import glob
import json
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
    ap.add_argument("--focal", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mhr", required=True, help="mhr_model.pt 文件路径")
    ap.add_argument("--out", required=True)
    ap.add_argument("--one", default=None)
    ap.add_argument("--seg-glob", default="H_hum40_*", help="crops 下段目录的 glob")
    ap.add_argument("--focal-default", type=float, default=None,
                    help="focal13.json 里没有的段用这个 focal")
    ap.add_argument("--infer", default="full", choices=["full", "hand"])
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    segs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.crops, a.seg_glob)))
    if a.one:
        segs = [a.one]
    focal = json.load(open(a.focal))

    lock = acquire_lock()
    try:
        import torch
        import cv2
        SAM_ROOT = "/gemini/code/zoo/flowhmr/repo/third_party/sam-3d-body"
        for p in (SAM_ROOT, os.path.join(SAM_ROOT, "sam_3d_body")):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.chdir(SAM_ROOT)                       # 模型相对路径/资产以 repo 根为基准
        from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator

        def to_np(x):
            """手工递归 tensor→numpy（recursive_to 的 "numpy" target 依赖包内实现，不稳）。"""
            if torch.is_tensor(x):
                return x.detach().cpu().numpy()
            if isinstance(x, dict):
                return {k: to_np(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [to_np(v) for v in x]
            return x

        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        model, model_cfg = load_sam_3d_body(a.ckpt, device=device, mhr_path=a.mhr)
        estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg,
                                       human_detector=None, human_segmentor=None, fov_estimator=None)
        print("SAM 3D Body 载入完成 device=%s" % device, flush=True)

        for seg in segs:
            out_path = os.path.join(a.out, "sam_%s.npz" % seg)
            if os.path.exists(out_path):
                print("  %-28s 已有，跳过" % seg, flush=True)
                continue
            st = focal.get(seg) or ({"focal": a.focal_default} if a.focal_default else None)
            if st is None:
                print("  %-28s focal13 里没有，跳过" % seg, flush=True)
                continue
            jpgs = sorted(glob.glob(os.path.join(a.crops, seg, "*.jpg")))
            k70_all, gr_all, hp_all, meta_all, names_all = [], [], [], [], []
            bad = 0
            t0 = time.time()
            lock_acquired_here = True
            for jpg in jpgs:
                stem = os.path.splitext(os.path.basename(jpg))[0]
                m = re.search(r"_f(\d+)_k(\d)", stem)
                if not m:
                    bad += 1
                    continue
                fi, k = int(m.group(1)), int(m.group(2))
                img = cv2.imread(jpg)
                if img is None:
                    bad += 1
                    continue
                h, w = img.shape[:2]
                K = torch.tensor([[st["focal"], 0, w / 2.0],
                                  [0, st["focal"], h / 2.0],
                                  [0, 0, 1.0]], dtype=torch.float32, device=device).unsqueeze(0)
                bboxes = np.array([[0, 0, w - 1, h - 1]], dtype=np.float64)
                try:
                    outputs = estimator.process_one_image(
                        img, bboxes=bboxes, cam_int=K,
                        bbox_thr=0.0, inference_type=a.infer)
                    # 本 repo 版本：process_one_image 直接返回已组装的 list[dict]
                    # （bbox/focal_length/pred_keypoints_3d/pred_keypoints_2d/global_rot/
                    #   hand_pose_params/…），每图一项——无需再走 pose_output["mhr"]。
                    res = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
                    k70 = np.asarray(res["pred_keypoints_3d"], float).reshape(-1, 3)
                    gr = np.asarray(res["global_rot"], float).reshape(-1)[:3]   # axis-angle 3 维
                    hp = np.asarray(res["hand_pose_params"], float).reshape(-1)
                    if not np.isfinite(k70).all():
                        bad += 1
                        continue
                    k70_all.append(k70)
                    gr_all.append(gr)
                    hp_all.append(hp)
                    meta_all.append({"i": fi, "k": k})
                    names_all.append(stem)
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc().strip().split("\n")[-3:]
                    print("    %s 异常 %s: %s | %s" % (stem, type(e).__name__, e, " || ".join(tb)), flush=True)
                    try:
                        po = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
                        print("    outputs 类型=%s 长度=%s；outputs[0] 类型=%s keys=%s"
                              % (type(outputs).__name__, len(outputs) if isinstance(outputs, (list, tuple)) else "-",
                                 type(po).__name__,
                                 list(po.keys())[:12] if hasattr(po, "keys") else str(po)[:200]), flush=True)
                    except Exception as e2:
                        print("    outputs 结构打印失败: %s" % e2, flush=True)
                    bad += 1
            np.savez_compressed(
                out_path,
                kpts70=np.asarray(k70_all, np.float32) if k70_all else np.zeros((0, 70, 3), np.float32),
                global_rot=np.asarray(gr_all, np.float32) if gr_all else np.zeros((0, 3, 3), np.float32),
                hand_pose_params=np.asarray(hp_all, np.float32) if hp_all else np.zeros((0, 45), np.float32),
                meta=np.asarray(meta_all, object) if meta_all else np.zeros((0,)),
                names=np.asarray(names_all, object) if names_all else np.zeros((0,)))
            print("  %-28s %d 帧（坏 %d）%.0fs" % (seg, len(k70_all), bad, time.time() - t0), flush=True)
            # 大显存一段一把锁：段间放锁再拿
            try:
                fcntl.flock(lock, fcntl.LOCK_UN)
            except Exception:
                pass
            lock = acquire_lock()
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
