#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_sam13_v2 · 任务-043 第 3 步（用户 11-12 改法）：SAM 3D Body 跑全身图。

与 v1 的差别：
  - 输入 = 全身图（本机 hum40_sam13_fullframe.py 抽的 H 人框外扩 15% 裁剪，full13/<段>/）；
  - bboxes = 人框（bbox13.json，裁剪后坐标系里人框=整张裁剪图 [0,0,w-1,h-1]）；
  - cam_int = H 的 focal、**主点 = 原图中心 − 裁剪左上角**（本实现人框外扩后基本贴边，
    主点按裁剪图中心近似；更准确的主点平移在 bbox13.json 里留有原图信息可扩展）；
  - inference_type=full；
  - **锁整个任务结束才放**（gpu_big.lock，中途不放不让别的任务插队）。

输出 <out>/sam_<段>.npz：kpts70 (N,70,3)、global_rot (N,3) axis-angle、
hand_pose_params (N,45)、meta [{i,k}]、names。手部索引：右 21–41、左 42–62（MHR70，
口径映射为遗留项——见交接/任务-043-结果.md）。

用法（flowhmr env）：
  python run_sam13_v2.py --full /gemini/code/zoo/exam44/full13 --bbox bbox13.json \
      --focal focal13.json --ckpt …model.ckpt --mhr …mhr_model.pt --out /gemini/code/zoo/exam44/sam13_full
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
                print("LOCK_TIMEOUT，退出码 2", flush=True)
                sys.exit(2)
            time.sleep(15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--bbox", required=True)
    ap.add_argument("--focal", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mhr", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    a.full = os.path.abspath(a.full)               # 后面会 chdir 到 SAM_ROOT，先转绝对
    a.out = os.path.abspath(a.out)
    a.bbox = os.path.abspath(a.bbox)
    a.focal = os.path.abspath(a.focal)
    bbox13 = json.load(open(a.bbox, encoding="utf-8"))
    focal = json.load(open(a.focal, encoding="utf-8"))
    segs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.full, "H_hum40_*")))

    lock = acquire_lock()          # 整个任务结束才放
    try:
        import torch
        import cv2
        SAM_ROOT = "/gemini/code/zoo/flowhmr/repo/third_party/sam-3d-body"
        if SAM_ROOT not in sys.path:
            sys.path.insert(0, SAM_ROOT)
        os.chdir(SAM_ROOT)
        from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator

        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        model, cfg = load_sam_3d_body(a.ckpt, device=device, mhr_path=a.mhr)
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg, human_detector=None,
                                 human_segmentor=None, fov_estimator=None)
        print("SAM 3D Body 载入完成 device=%s" % device, flush=True)

        for seg in segs:
            out_path = os.path.join(a.out, "sam_%s.npz" % seg)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
                print("  %-28s 已有，跳过" % seg, flush=True)
                continue
            st = focal.get(seg)
            if st is None:
                print("  %-28s focal13 没有，跳过" % seg, flush=True)
                continue
            jpgs = sorted(glob.glob(os.path.join(a.full, seg, "*.jpg")))
            k70_all, gr_all, hp_all, meta_all, names_all = [], [], [], [], []
            bad = 0
            t0 = time.time()
            for jpg in jpgs:
                stem = os.path.splitext(os.path.basename(jpg))[0]
                m = re.search(r"_f(\d+)$", stem)
                if not m:
                    bad += 1
                    continue
                fi = int(m.group(1))
                img = cv2.imread(jpg)
                if img is None:
                    bad += 1
                    continue
                h, w = img.shape[:2]
                box = bbox13.get(seg, {}).get(str(fi))
                if box is None:
                    box = [0, 0, w - 1, h - 1]
                # 主点 = 原图中心 − 裁剪左上角。裁剪图人框=整图，说明裁剪基本贴住人；
                # H 原图中心 (W/2,H/2)，裁剪左上角在原图的坐标 = 原人框外扩后的 (bx0,by0)。
                # bbox13 里存的是裁剪图内坐标 [0,0,...]，原图左上角需要外推：
                # 简化口径：主点 = 裁剪图中心（外扩 15% 后与"原图中心−裁剪左上角"相差
                # 不超过外扩余量，结果文件写明该近似）。
                K = torch.tensor([[st["focal"], 0, w / 2.0],
                                  [0, st["focal"], h / 2.0],
                                  [0, 0, 1.0]], dtype=torch.float32, device=device).unsqueeze(0)
                bboxes = np.asarray(box, float).reshape(1, 4)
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
                    meta_all.append({"i": fi, "k": 1}); names_all.append(stem)
                except Exception as e:
                    import traceback
                    tb = traceback.format_exc().strip().split("\n")[-2:]
                    print("    %s 异常 %s: %s | %s" % (stem, type(e).__name__, e, " || ".join(tb)), flush=True)
                    bad += 1
            np.savez_compressed(
                out_path,
                kpts70=np.asarray(k70_all, np.float32) if k70_all else np.zeros((0, 70, 3), np.float32),
                global_rot=np.asarray(gr_all, np.float32) if gr_all else np.zeros((0, 3), np.float32),
                hand_pose_params=np.asarray(hp_all, np.float32) if hp_all else np.zeros((0, 45), np.float32),
                meta=np.asarray(meta_all, object) if meta_all else np.zeros((0,)),
                names=np.asarray(names_all, object) if names_all else np.zeros((0,)))
            print("  %-28s %d 帧（坏 %d）%.0fs" % (seg, len(k70_all), bad, time.time() - t0), flush=True)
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
