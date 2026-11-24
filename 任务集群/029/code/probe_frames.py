# -*- coding: utf-8 -*-
"""任务-029 探针：逐帧逐人计时，找出"某些帧特别慢"的原因。

用法：
  flock -w 7200 /gemini/code/zoo/gpu_big.lock python probe_frames.py --frames 320,321,322
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, '/gemini/code/zoo/sapiens29/code')
from sapiens29_run import Runner, MIN_BOX_RATIO, MAX_PERSONS, CKPT_ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='/gemini/data-1/videos/v14.mp4')
    ap.add_argument('--frames', default='318,319,320,321,322,325,330')
    ap.add_argument('--det-thr', type=float, default=0.3)
    a = ap.parse_args()
    want = [int(x) for x in a.frames.split(',')]

    r = Runner(argparse.Namespace(device='cuda:0'))
    t0 = time.time()
    r.load('pose')
    print(f'模型加载 {time.time()-t0:.1f}s', flush=True)
    vis = r.models['vis_pose']
    args = argparse.Namespace(device='cuda:0', bbox_thr=0.3, nms_thr=0.3,
                              det_checkpoint=os.path.join(CKPT_ROOT, 'detector/detr-resnet-101-dc5'))
    r.models['pose_args'] = args

    cap = cv2.VideoCapture(a.video)
    cur = -1
    for fi in want:
        if fi <= cur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); cur = fi - 1
        while cur < fi - 1:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.read(); cur = fi
        if not ok:
            print(f'f{fi} 读不出来', flush=True)
            continue
        t0 = time.time()
        boxes = vis._detect_persons(img, args)
        tdet = time.time() - t0
        h, w = img.shape[:2]
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        keep = areas >= MIN_BOX_RATIO * w * h
        nb = int(keep.sum())
        boxes2 = boxes[keep] if nb else boxes
        areas2 = areas[keep] if nb else areas
        if len(boxes2) > MAX_PERSONS:
            order = np.argsort(areas2)[::-1][:MAX_PERSONS]
            boxes2 = boxes2[order]
        print(f'f{fi}: 检出 {len(boxes)} 人（≥1%面积 {nb} 人），实际送模型 {len(boxes2)} 人，检测 {tdet:.2f}s', flush=True)
        for i, b in enumerate(boxes2):
            data = r.models['pose'].data_preprocessor(
                r.models['pose'].pipeline(dict(img=img, bbox=b[None],
                                               bbox_score=np.ones(1, np.float32))))
            inputs = data['inputs']
            t1 = time.time()
            with torch.no_grad():
                p = r.models['pose'](inputs)
                torch.cuda.synchronize()
            t2 = time.time()
            free, total = torch.cuda.mem_get_info()
            print(f'   #{i} 框 {b[2]-b[0]:.0f}x{b[3]-b[1]:.0f} px, input {tuple(inputs.shape)} '
                  f'前向 {t2-t1:.2f}s, free {free/1e9:.1f} GB', flush=True)
            del data, inputs, p
            torch.cuda.empty_cache()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
