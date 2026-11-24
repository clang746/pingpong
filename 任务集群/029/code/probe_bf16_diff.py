# -*- coding: utf-8 -*-
"""任务-029 探针：bf16 autocast 与 fp32 的关节点差异（同一进程，同 5 帧）。"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, '/gemini/code/zoo/sapiens29/code')
from sapiens29_run import Runner, CKPT_ROOT, MIN_BOX_RATIO, MAX_PERSONS  # noqa: E402


def pose_fp32(r, img, boxes):
    out = []
    model = r.models['pose']
    flip = bool(model.cfg.val_cfg is not None and model.cfg.val_cfg.get('flip_test', False))
    for b in boxes:
        data = model.data_preprocessor(model.pipeline(dict(img=img, bbox=b[None],
                                                           bbox_score=np.ones(1, np.float32))))
        with torch.no_grad():
            pred = model(data['inputs'])
            if flip:
                pf = model(data['inputs'].flip(-1)).flip(-1)
                pf = pf[:, model.pose_metainfo['flip_indices']]
                pred = (pred + pf) / 2.0
        out.append(pred.float())
    return out


def pose_bf16(r, img, boxes):
    out = []
    model = r.models['pose']
    flip = bool(model.cfg.val_cfg is not None and model.cfg.val_cfg.get('flip_test', False))
    for b in boxes:
        data = model.data_preprocessor(model.pipeline(dict(img=img, bbox=b[None],
                                                           bbox_score=np.ones(1, np.float32))))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(data['inputs'])
            if flip:
                pf = model(data['inputs'].flip(-1)).flip(-1)
                pf = pf[:, model.pose_metainfo['flip_indices']]
                pred = (pred + pf) / 2.0
        out.append(pred.float())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='/gemini/data-1/videos/v14.mp4')
    ap.add_argument('--frames', default='300,301,302,303,304')
    a = ap.parse_args()
    r = Runner(argparse.Namespace(device='cuda:0'))
    r.load('pose')
    vis = r.models['vis_pose']
    dargs = argparse.Namespace(device='cuda:0', bbox_thr=0.3, nms_thr=0.3,
                               det_checkpoint=os.path.join(CKPT_ROOT, 'detector/detr-resnet-101-dc5'))
    model = r.models['pose']

    cap = cv2.VideoCapture(a.video)
    diffs = []
    cur = -1
    for fi in [int(x) for x in a.frames.split(',')]:
        while cur < fi - 1:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.read(); cur = fi
        if not ok:
            continue
        boxes = vis._detect_persons(img, dargs)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        km = areas >= MIN_BOX_RATIO * img.shape[0] * img.shape[1]
        if km.any():
            boxes = boxes[km]
        if len(boxes) > MAX_PERSONS:
            boxes = boxes[np.argsort(areas)[::-1][:MAX_PERSONS]]
        p32 = pose_fp32(r, img, boxes)
        p16 = pose_bf16(r, img, boxes)
        for i, (x, y) in enumerate(zip(p32, p16)):
            d = (x - y).abs()
            diffs.append([fi, i, float(d.max()), float(d.mean())])
            print(f'f{fi} 人{i}: heatmap 最大差 {float(d.max()):.4f} 平均 {float(d.mean()):.6f}', flush=True)
    if diffs:
        arr = np.array([[d[2], d[3]] for d in diffs])
        print(f'全部 {len(diffs)} 人：最大差 中位数 {np.median(arr[:,0]):.4f}，平均差 最大 {arr[:,1].max():.6f}', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
