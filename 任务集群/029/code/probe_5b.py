# -*- coding: utf-8 -*-
"""任务-029 第 6 步（可选）：Sapiens2 5B pose 能不能塞进 22 GB 卡。

做法：权重先在 CPU 上加载（20.5 GB fp32）→ 转 bfloat16（约 10 GB）→ 进卡。
跑 v14 的 30 帧（frame 300-329），记峰值显存、速度，并与 1B 在同帧的
结果比像素差（同一帧取与 1B 平台人物框 IoU 最大的人）。

用法：
  flock -w 7200 /gemini/code/zoo/gpu_big.lock python probe_5b.py
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, '/gemini/code/zoo/sapiens29/code')
from sapiens29_run import Runner, CKPT_ROOT, SAPIENS2_ROOT, CONFIG, MIN_BOX_RATIO, MAX_PERSONS  # noqa: E402

CKPT_5B = "/gemini/code/zoo/sapiens29/weights/sapiens2-pose-5b/sapiens2_5b_pose.safetensors"
VIDEO = '/gemini/data-1/videos/v14.mp4'
NPZ_1B = '/gemini/code/zoo/sapiens29/outputs/v14/pose308.npz'
N_FRAMES = 30


def main():
    t00 = time.time()
    from sapiens.pose.models import init_model
    from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
    import vis_pose

    cfg = os.path.join(SAPIENS2_ROOT, 'sapiens/pose/configs/keypoints308/shutterstock_goliath_3po/sapiens2_5b_keypoints308_shutterstock_goliath_3po-1024x768.py')  # 5B 用 5B 的 config
    print('CPU 上加载 5B（20.5 GB，共享盘会慢）...', flush=True)
    t0 = time.time()
    m = init_model(cfg, CKPT_5B, device='cpu')
    print(f'CPU 加载 {time.time()-t0:.0f}s', flush=True)

    t0 = time.time()
    m = m.to(torch.bfloat16)
    print(f'转 bf16 {time.time()-t0:.0f}s', flush=True)

    t0 = time.time()
    m = m.to('cuda').eval()
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    print(f'进卡 {time.time()-t0:.0f}s，显存 free {free/1e9:.1f}/{total/1e9:.1f} GB', flush=True)

    m.pose_metainfo = parse_pose_metainfo(
        dict(from_file=os.path.join(SAPIENS2_ROOT, 'sapiens/pose/configs/_base_/keypoints308.py')))
    ct = m.cfg.codec.pop('type')
    m.codec = UDPHeatmap(**m.cfg.codec)

    # 检测器（1B 那套 DETR，复用）
    dargs = argparse.Namespace(device='cuda:0', bbox_thr=0.3, nms_thr=0.3,
                               det_checkpoint=os.path.join(CKPT_ROOT, 'detector/detr-resnet-101-dc5'))
    vis_pose._get_detector('cuda:0', dargs.det_checkpoint)

    z1 = np.load(NPZ_1B, allow_pickle=True)
    f1 = z1['frame_idx']; pidx1 = z1['player_idx']; bb1 = z1['bbox']; kp1 = z1['kpts']

    cap = cv2.VideoCapture(VIDEO)
    cur = -1
    times, diffs = [], []
    torch.cuda.reset_peak_memory_stats()
    flip = bool(m.cfg.val_cfg is not None and m.cfg.val_cfg.get('flip_test', False))
    print('flip_test:', flip, flush=True)

    for fi in range(300, 300 + N_FRAMES):
        while cur < fi - 1:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.read(); cur = fi
        if not ok:
            continue
        t0 = time.time()
        boxes = vis_pose._detect_persons(img, dargs)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        km = areas >= MIN_BOX_RATIO * img.shape[0] * img.shape[1]
        if km.any():
            boxes = boxes[km]
        if len(boxes) > MAX_PERSONS:
            boxes = boxes[np.argsort(areas)[::-1][:MAX_PERSONS]]

        # 与 1B 的平台人物框比 IoU，取最像的那个人
        j = int(np.argmin(np.abs(f1 - fi)))
        ref = bb1[j][pidx1[j]] if pidx1[j] >= 0 else bb1[j][0]

        def iou(a, b):
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            return inter / max(ua, 1e-6)

        best, bi = -1, None
        for i, b in enumerate(boxes):
            v = iou(b, ref)
            if v > best:
                best, bi = v, b

        data = m.data_preprocessor(m.pipeline(dict(img=img, bbox=bi[None],
                                                   bbox_score=np.ones(1, np.float32))))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            pred = m(data['inputs'])
            if flip:
                pf = m(data['inputs'].flip(-1)).flip(-1)
                pf = pf[:, m.pose_metainfo['flip_indices']]
                pred = (pred + pf) / 2.0
        pred = pred.float().cpu().numpy()
        kp5, _ = m.codec.decode(pred[0])
        meta = data['data_samples']['meta']
        kp5 = kp5[0] / meta['input_size'] * meta['bbox_scale'] + meta['bbox_center'] - 0.5 * meta['bbox_scale']

        ref_kp = kp1[j][pidx1[j]]
        d = np.linalg.norm(kp5 - ref_kp, axis=1)
        d = d[np.isfinite(d)]
        diffs.append(float(np.median(d)))
        dt = time.time() - t0
        times.append(dt)
        if len(times) % 10 == 0:
            print(f'{len(times)}/{N_FRAMES} 帧，本帧 {dt:.2f}s', flush=True)
    cap.release()

    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f'== 5B 结果：{len(times)} 帧，平均 {np.mean(times):.2f} s/帧（含检测+flip）')
    print(f'== 峰值显存 {peak:.2f} GB；与 1B 同帧同人的 308 点像素差中位数：'
          f'全部帧的中位数 {np.median(diffs):.1f} px（各帧 {["%.0f" % x for x in diffs[:10]]}...）')
    print(f'== 总用时 {time.time()-t00:.0f}s')
    print('DONE_5B', flush=True)


if __name__ == '__main__':
    main()
