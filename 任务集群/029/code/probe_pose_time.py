# -*- coding: utf-8 -*-
"""任务-029 探针：单帧 pose 计时 + 检测人数，确认瓶颈。

用法（服务器）:
  flock -w 7200 /gemini/code/zoo/gpu_big.lock \
    /gemini/code/envs/sapiens29/bin/python probe_pose_time.py --video v14.mp4 --frame 300
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

CKPT_ROOT = os.environ.get('SAPIENS_CHECKPOINT_ROOT', '/gemini/code/zoo/sapiens29/weights_root')
REPO = '/gemini/code/zoo/sapiens29/code/sapiens2'
sys.path.insert(0, os.path.join(REPO, 'sapiens/pose/tools/vis'))
sys.path.insert(0, os.path.join(REPO, 'sapiens/pose'))
sys.path.insert(0, REPO)

from sapiens.pose.models import init_model  # noqa: E402
import vis_pose  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--video', default='/gemini/data-1/videos/v14.mp4')
p.add_argument('--frame', type=int, default=300)
p.add_argument('--device', default='cuda:0')
a = p.parse_args()

cap = cv2.VideoCapture(a.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
ok, img = cap.read()
cap.release()
print('frame', a.frame, ok, img.shape, flush=True)

cfg = os.path.join(REPO, 'sapiens/pose/configs/keypoints308/shutterstock_goliath/sapiens2_1b_keypoints308_shutterstock_goliath-1024x768.py')
ckpt = os.path.join(CKPT_ROOT, 'pose/sapiens2_1b_pose.safetensors')
if not os.path.isfile(cfg):
    import glob
    cand = glob.glob(os.path.join(REPO, 'sapiens/pose/configs/**/sapiens2_1b_*1024x768*.py'), recursive=True)
    print('config candidates:', cand[:3], flush=True)
    cfg = cand[0]

t0 = time.time()
model = init_model(cfg, ckpt, device=a.device)
print(f'模型加载 {time.time()-t0:.1f}s', flush=True)

args = argparse.Namespace(device=a.device, bbox_thr=0.3, nms_thr=0.3,
                          det_checkpoint=os.path.join(CKPT_ROOT, 'detector/detr-resnet-101-dc5'))
t0 = time.time()
boxes = vis_pose._detect_persons(img, args)
print(f'检测 {len(boxes)} 人，耗时 {time.time()-t0:.2f}s', flush=True)
for i, b in enumerate(boxes[:8]):
    print(f'  #{i} {b[0]:.0f},{b[1]:.0f} -> {b[2]:.0f},{b[3]:.0f}  {b[2]-b[0]:.0f}x{b[3]-b[1]:.0f}', flush=True)

flip = bool(model.cfg.val_cfg is not None and model.cfg.val_cfg.get('flip_test', False))
print('flip_test:', flip, flush=True)

for i, bbox in enumerate(boxes[:3]):
    data_info = dict(img=img)
    data_info['bbox'] = bbox[None]
    data_info['bbox_score'] = np.ones(1, dtype=np.float32)
    t0 = time.time()
    data = model.data_preprocessor(model.pipeline(data_info))
    t1 = time.time()
    inputs = data['inputs']
    print(f'  #{i} 预处理 {t1-t0:.2f}s, input {tuple(inputs.shape)}', flush=True)
    with torch.no_grad():
        t2 = time.time()
        pred = model(inputs)
        torch.cuda.synchronize()
        t3 = time.time()
        print(f'  #{i} fp32 前向 {t3-t2:.2f}s', flush=True)
        if flip:
            t4 = time.time()
            model(inputs.flip(-1))
            torch.cuda.synchronize()
            print(f'  #{i} flip 前向 {time.time()-t4:.2f}s', flush=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            t5 = time.time()
            model(inputs)
            torch.cuda.synchronize()
            print(f'  #{i} bf16 前向 {time.time()-t5:.2f}s', flush=True)
    free, total = torch.cuda.mem_get_info()
    print(f'  #{i} 显存 free {free/1e9:.1f}/{total/1e9:.1f} GB', flush=True)
print('DONE', flush=True)
