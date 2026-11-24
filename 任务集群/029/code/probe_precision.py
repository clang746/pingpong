# -*- coding: utf-8 -*-
"""任务-029 探针：同一帧、同一个人，测 fp32 / autocast-bf16 / half 三种精度下的前向耗时。

用法：
  flock -w 7200 /gemini/code/zoo/gpu_big.lock python probe_precision.py
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, '/gemini/code/zoo/sapiens29/code')
from sapiens29_run import Runner, CKPT_ROOT  # noqa: E402


def bench(fn, n=3):
    fn()  # 预热
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default='/gemini/data-1/videos/v14.mp4')
    ap.add_argument('--frame', type=int, default=320)
    a = ap.parse_args()

    print('TF32 matmul:', torch.backends.cuda.matmul.allow_tf32,
          'cudnn:', torch.backends.cudnn.allow_tf32, flush=True)
    r = Runner(argparse.Namespace(device='cuda:0'))
    t0 = time.time(); r.load('pose'); print(f'加载 {time.time()-t0:.0f}s', flush=True)
    model = r.models['pose']
    vis = r.models['vis_pose']
    dargs = argparse.Namespace(device='cuda:0', bbox_thr=0.3, nms_thr=0.3,
                               det_checkpoint=os.path.join(CKPT_ROOT, 'detector/detr-resnet-101-dc5'))

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, img = cap.read(); cap.release()
    boxes = vis._detect_persons(img, dargs)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    b = boxes[int(np.argmax(areas))]

    data = model.data_preprocessor(model.pipeline(dict(img=img, bbox=b[None],
                                                       bbox_score=np.ones(1, np.float32))))
    x = data['inputs']
    print('input', tuple(x.shape), x.dtype, 'free', round(torch.cuda.mem_get_info()[0] / 1e9, 1), 'GB', flush=True)

    with torch.no_grad():
        print(f'fp32          {bench(lambda: model(x)):.2f}s', flush=True)

        def bf():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return model(x)
        print(f'autocast bf16 {bench(bf):.2f}s', flush=True)

        model16 = model.half()
        x16 = x.half()
        print(f'fp16 权重+输入 {bench(lambda: model16(x16)):.2f}s', flush=True)

        # 精度对比（关键点最大差，像素）
        p32 = model(x)
        p16 = model16(x16).float()
        print('fp16 vs fp32 输出最大差', float((p32 - p16).abs().max()), flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
