# -*- coding: utf-8 -*-
"""任务-048 第 2 步：RacketVision 先在公开数据（OpenTTGames）上试。

在服务器上跑（公开数据，允许看图）。每场取一段，每 stride 帧跑一次检测+5点+红黑判别。

用法（服务器）：
  python hum48_racket_pub.py --arch /gemini/code/zoo/rv48/RacketVision/source/RacketPose \
      --out /gemini/code/zoo/rv48/out --matches game_1 game_2 test_4 \
      --start 60 --span 120 --stride 4 --workers 8 --viz 30

输出：<out>/pub_<match>.json  每帧一条；<out>/viz/*.jpg  抽查图（带框和点）
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np


def grab(cap, frame, cache):
    if cache['last'] is None or frame < cache['last']:
        start = max(0, frame - 10)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        cache['last'] = start
    while cache['last'] < frame:
        ok, _ = cap.read()
        if not ok:
            return None
        cache['last'] += 1
    ok, img = cap.read()
    if not ok:
        return None
    cache['last'] += 1
    return img


def work(args):
    """一个进程处理一段帧区间。"""
    (video, f0, f1, stride, arch, cat, ckpt) = args
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hum48_racket_lib as L

    det, pose = L.load_models(arch, device='cpu',
                              det_ckpt=os.path.join(ckpt, 'epoch_300.pth') if ckpt else None,
                              pose_ckpt=os.path.join(ckpt, 'best_PCK_epoch_90.pth') if ckpt else None)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return []
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    cache = {'last': f0}
    out = []
    f = f0
    while f < f1:
        img = grab(cap, f, cache)
        if img is None:
            break
        if (f - f0) % stride == 0:
            racks = L.predict(det, pose, img, cat_id=cat)
            out.append({'frame': int(f),
                        'racks': [{k: v for k, v in r.items() if k != 'poly'} | {'poly': r['poly']}
                                  for r in racks]})
        f += 1
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True)
    ap.add_argument('--raw', default='/gemini/data-1/openttgames')
    ap.add_argument('--out', required=True)
    ap.add_argument('--matches', nargs='+', default=['game_1', 'game_2', 'test_4'])
    ap.add_argument('--start', type=float, default=60.0)
    ap.add_argument('--span', type=float, default=120.0)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--viz', type=int, default=30, help='保存多少张抽查图（0=不存）')
    ap.add_argument('--cat', type=int, default=1, help='1=tabletennis')
    ap.add_argument('--ckpt-dir', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    viz_dir = os.path.join(a.out, 'viz')
    if a.viz:
        os.makedirs(viz_dir, exist_ok=True)

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    for match in a.matches:
        video = os.path.join(a.raw, match + '.mp4')
        if not os.path.exists(video):
            print('  跳过 %s：视频不在' % match)
            continue
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 120.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        f0 = int(a.start * fps)
        f1 = min(n, int((a.start + a.span) * fps))
        jobs = []
        W = max(1, a.workers)
        per = (f1 - f0) // W + 1
        for i in range(W):
            s = f0 + i * per
            e = min(f1, s + per)
            if s < e:
                jobs.append((video, s, e, a.stride, a.arch, a.cat, a.ckpt_dir))
        t0 = time.time()
        got = []
        if W == 1:
            for j in jobs:
                got.extend(work(j))
        else:
            with ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context('spawn')) as ex:
                for r in ex.map(work, jobs):
                    got.extend(r)
        got.sort(key=lambda x: x['frame'])
        dt = time.time() - t0
        nframe = len(got)
        nwith = sum(1 for g in got if g['racks'])
        nrack = sum(len(g['racks']) for g in got)
        res = {'match': match, 'fps': fps, 'video_frames': n,
               'range': [f0, f1], 'stride': a.stride,
               'frames_processed': nframe, 'frames_with_racket': nwith,
               'rackets_total': nrack, 'seconds': dt,
               'records': got}
        with open(os.path.join(a.out, 'pub_%s.json' % match), 'w') as fh:
            json.dump(res, fh)
        print('%s: %d 帧（%d-%d，每 %d 帧取 1）检出 %d 帧（%.1f%%），共 %d 把，用时 %.1f 分钟'
              % (match, nframe, f0, f1, a.stride, nwith,
                 100.0 * nwith / max(1, nframe), nrack, dt / 60), flush=True)

        # 抽查图：均匀抽 viz 张（有检出的）
        if a.viz:
            import hum48_racket_lib as L
            cand = [g for g in got if g['racks']]
            if cand:
                idx = np.linspace(0, len(cand) - 1, min(a.viz, len(cand))).astype(int)
                cap = cv2.VideoCapture(video)
                cache = {'last': None}
                for k in idx:
                    g = cand[k]
                    img = grab(cap, g['frame'], cache)
                    if img is None:
                        continue
                    im = L.draw(img, g['racks'], '%s f=%d' % (match, g['frame']))
                    cv2.imwrite(os.path.join(viz_dir, '%s_%06d.jpg' % (match, g['frame'])),
                                im, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    # 再存一张以这把拍子为中心的 480×480 原尺寸小图：判点准不准、红黑对不对
                    r0 = g['racks'][0]
                    cxp, cyp = int(r0['center'][0]), int(r0['center'][1])
                    crop, x0, y0 = L.crop_around(im, cxp, cyp, 480)
                    cv2.imwrite(os.path.join(viz_dir, '%s_%06d_crop.jpg' % (match, g['frame'])),
                                crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                cap.release()
                print('  抽查图 %d 张 -> %s' % (len(idx), viz_dir), flush=True)


if __name__ == '__main__':
    main()
