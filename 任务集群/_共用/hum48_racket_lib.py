# -*- coding: utf-8 -*-
"""任务-048 第 2/3 步共用：RacketVision 的 RacketPose（RTMDet-M + RTMPose-M）推理 + 拍面颜色判别。

这个文件只做「给一张图，出拍子框、5 个点、拍面红黑」这一件事，不碰平台的任何东西。

关键点顺序（configs/pose/rtmpose_m_racket_infer.py 的 dataset_info 写死）：
    0 top（拍头）  1 bottom（拍底）  2 handle（拍柄）  3 left  4 right
所以「拍柄→拍头」= 点 2 → 点 0，这就是任务里说的「长轴方向」。
拍面四角用 top/right/bottom/left 连成四边形（left/right 最不准，PCK 64.8%，
所以四边形只用来取颜色，不用来算方向）。

==================================================================
判定口径（看结果之前写死，任务单要求；改了就写进结果文件）
------------------------------------------------------------------
【能不能当独立核对用】两条同时满足才算能用：
  1) 我们 13 段合计检出率 ≥ 60%（检出率 = 至少检出一把乒乓球拍的帧 / 总帧数）
  2) 公开数据上红黑判别准确率 ≥ 90%（只在「判得清」的帧上算，人工看图核对）
达不到 → 不能用，写清卡在哪。

【颜色判别】拍面四边形内（内缩 15% 避开边缘和拍边）逐像素 HSV：
  red_frac  = ((H<12 或 H>168) 且 S>70 且 V>50) 的比例        —— 红胶皮
  dark_frac = (V<70 且 S<110) 的比例                          —— 黑胶皮
  · 面积 < 300 px（原图分辨率）→ 看不清（拍子太小）
  · red_frac ≥ 0.25 且 red_frac > 1.5*dark_frac → 红面朝镜头
  · dark_frac ≥ 0.30 且 dark_frac > 1.2*red_frac → 黑面朝镜头
  · 其余 → 看不清
  · 另外：四边形不凸、最短边 < 8 px、或某个点分数 < 0.3 → 看不清
这几个阈值先在公开数据的前一半（25 张）上校准（只动上面这几个数），
后一半（25 张）当留出集报准确率；最终阈值和两段准确率一起写进结果文件。

【红=正手面】任务单定的：红色视为正手面、黑色视为反手面。
"""
import os
import sys

import cv2
import numpy as np

SPORT_CAT = {'badminton': 0, 'tabletennis': 1, 'tennis': 2}
KPT_NAMES = ['top', 'bottom', 'handle', 'left', 'right']
RED_RULE = dict(h1=12, h2=168, s_min=70, v_min=50, red_min=0.25, red_over_dark=1.5)
DARK_RULE = dict(v_max=70, s_max=110, dark_min=0.30, dark_over_red=1.2)
MIN_AREA_PX = 300
MIN_SIDE_PX = 8.0


def _patch_torch_load():
    """官方脚本里也有这一步：老的 checkpoint 用 weights_only=True 读不了。"""
    import functools
    import torch
    if getattr(torch.load, '_hum48_patched', False):
        return
    _orig = torch.load

    def _load(*a, **kw):
        kw.setdefault('weights_only', False)
        return _orig(*a, **kw)

    _load._hum48_patched = True
    torch.load = _load


def load_models(root, device='cpu', det_ckpt=None, pose_ckpt=None):
    """root = RacketVision 仓库的 source/RacketPose 目录。"""
    _patch_torch_load()
    from mmdet.apis import init_detector
    from mmpose.apis import init_model as init_pose_model

    det_cfg = os.path.join(root, 'configs', 'detection', 'rtmdet_m_racket_infer.py')
    pose_cfg = os.path.join(root, 'configs', 'pose', 'rtmpose_m_racket_infer.py')
    det_ckpt = det_ckpt or os.path.join(root, 'checkpoints', 'epoch_300.pth')
    pose_ckpt = pose_ckpt or os.path.join(root, 'checkpoints', 'best_PCK_epoch_90.pth')
    det = init_detector(det_cfg, det_ckpt, device=device)
    pose = init_pose_model(pose_cfg, pose_ckpt, device=device)
    return det, pose


def _poly_from_kpts(kpts):
    """top(0) right(4) bottom(1) left(3) 连成拍面四边形。"""
    order = [0, 4, 1, 3]
    return np.array([kpts[i][:2] for i in order], np.float32)


def _color_of_blade(img, poly, kscores):
    h, w = img.shape[:2]
    area = abs(cv2.contourArea(poly))
    out = dict(area_px=float(area), red_frac=0.0, dark_frac=0.0, verdict='unclear',
               reason='')
    if area < MIN_AREA_PX:
        out['reason'] = '面积太小'
        return out
    if min(kscores) < 0.3:
        out['reason'] = '点分数低'
        return out
    if not cv2.isContourConvex(poly.reshape(-1, 1, 2)):
        out['reason'] = '四边形不凸'
        return out
    side = [float(np.linalg.norm(poly[i] - poly[(i + 1) % 4])) for i in range(4)]
    if min(side) < MIN_SIDE_PX:
        out['reason'] = '最短边太小'
        return out
    mask = np.zeros((h, w), np.uint8)
    c = poly.mean(axis=0)
    shrunk = ((poly - c) * 0.7 + c).astype(np.int32)      # 内缩 30% 到中心，避开拍边
    cv2.fillConvexPoly(mask, shrunk, 255)
    n = int(cv2.countNonZero(mask))
    if n < 50:
        out['reason'] = '掩膜太小'
        return out
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    m = mask > 0
    red = (((H < RED_RULE['h1']) | (H > RED_RULE['h2'])) &
           (S > RED_RULE['s_min']) & (V > RED_RULE['v_min'])) & m
    dark = ((V < DARK_RULE['v_max']) & (S < DARK_RULE['s_max'])) & m
    rf = float(red.sum()) / n
    df = float(dark.sum()) / n
    out.update(red_frac=rf, dark_frac=df)
    if rf >= RED_RULE['red_min'] and rf > RED_RULE['red_over_dark'] * df:
        out['verdict'] = 'red'
    elif df >= DARK_RULE['dark_min'] and df > DARK_RULE['dark_over_red'] * rf:
        out['verdict'] = 'black'
    else:
        out['verdict'] = 'unclear'
        out['reason'] = '红黑都不占优'
    return out


def predict(det, pose, img, thr=0.30, max_ratio=0.5, max_inst=4, cat_id=1):
    """返回每把乒乓球拍一条：bbox/分数/5 点/颜色。"""
    from mmengine.registry import DefaultScope
    from mmdet.apis import inference_detector
    from mmpose.apis import inference_topdown

    h, w = img.shape[:2]
    with DefaultScope.overwrite_default_scope('mmdet'):
        res = inference_detector(det, img)
    pi = res.pred_instances
    bboxes = pi.bboxes.cpu().numpy()
    scores = pi.scores.cpu().numpy()
    labels = pi.labels.cpu().numpy()
    keep = (labels == cat_id) & (scores >= thr)
    bx, sc = [], []
    for b, s in zip(bboxes[keep], scores[keep]):
        ar = abs((b[2] - b[0]) * (b[3] - b[1])) / (w * h)
        if ar < max_ratio:
            bx.append(b)
            sc.append(s)
        if len(bx) >= max_inst:
            break
    if not bx:
        return []
    bx = np.array(bx, np.float32)
    pose_res = inference_topdown(pose, img, bx)
    out = []
    for i, pr in enumerate(pose_res):
        kp = pr.pred_instances.keypoints[0]
        ks = pr.pred_instances.keypoint_scores[0]
        poly = _poly_from_kpts(kp)
        col = _color_of_blade(img, poly, ks)
        v = kp[0][:2] - kp[2][:2]      # handle -> top
        out.append(dict(
            bbox=[float(x) for x in bx[i]], score=float(sc[i]),
            kpts=[[float(x) for x in p] for p in kp],
            kscores=[float(x) for x in ks],
            poly=[[float(x) for x in p] for p in poly],
            axis_deg=float(np.degrees(np.arctan2(v[1], v[0])) % 180.0),
            center=[float(kp[:, 0].mean()), float(kp[:, 1].mean())],
            color=col))
    return out


def draw(img, racks, text=''):
    im = img.copy()
    for r in racks:
        b = [int(x) for x in r['bbox']]
        cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (0, 255, 0), 2)
        poly = np.array(r['poly'], np.int32).reshape(-1, 1, 2)
        cv2.polylines(im, [poly], True, (0, 255, 255), 2)
        for j, (p, s) in enumerate(zip(r['kpts'], r['kscores'])):
            c = (255, 0, 255) if j == 0 else (0, 255, 0)
            cv2.circle(im, (int(p[0]), int(p[1])), 4, c, -1)
            cv2.putText(im, KPT_NAMES[j][:2], (int(p[0]) + 3, int(p[1]) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
        cv2.putText(im, '%s %.2f' % (r['color']['verdict'], r['score']),
                    (b[0], max(12, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if text:
        cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return im


def crop_around(img, cx, cy, size=480):
    h, w = img.shape[:2]
    x0 = int(max(0, min(w - size, cx - size // 2)))
    y0 = int(max(0, min(h - size, cy - size // 2)))
    return img[y0:y0 + size, x0:x0 + size], x0, y0
