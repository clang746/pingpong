#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 3 步：用 SAM 2.1（image predictor）把候选区域抠成掩膜。

**不按颜色挑台**（table_detect 开头说过：台面和地板色相只差 8–10 度，换场馆就废）。
候选提示有三种，都只给"点"，不给框（028 实测框的效果 0.126，点最好）：
  1. 网格点：在画面上撒 ~N×M 个点各抠一次，去重后就是"图上所有大块区域"，
     相当于便宜的自动全图掩膜（028 的 SAM2AutomaticMaskGenerator 太慢，任务单允许兜底）；
  2. 028 样式：中心 + 4 个角往中心收 20%（用在深度候选四边形上）；
  3. 单点：用户点一下（一次点击模式的兜底）。

坐标一律**像素**，`normalize_coords` 用默认 True（028 踩过的坑）。

输出：每个候选掩膜的 RLE（pycocotools）、面积、外接框、SAM 分数。
"""
import os
import sys

import cv2
import numpy as np
import torch
from pycocotools import mask as mutil

SAM2_ROOT = "/gemini/code/zoo/tbl36/repos/sam2"


def load_predictor(ckpt="/gemini/code/zoo/tbl36/weights/sam2.1_hiera_large.pt",
                   device="cuda"):
    sys.path.insert(0, SAM2_ROOT)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    m = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", ckpt, device=device)
    return SAM2ImagePredictor(m)


def _rle(mask):
    r = mutil.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"counts": r["counts"].decode("ascii"), "size": list(r["size"])}


def encode(masks, scores, W, H, min_area=2000):
    out = []
    for m, s in zip(masks, scores):
        m = (m > 0.0)
        area = int(m.sum())
        if area < min_area:
            continue
        ys, xs = np.where(m)
        out.append({"rle": _rle(m), "area": area, "score": float(s),
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    return out


def grid_points(W, H, nx=6, ny=4):
    xs = np.linspace(0.12, 0.88, nx) * W
    ys = np.linspace(0.12, 0.88, ny) * H
    return np.array([[x, y] for y in ys for x in xs], np.float32)


def run_grid(pred, bgr, nx=6, ny=4, min_area=2000):
    """网格点点提示 + 去重（IoU>0.9 只留分数高的）。"""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pred.set_image(rgb)
    H, W = bgr.shape[:2]
    pts = grid_points(W, H, nx, ny)
    cands = []
    for p in pts:
        masks, scores, _ = pred.predict(point_coords=np.array([p]), point_labels=np.array([1]),
                                        multimask_output=True)
        cands.extend(encode(masks, scores, W, H, min_area))
    # 去重
    keep = []
    for c in sorted(cands, key=lambda x: -x["score"]):
        dup = False
        for k in keep:
            # 面积差太大不可能重复，省得解 RLE
            if abs(c["area"] - k["area"]) > 0.35 * max(c["area"], k["area"]):
                continue
            a = mutil.decode({"counts": c["rle"]["counts"], "size": c["rle"]["size"]})
            b = mutil.decode({"counts": k["rle"]["counts"], "size": k["rle"]["size"]})
            inter = np.logical_and(a, b).sum()
            if inter / max(1, (a.sum() + b.sum() - inter)) > 0.90:
                dup = True
                break
        if not dup:
            keep.append(c)
    return keep


def run_points(pred, bgr, points, labels=None, min_area=2000):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pred.set_image(rgb)
    H, W = bgr.shape[:2]
    labels = np.ones(len(points), np.int32) if labels is None else np.asarray(labels)
    masks, scores, _ = pred.predict(point_coords=np.asarray(points, np.float32),
                                    point_labels=labels, multimask_output=True)
    return encode(masks, scores, W, H, min_area)


def five_points(quad):
    """028 的样式：中心 + 4 个角各往中心收 20%。"""
    q = np.asarray(quad, float)
    c = q.mean(axis=0)
    pts = [c] + [p + (c - p) * 0.20 for p in q]
    return np.array(pts, np.float32), np.ones(5, np.int32)


if __name__ == "__main__":
    print(__doc__)
