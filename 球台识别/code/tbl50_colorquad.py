# -*- coding: utf-8 -*-
"""任务-050 第七轮 第 3 步：纯颜色分割能不能直接框出球台？

为什么单独做这条路
------------------
第 1/2 步量出来：17 个场次白线对比度 <12（14 场只有 3–5 个灰度级，物理上看不见），
但**其中 6 场台面 vs 背景的 Lab 色差 ≥25**（lessons 29.8、school 34.5、m006 25.6、
m010 25.2、m009 30.6、s001 26.7）。这些场次靠颜色是有信息的，只是过去的管线
全押在白线上。

做法（不用训练、不用种子）
--------------------------
1. 全图 Lab，用**颜色直方图峰值**找候选主色（台面通常是画面里连续面积最大的同色区）
2. 对每个候选主色做色差阈值分割 → 形态学清理 → 取最大连通域
3. 形状筛选：凸、面积占比 1%–60%、长宽比 1.2–6、实心度 >0.85
4. 选最"像台面"的那块 → 凸包 → approxPolyDP 到 4 点

输出与 quads 同格式，便于和角点模型对比。

用法：
  python tbl50_colorquad.py --session lessons__023_35fdd2 --n 6
"""
import argparse
import json
import os

import cv2
import numpy as np

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
EPS_LIST = (0.010, 0.014, 0.020, 0.028, 0.038, 0.050, 0.065, 0.085)


def canon(q):
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    sides = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    i0 = int(np.argmax(sides))
    return np.roll(q, -i0, axis=0)


def quad_from_mask(mk, W, H):
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c) / float(W * H)
    if not (0.008 < area < 0.65):
        return None, None
    hull = cv2.convexHull(c)
    ha = cv2.contourArea(hull)
    if ha < 1 or cv2.contourArea(c) / ha < 0.80:
        return None, None
    peri = cv2.arcLength(hull, True)
    if peri < 60:
        return None, None
    best = None
    for eps in EPS_LIST:
        ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
        if len(ap) != 4 or not cv2.isContourConvex(ap.astype(np.int32)):
            continue
        m2 = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m2, ap.astype(np.int32), 1)
        inter = float((m2 & (mk > 0)).sum())
        iou = inter / max(float((m2 | (mk > 0)).sum()), 1.0)
        if best is None or iou > best[0]:
            best = (iou, ap.astype(float))
    if best is None or best[0] < 0.85:
        return None, None
    q = best[1]
    sides = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    L, Wd = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
    if Wd < 10:
        return None, None
    ar = L / Wd
    if not (1.15 < ar < 6.5):
        return None, None
    return canon(q), area


def color_quads(bgr, n_peaks=5, dthr=(14, 22, 30, 40)):
    """→ [(quad, area, score)]，按面积降序。"""
    H, W = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    # 颜色量化找主色（只在中间 80% 区域统计，避免边框/字幕干扰）
    roi = lab[int(H * 0.1):int(H * 0.9), int(W * 0.1):int(W * 0.9)]
    q8 = (roi // 16).astype(np.uint8)
    flat = q8.reshape(-1, 3)
    uniq, cnt = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-cnt)[:n_peaks]
    out = []
    labf = lab.astype(np.float32)
    for k in order:
        c = uniq[k].astype(np.float32) * 16 + 8
        d = np.linalg.norm(labf - c[None, None, :], axis=2)
        for thr in dthr:
            mk = (d < thr).astype(np.uint8)
            if mk.mean() < 0.008 or mk.mean() > 0.7:
                continue
            mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            q, area = quad_from_mask(mk, W, H)
            if q is not None:
                out.append((q, area, int(cnt[k])))
    out.sort(key=lambda x: -x[1])
    return out[:6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", nargs="*", default=None)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/quads_color.json")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    sks = a.session or sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    for sk in sks:
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx[sk].get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        acc = []
        for t in np.linspace(int(nfr * 0.1), int(nfr * 0.9), a.n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                continue
            qs = color_quads(fr)
            if qs:
                acc.append(qs[0][0])
        cap.release()
        if not acc:
            rows.append(dict(sk=sk, ok=False, reason="颜色分割没找到像台面的区域"))
            print("%-26s 颜色分割失败" % sk, flush=True)
            continue
        Q = np.array(acc)
        med = np.median(Q, axis=0)
        spread = float(np.median(np.linalg.norm(Q - med, axis=2)))
        rows.append(dict(sk=sk, ok=True, kind=idx[sk].get("kind"), W=960, H=540,
                         quad=canon(med).tolist(), spread_px=spread, n_frame=len(acc)))
        print("%-26s %-6s 帧间抖动 %5.1fpx  quad %s"
              % (sk, idx[sk].get("kind"), spread,
                 [[round(p[0]), round(p[1])] for p in canon(med)]), flush=True)
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("COLORQUAD_OK %d/%d → %s" % (sum(1 for r in rows if r.get("ok")), len(rows), a.out))


if __name__ == "__main__":
    main()
