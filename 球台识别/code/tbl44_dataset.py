#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：球台四角检测器的数据管线（热图标签 + 单应增强）。

## 训练目标

输入一张 16:9 的画面，输出 4 张热图（近左 / 远左 / 远右 / 近右 四个台角）。
**不要求它直接给到 1 px**：只要 ±10 px，后面 `tbl44_geom.refine_pose` 的边缘
精配准能把它压到亚像素。分工是"检测器管认出台子、精配准管精度"。

## 为什么敢用这么少的数据（14 场 × 16 帧）

1. **单应增强是对的增强**：球台是平面矩形，对一张已经精确标注的图施加随机
   单应 H，四个角的真值就精确变成 H·q —— 等于凭空生成"从别的机位拍的同一张台"。
   台面纹理、白线宽度、透视都真实，只有背景会被拉变形（模型主要看台面局部）。
2. 台面外观在不同场馆差别很大（紫台/蓝台、白线粗细、地板颜色），但**结构**
   （矩形 + 一圈白边 + 中间球网）永远一样，这是可学的。
3. 真正难的是"整块错位"（036 里 B 模型 12 场里有 6 场整组偏 200-800 px），
   那需要覆盖足够多的机位和背景，单应增强 + 12 个真实场馆正好治这个。

    python analysis/tbl44_dataset.py --build --n_aug 40     # 生成增强数据集
    python analysis/tbl44_dataset.py --check                # 抽查 12 张可视化
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

import tbl44_geom as G
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OUT = DATA_ROOT + "/_wb_044"
DATA = os.path.join(OUT, "train")
IN_W, IN_H = 384, 216          # 网络输入（16:9）
HM_W, HM_H = 96, 54            # 热图尺寸（4 倍下采样）
SIGMA = 1.6                    # 热图高斯半径（热图像素）


# ---------------------------------------------------------------- 标签

def canon(q):
    """四角 → 唯一确定的顺时针环序（起点 = 最长边的起点）。

    **不能用"y 大=近、y 小=远"来分组**：斜视机位下台面长边是斜的，同一端的两个角
    y 差很大，按 y 分两两会把对角线连错。实测 matches__006/007/008/009/010 的
    对角线比达到 4.0–4.5（矩形投影应该接近 1），就是排序错了。

    改成纯几何：先取凸包（4 点的凸包天然是环序），再统一成顺时针，
    最后旋转到"最长边为第一条边"。这样同一个四边形不管你从哪个点开始给，
    输出完全一样。
    """
    q = np.asarray(q, float).reshape(4, 2)
    hull = None
    try:
        h = cv2.convexHull(q.astype(np.float32)).reshape(-1, 2)
        if len(h) == 4:
            hull = h
    except Exception:
        pass
    if hull is None:
        ctr = q.mean(0)
        ang = np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0])
        hull = q[np.argsort(ang)]
    # 统一成顺时针（图像坐标 y 向下，叉积和 < 0 表示顺时针）
    s = 0.0
    for i in range(4):
        a, b = hull[i], hull[(i + 1) % 4]
        s += a[0] * b[1] - b[0] * a[1]
    if s > 0:
        hull = hull[::-1]
    sides = np.array([np.linalg.norm(hull[(i + 1) % 4] - hull[i]) for i in range(4)])
    i0 = int(np.argmax(sides))
    return np.roll(hull, -i0, axis=0)

def norm_corners(q, W, H):
    """四角 → 归一化 [0,1] 坐标（x/W, y/H）。"""
    q = np.asarray(q, float).reshape(4, 2)
    return q / np.array([W, H], float)


def heatmaps(qn, hm_w=HM_W, hm_h=HM_H, sigma=SIGMA):
    """归一化四角 → (4, hm_h, hm_w) 高斯热图。"""
    xx = np.arange(hm_w, dtype=np.float32)[None, :]
    yy = np.arange(hm_h, dtype=np.float32)[:, None]
    out = np.zeros((4, hm_h, hm_w), np.float32)
    for i in range(4):
        cx = np.clip(qn[i, 0], 0, 1) * (hm_w - 1)
        cy = np.clip(qn[i, 1], 0, 1) * (hm_h - 1)
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        out[i] = g
    return out


def decode_heatmaps(hm, thr=0.25):
    """热图 → 归一化四角（soft-argmax 在峰值附近加权，亚像素）。"""
    hm = np.asarray(hm, np.float32)
    C, H, W = hm.shape
    xy = np.zeros((C, 2), np.float32)
    conf = np.zeros(C, np.float32)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    for i in range(C):
        h = hm[i]
        k = int(np.argmax(h))
        py, px = divmod(k, W)
        conf[i] = float(h[py, px])
        r = 3
        y0, y1 = max(0, py - r), min(H, py + r + 1)
        x0, x1 = max(0, px - r), min(W, px + r + 1)
        w = np.maximum(h[y0:y1, x0:x1] - 0.3 * h[py, px], 0)
        if w.sum() < 1e-6:
            xy[i] = [px, py]
        else:
            xy[i, 0] = (w * xs[y0:y1, x0:x1]).sum() / w.sum()
            xy[i, 1] = (w * ys[y0:y1, x0:x1]).sum() / w.sum()
    return xy / np.array([W - 1, H - 1], np.float32), conf


# ---------------------------------------------------------------- 增强

def _rand_quad(q, W, H, rng, amp=0.050, min_area=0.50):
    """在给定四角附近随机生成新的四角（保证凸、在画面内、面积不过分缩小）。"""
    q = np.asarray(q, float)
    ctr = q.mean(0)
    L = float(np.linalg.norm(q[1] - q[0])) + float(np.linalg.norm(q[2] - q[3]))
    L = max(L / 2, 40.0)
    a0 = abs(cv2.contourArea(q.astype(np.float32)))
    for _ in range(30):
        d = rng.randn(4, 2) * amp * L
        cand = q + d
        # 轻微的全局缩放/平移/旋转，让网络见过不同大小
        # 尺度放到 0.72–1.45：小台面（280 px）能被放大成大台面，模型才学得到细节
        s = float(np.exp(rng.uniform(np.log(0.72), np.log(1.45))))
        th = rng.randn() * 0.05
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        cand = (cand - ctr) @ R.T * s + ctr + rng.randn(2) * 0.02 * L
        if cand[:, 0].min() < 2 or cand[:, 0].max() > W - 3:
            continue
        if cand[:, 1].min() < 2 or cand[:, 1].max() > H - 3:
            continue
        a = abs(cv2.contourArea(cand.astype(np.float32)))
        if a < a0 * min_area or a > a0 * 1.6:
            continue
        # 凸性
        cr = []
        for i in range(4):
            v1 = cand[(i + 1) % 4] - cand[i]
            v2 = cand[(i + 2) % 4] - cand[(i + 1) % 4]
            cr.append(v1[0] * v2[1] - v1[1] * v2[0])
        if not (min(cr) > 0 or max(cr) < 0):
            continue
        return cand
    return q


def _photometric(img, rng):
    """颜色/亮度/模糊/噪声/JPEG 抖动。"""
    im = img.astype(np.float32)
    # 亮度对比度
    a = 1.0 + rng.uniform(-0.35, 0.35)
    b = rng.uniform(-28, 28)
    im = im * a + b
    # 色偏
    im = im * (1.0 + rng.uniform(-0.12, 0.12, size=(1, 1, 3)))
    # 饱和
    if rng.rand() < 0.5:
        hsv = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= 1.0 + rng.uniform(-0.3, 0.3)
        im = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    im = np.clip(im, 0, 255)
    # 模糊
    if rng.rand() < 0.55:
        k = int(rng.choice([3, 3, 5]))
        im = cv2.GaussianBlur(im, (k, k), rng.uniform(0.3, 1.3))
    # 噪声
    if rng.rand() < 0.5:
        im = im + rng.randn(*im.shape) * rng.uniform(1.5, 7.0)
    return np.clip(im, 0, 255).astype(np.uint8)


def _occlude(img, q, rng, n_max=2):
    """随机贴矩形/椭圆当遮挡（模拟人、球网、杂物）。"""
    H, W = img.shape[:2]
    q = np.asarray(q, float)
    L = float(np.linalg.norm(q[1] - q[0]))
    out = img.copy()
    for _ in range(rng.randint(0, n_max + 1)):
        w = int(L * rng.uniform(0.10, 0.45))
        h = int(L * rng.uniform(0.25, 0.9))
        cx = int(rng.uniform(0, W))
        cy = int(rng.uniform(0, H))
        col = tuple(int(x) for x in rng.randint(20, 220, size=3))
        if rng.rand() < 0.5:
            cv2.rectangle(out, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), col, -1)
        else:
            cv2.ellipse(out, (cx, cy), (w // 2, h // 2), rng.uniform(0, 180), 0, 360, col, -1)
    return out


def corner_visibility(mask, q, rad=None):
    """四个角各自「周围一圈有多少比例没被遮挡」→ (4,)，1=完全可见。"""
    q = np.asarray(q, float).reshape(4, 2)
    L = float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in (0, 2)]))
    rad = rad if rad is not None else max(6.0, 0.055 * L)
    H, W = mask.shape[:2]
    out = np.ones(4, np.float32)
    yy, xx = np.mgrid[-int(rad):int(rad) + 1, -int(rad):int(rad) + 1]
    disk = (xx ** 2 + yy ** 2) <= rad ** 2
    for i, (x, y) in enumerate(q):
        xs = np.clip((x + xx[disk]).astype(int), 0, W - 1)
        ys = np.clip((y + yy[disk]).astype(int), 0, H - 1)
        out[i] = 1.0 - float(mask[ys, xs].mean())
    return out


def make_sample(img, q, W, H, rng, aug=True, amp=0.050, mask=None):
    """一张原图 + 四角 → (网络输入图, 热图, 归一化四角, 每角可见性)。"""
    if aug:
        q2 = _rand_quad(q, W, H, rng, amp=amp)
        Hm = cv2.getPerspectiveTransform(q.astype(np.float32), q2.astype(np.float32))
        warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        q_use = q2
        warped = _photometric(warped, rng)
        warped = _occlude(warped, q_use, rng)
        if mask is not None:
            mask = cv2.warpPerspective(mask, Hm, (W, H), flags=cv2.INTER_NEAREST,
                                       borderMode=cv2.BORDER_REPLICATE)
    else:
        warped = img
        q_use = np.asarray(q, float)
    small = cv2.resize(warped, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    qn = norm_corners(canon(q_use), W, H)
    hm = heatmaps(qn)
    vis = corner_visibility(mask if mask is not None else np.zeros((H, W), np.uint8), q_use)
    return small, hm, qn, vis


# ---------------------------------------------------------------- 数据集

def session_frames(sk, idx, max_n=None):
    v = idx[sk]
    d = os.path.join(OUT, "data", G.dir_of(sk))
    files = sorted(glob.glob(os.path.join(d, "f*.jpg")))
    if max_n:
        files = files[:max_n]
    q = np.asarray(v["corners"], float)
    out = []
    for p in files:
        out.append((p, q, v["W"], v["H"], sk))
    return out


def build(n_aug=40, only_groups=("train", "val"), max_frames=None, seed=44):
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    os.makedirs(DATA, exist_ok=True)
    rng = np.random.RandomState(seed)
    meta = []
    for sk, v in sorted(idx.items()):
        if not v.get("corners") or v.get("group") not in only_groups:
            continue
        # 动镜头场次只标了 ref 那一帧，其余帧的台面位置不同 —— 拿它当训练数据
        # 等于给模型喂错标签（实测 students__011 验证误差 459 px 就是它）
        if v.get("kind") != "fixed":
            continue
        frames = session_frames(sk, idx, max_frames)
        if not frames:
            print("%-28s 无清晰帧，跳过" % sk)
            continue
        # 这个场次的时间中值掩膜（固定机位：人动台不动）
        imgs_g, masks_f = [], []
        for (p, q, W0, H0, s) in frames:
            im = G.imread_safe(p)
            if im is None:
                continue
            imgs_g.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            masks_f.append(None)
        per_mask = None
        if len(imgs_g) >= 4:
            st = np.stack([g.astype(np.float32) for g in imgs_g])
            med = np.median(st, axis=0)
            if float(np.median(np.abs(st - med))) <= 14.0:
                per_mask = [(np.abs(st[i] - med) > 36).astype(np.uint8) for i in range(len(imgs_g))]
        for fi, (p, q, W0, H0, s) in enumerate(frames):
            img = G.imread_safe(p)
            if img is None:
                continue
            H, W = img.shape[:2]
            qq = q * np.array([W / W0, H / H0])
            m0 = None
            if per_mask is not None:
                m0 = cv2.resize(per_mask[fi], (W, H), interpolation=cv2.INTER_NEAREST)
            for k in range(n_aug):
                aug = (k > 0)          # 第 0 张是原图（不增强）
                small, hm, qn, vis = make_sample(img, qq, W, H, rng, aug=aug, mask=m0)
                name = "%s_%s_%02d" % (G.dir_of(s), os.path.basename(p)[:-4], k)
                G.imwrite_safe(os.path.join(DATA, name + ".jpg"), small, 94)
                np.savez_compressed(os.path.join(DATA, name + ".npz"),
                                    hm=hm.astype(np.float16), qn=qn.astype(np.float32),
                                    vis=vis.astype(np.float32))
                meta.append(dict(name=name, session=sk, group=v["group"],
                                 src=os.path.basename(p), aug=bool(aug)))
        print("%-28s %2d 帧 × %d = %3d 张" % (sk, len(frames), n_aug, len(frames) * n_aug))
    # 训练/验证划分按场次（不是按图片），避免同场次泄漏
    val_s = sorted({m["session"] for m in meta if m["group"] in ("val", "test")})
    for m in meta:
        m["split"] = "val" if m["session"] in val_s else "train"
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    n_tr = sum(1 for m in meta if m["split"] == "train")
    print("\n共 %d 张（train %d / val %d），验证场次：%s"
          % (len(meta), n_tr, len(meta) - n_tr, ", ".join(val_s)))


def check(n=12):
    """抽几张可视化：图 + 四角 + 热图叠加。"""
    import random
    meta = json.load(open(os.path.join(DATA, "meta.json"), encoding="utf-8"))
    random.Random(0).shuffle(meta)
    tiles = []
    for m in meta[:n]:
        img = G.imread_safe(os.path.join(DATA, m["name"] + ".jpg"))
        z = np.load(os.path.join(DATA, m["name"] + ".npz"))
        qn, hm = z["qn"], z["hm"].astype(np.float32)
        xy, conf = decode_heatmaps(hm)
        H, W = img.shape[:2]
        # 热图抬到输入尺度叠加
        up = cv2.resize(hm.max(0), (W, H), interpolation=cv2.INTER_LINEAR)
        heat = cv2.applyColorMap(np.uint8(np.clip(up * 255, 0, 255)), cv2.COLORMAP_JET)
        vis = cv2.addWeighted(img, 0.6, heat, 0.4, 0)
        q_true = (qn * [W, H]).astype(int)
        q_dec = (xy * [W, H]).astype(int)
        cv2.polylines(vis, [q_true], True, (0, 255, 0), 1, cv2.LINE_AA)
        for p in q_dec:
            cv2.drawMarker(vis, tuple(p), (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
        err = float(np.mean(np.linalg.norm((xy - qn) * [W, H], axis=1)))
        cv2.putText(vis, "%s dec_err=%.1fpx" % (m["src"][:16], err), (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(vis)
    if not tiles:
        print("没有样本")
        return
    cols = 4
    th = tiles[0].shape[0]
    rn = (len(tiles) + cols - 1) // cols
    sheet = np.full((rn * th, cols * tiles[0].shape[1], 3), 20, np.uint8)
    for i, t in enumerate(tiles):
        r_, c_ = divmod(i, cols)
        sheet[r_ * th:r_ * th + t.shape[0], c_ * t.shape[1]:(c_ + 1) * t.shape[1]] = t
    p = os.path.join(OUT, "diag", "dataset_check.jpg")
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("->", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n_aug", type=int, default=40)
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--groups", default="train,val,test")
    ap.add_argument("--seed", type=int, default=44)
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "diag"), exist_ok=True)
    if a.build:
        build(n_aug=a.n_aug, only_groups=tuple(a.groups.split(",")),
              max_frames=a.max_frames, seed=a.seed)
    if a.check:
        check()


if __name__ == "__main__":
    main()
