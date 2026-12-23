# -*- coding: utf-8 -*-
"""任务-036 的几何工具：环序、反算焦距、两种长边假设的 PnP 残差、直线拟合求交。

**这些函数是从 `analysis/pnp_long_edge.py` 抄过来的**（ring / fit / K 的构造方式，
出处：任务-011，作者 Claude Code；算法本身见 Zhang & He 2003 的 rect_aspect）。
任务单不许 import 那个文件（它里面出现了真值来源的名字），所以抄一份到这里。
`rect_aspect` 直接 import `table_detect`（任务单允许的唯一两个旧模块之一）。

本文件里**没有**任何人标的角、也不读库、不读真值汇总 —— 出提议那一侧可以放心 import。
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD          # noqa: E402  任务单允许 import 的旧模块

L, W_ = 2.74, 1.525


def ring(pts):
    """四个角排成环：左上起、图像里顺时针（图像 y 向下，按角度升序就是顺时针）。

    抄自 pnp_long_edge.ring：不管人点是按什么顺序点的，都归一成同一套顺序。
    """
    p = np.asarray(pts, float)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p[:, 0] + p[:, 1])), axis=0)


def aspect_focal(corners, img_w, img_h):
    """环序后的四角 → (真实长宽比, 焦距)。退化返回 (None, None)。"""
    return TD.rect_aspect(ring(corners), img_w, img_h)


def K_of(f, img_w, img_h):
    return np.array([[f, 0, img_w / 2.0], [0, f, img_h / 2.0], [0, 0, 1.0]])


def fit(q, K, long01):
    """一种长边假设下的最好解 → (重投影误差 px, 相机离台面高度 m)。

    抄自 pnp_long_edge.fit。两种手性都试，只留相机在台面上方的那个解。
    """
    e1, e2 = (L, W_) if long01 else (W_, L)
    best = (float("inf"), None)
    for s in (1.0, -1.0):
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, s * e2, 0], [0, s * e2, 0]], float)
        ok, rv, tv = cv2.solvePnP(obj, np.asarray(q, float), K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rv)
        cam = (-R.T @ tv).ravel()
        h = float(cam[2])
        if h <= 0:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - np.asarray(q, float), axis=1)))
        if err < best[0]:
            best = (err, h)
    return best


def pnp_pair(corners, img_w, img_h):
    """两种长边假设都算一遍。→ dict；焦距反算不出时 valid=False。"""
    q = ring(corners)
    a, f = TD.rect_aspect(q, img_w, img_h)
    if a is None or f is None or not np.isfinite(f) or f <= 0:
        return {"valid": False, "aspect": None, "focal": None}
    K = K_of(f, img_w, img_h)
    e01, h01 = fit(q, K, True)
    e03, h03 = fit(q, K, False)
    long_edge = "01" if e01 < e03 else "12"
    lo, hi = min(e01, e03), max(e01, e03)
    return {"valid": True, "aspect": float(a), "focal": float(f),
            "err_01": float(e01), "err_03": float(e03),
            "h_01": h01, "h_03": h03,
            "reproj": float(min(e01, e03)), "long_edge": long_edge,
            "ratio": float(hi / max(lo, 1e-6))}


def px_at_1920(d, W, H):
    """把像素距离换算到 1920 宽的口径（任务单第 5 步规则 2）。"""
    return float(d) * 1920.0 / max(W, H)


# ---------------- 掩膜边界 → 四条直线 → 四个角 ----------------

def _fit_line_ransac(pts, thresh=2.0, iters=300, seed=0):
    """一条直线（ax+by+c=0，a²+b²=1）的 RANSAC 拟合。→ (a,b,c, inlier_mask, rms)

    性能：点太多时先抽 4000 个再跑（直线拟合不需要更多），
    迭代数调用方给多少用多少（tbl36 的 DEFAULT_CFG 是 80）。
    """
    pts = np.asarray(pts, float)
    n = len(pts)
    if n < 3:
        return None
    if n > 4000:
        rng0 = np.random.default_rng(seed + 9973)
        pts = pts[rng0.choice(n, 4000, replace=False)]
        n = 4000
    rng = np.random.default_rng(seed)
    best = (-1, None, None)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[j] - pts[i]
        ln = np.linalg.norm(d)
        if ln < 1e-9:
            continue
        nrm = np.array([-d[1], d[0]]) / ln
        c = -float(nrm @ pts[i])
        dist = np.abs(pts @ nrm + c)
        mask = dist < thresh
        k = int(mask.sum())
        if k > best[0]:
            best = (k, (nrm[0], nrm[1], c), mask)
    if best[1] is None:
        return None
    # 用内点做一次总最小二乘精修
    a, b, c = best[1]
    mask = best[2]
    P = pts[mask]
    if len(P) >= 2:
        m = P.mean(axis=0)
        u, s, vt = np.linalg.svd(P - m)
        d = vt[0]
        nrm = np.array([-d[1], d[0]])
        nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
        c = -float(nrm @ m)
        a, b = float(nrm[0]), float(nrm[1])
        dist = np.abs(pts @ np.array([a, b]) + c)
        mask = dist < thresh
    rms = float(np.sqrt(np.mean((pts[mask] @ np.array([a, b]) + c) ** 2))) if mask.any() else float("nan")
    return (a, b, c, mask, rms)


def _inter(a, b):
    """两条直线 a=(a1,a2,c1)、b=(a1,a2,c2) 的交点。平行返回 None。"""
    A = np.array([[a[0], a[1]], [b[0], b[1]]])
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    return np.linalg.solve(A, -np.array([a[2], b[2]]))


def pose_of(q, K, long01):
    """给定四角与固定焦距，解出位姿（取残差较小的手性）。→ dict 或 None。

    与 fit() 同一套（抄自 pnp_long_edge）：两种手性都试，只留相机在台面上方的解。
    """
    e1, e2 = (L, W_) if long01 else (W_, L)
    best = None
    for s in (1.0, -1.0):
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, s * e2, 0], [0, s * e2, 0]], float)
        ok, rv, tv = cv2.solvePnP(obj, np.asarray(q, float), K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rv)
        cam = (-R.T @ tv).ravel()
        if cam[2] <= 0:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - np.asarray(q, float), axis=1)))
        if best is None or err < best["err"]:
            best = {"err": err, "rvec": rv.ravel(), "tvec": tv.ravel(),
                    "obj": obj, "cam": cam}
    return best


def rle_counts_to_runs(s):
    """COCO 压缩 RLE 的 counts 字符串 → 游程列表（pycocotools 的 rleFrString 等价实现）。

    本机环境里没有 pycocotools、也不许往现有环境装包，所以这里自己解。
    """
    cnts = []
    p, n = 0, len(s)
    while p < n:
        x, k, more = 0, 0, 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def rle_decode(rle):
    """COCO RLE → uint8 掩膜（h×w，列优先）。"""
    h, w = rle["size"]
    runs = rle_counts_to_runs(rle["counts"])
    out = np.zeros(h * w, np.uint8)
    idx = 0
    for i, c in enumerate(runs):
        if i % 2 == 1:
            out[idx:idx + c] = 1
        idx += c
    return out.reshape((w, h)).T.copy()
