#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044 几何核心：把「标准球台」这一个 3D 模型精确配准到图像上的白边线。

## 为什么这样做

球台不是任意物体：**尺寸是国际标准，形状是矩形，四边有一圈 2 cm 白线**。
所以「找台面」可以不做成「找一块像台面的像素」，而是做成
**「把一个已知的 3D 线框摆到图像上，让它的边落在白线上」**。
这样精度上限由白线的清晰度决定（亚像素），而不是由检测框决定。

## 关键设计：用「白带内沿」当配准目标

台面外沿 = 2.74 × 1.525 m。白线画在台面内侧、宽 2 cm，所以
    白带外沿 = 2.740 × 1.525   ← 人标的"台面四角"在这里
    白带内沿 = 2.700 × 1.485   ← 白带与深色台面的交界，最稳的特征
内沿处一定发生「亮白带 → 深色台面」的强下降沿，而外沿外侧可能是亮地板、
也可能是暗地板，方向不定。所以**优化时把内沿矩形配到图像上，输出时用同一
位姿投影外沿矩形**——两者严格几何一致，不是简单平移。

## 提供的东西

    K_of(f, w, h)                     内参
    focal_from_quad(q, w, h)          Zhang & He 反算焦距（失败给 None）
    pose_candidates(q, f, w, h)       枚举对应关系 → 所有物理合理的位姿
    project_rect(pose, f, w, h, l, ww) 投影任意尺寸的台面矩形
    refine_pose(gray, f, pose, ...)   ★ 边缘精配准（LM + 鲁棒核）
    quad_from_pose(...)               位姿 → 2.74×1.525 的四角
    edge_evidence(gray, quad, ...)    白线覆盖率 / 内外对比等打分

坐标系：OpenCV 相机系（x 右、y 下、z 前）；台面系 z 向上、原点在台面中心，
x 沿长边、y 沿短边。

用法（自测）：
    python analysis/tbl44_geom.py --self-test
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

L_TABLE = 2.74          # 台面长（m，ITTF）
W_TABLE = 1.525         # 台面宽（m）
WHITE_W = 0.020         # 白边线宽（m）
L_INNER = L_TABLE - 2 * WHITE_W    # 2.70 —— 白带内沿矩形
W_INNER = W_TABLE - 2 * WHITE_W    # 1.485
NET_H = 0.1525          # 球网高（m）


# ---------------------------------------------------------------- 基础几何

def K_of(f, w, h):
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], float)


def rect3d(l, w, z=0.0):
    """台面系下 z 高度的矩形四角，顺序：(-l/2,-w/2) (+l/2,-w/2) (+l/2,+w/2) (-l/2,+w/2)。"""
    return np.array([[-l / 2, -w / 2, z], [l / 2, -w / 2, z],
                     [l / 2, w / 2, z], [-l / 2, w / 2, z]], float)


def focal_from_quad(q, w, h):
    """Zhang & He (2003) 反算焦距。返回 f（像素）或 None。

    直接复用 `table_detect.rect_aspect`（这条公式在 011/012 已用 8 个场次验证过，
    四角投回原图残差 0.22–7.05 px）。这里只做顺序适配 + 合理性过滤。
    """
    try:
        import table_detect as TD
    except Exception:
        return None
    q = np.asarray(q, float).reshape(4, 2)
    # rect_aspect 期望 左上、右上、右下、左下（顺时针）
    for k in range(4):
        r = np.roll(q, -k, axis=0)
        # 让 y 最小的点当"左上"，且下一个点在其右侧
        if r[0, 1] <= r[1, 1] and r[0, 1] <= r[3, 1] and r[1, 0] > r[3, 0]:
            break
    try:
        asp, f = TD.rect_aspect(r, w, h)
    except Exception:
        return None
    if f is None or not np.isfinite(f):
        return None
    if not (0.25 * max(w, h) < f < 4.0 * max(w, h)):
        return None
    return float(f)


def _cam_above(R, t):
    """相机是否在台面上方（台面系 z>0 一侧）且高度合理。"""
    R = np.asarray(R, float).reshape(3, 3)
    t = np.asarray(t, float).reshape(3)
    C = -R.T @ t                      # 相机光心在台面系
    if C[2] <= 0.10:                  # 相机必须在台面上方 10 cm 以上
        return False, C
    if C[2] > 12.0:                   # 12 m 以上不合理
        return False, C
    return True, C


def pose_candidates(q, f, w, h, l=L_TABLE, ww=W_TABLE, top_n=4):
    """枚举 4 个环序起点 × 2 个镜像 = 8 种对应，返回物理合理且残差小的位姿。

    返回 [dict(rvec, tvec, rms, corr, C), ...]，按 rms 升序。
    """
    q = np.asarray(q, float).reshape(4, 2)
    obj0 = rect3d(l, ww)
    K = K_of(f, w, h)
    out = []
    for k in range(4):
        for sgn in (1, -1):
            r = np.roll(q, -k, axis=0)
            if sgn < 0:
                r = r[::-1]            # 镜像对应
            obj = obj0.copy()
            try:
                ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                    obj, r.reshape(4, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE)
            except cv2.error:
                continue
            if not ok:
                continue
            for rv, tv in zip(rvecs, tvecs):
                rv = rv.reshape(3)
                tv = tv.reshape(3)
                if tv[2] <= 0.05:
                    continue
                Rs, _ = cv2.Rodrigues(rv)
                good, C = _cam_above(Rs, tv)
                if not good:
                    continue
                pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
                rms = float(np.sqrt(np.mean(np.sum((pr.reshape(4, 2) - r) ** 2, axis=1))))
                out.append(dict(rvec=rv, tvec=tv, rms=rms, corr=(k, sgn), C=C))
    out.sort(key=lambda d: d["rms"])
    # 去掉几乎重复的解
    keep = []
    for d in out:
        if all(np.linalg.norm(d["tvec"] - e["tvec"]) > 0.05 or
               np.linalg.norm(d["rvec"] - e["rvec"]) > 0.05 for e in keep):
            keep.append(d)
    return keep[:top_n]


def project_rect(pose, f, w, h, l=L_TABLE, ww=W_TABLE, z=0.0):
    K = K_of(f, w, h)
    pr, _ = cv2.projectPoints(rect3d(l, ww, z), pose["rvec"], pose["tvec"], K, None)
    return pr.reshape(4, 2)


def quad_from_pose(pose, f, w, h):
    """位姿 → 台面外沿（2.74×1.525）四角。"""
    return project_rect(pose, f, w, h, L_TABLE, W_TABLE)


def pose_from_quad(q, f, w, h, l=L_TABLE, ww=W_TABLE):
    c = pose_candidates(q, f, w, h, l, ww, top_n=1)
    return c[0] if c else None


# ---------------------------------------------------------------- 边缘证据

def _sample(gray, pts):
    """双线性采样（pts: (N,2) 浮点）。"""
    g = gray.astype(np.float32)
    xs = np.clip(pts[:, 0], 0, g.shape[1] - 1).astype(np.float32)
    ys = np.clip(pts[:, 1], 0, g.shape[0] - 1).astype(np.float32)
    return cv2.remap(g, xs.reshape(-1, 1), ys.reshape(-1, 1), cv2.INTER_LINEAR).ravel()


def _samples3d(l, ww, n_per_edge, margin=0.06):
    """在台面系矩形四条边上按固定参数采样 3D 点，返回 (P(N,3), edge_idx(N))。

    固定 3D 采样点（而不是每次在 2D 上重采样）是数值雅可比正确的前提。
    """
    obj = rect3d(l, ww)
    ss = np.linspace(margin, 1 - margin, n_per_edge)
    P, E = [], []
    for i in range(4):
        A, B = obj[i], obj[(i + 1) % 4]
        for s in ss:
            P.append((1 - s) * A + s * B)
            E.append(i)
    return np.array(P, float), np.array(E, int)


def _normals2d(q, edge_idx):
    """给定四边形投影，返回每个采样点的「指向内部」的 2D 单位法向。"""
    q = np.asarray(q, float).reshape(4, 2)
    ctr = q.mean(axis=0)
    N = np.zeros((len(edge_idx), 2))
    for i in range(4):
        m = edge_idx == i
        if not m.any():
            continue
        v = q[(i + 1) % 4] - q[i]
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            continue
        t = v / L
        n = np.array([-t[1], t[0]])
        mid = (q[i] + q[(i + 1) % 4]) / 2
        if np.dot(ctr - mid, n) < 0:
            n = -n
        N[m] = n
    return N


class EdgeField:
    """预计算的一阶梯度场 + 沿法向找边缘（全向量化）。

    「白带 → 台面」的边界表现为：沿外法向亮度上升（dI/d(往外) > 0）。
    所以 score = -dI 的峰值就是我们要的那条边。
    """

    def __init__(self, gray, blur=3, mask=None):
        """mask: uint8 0/1，1 表示这个像素**被遮挡/不可信**（人、球、杂物）。"""
        g = gray.astype(np.float32)
        if blur:
            g = cv2.GaussianBlur(g, (blur, blur), 0)
        self.g = g
        self.gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        self.gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        self.h, self.w = g.shape
        self.mask = None
        if mask is not None:
            # 略微膨胀，把遮挡边缘的过渡带也吃掉
            k = np.ones((3, 3), np.uint8)
            self.mask = cv2.dilate((mask > 0).astype(np.uint8), k, iterations=1)

    def _masked(self, pts):
        """点是否落在遮挡区。"""
        if self.mask is None:
            return np.zeros(len(pts), bool)
        xs = np.clip(pts[:, 0], 0, self.w - 1).astype(np.int32)
        ys = np.clip(pts[:, 1], 0, self.h - 1).astype(np.int32)
        return self.mask[ys, xs] > 0

    def _sample(self, field, pts):
        xs = np.clip(pts[:, 0], 0, self.w - 1).astype(np.float32)
        ys = np.clip(pts[:, 1], 0, self.h - 1).astype(np.float32)
        return cv2.remap(field, xs.reshape(-1, 1), ys.reshape(-1, 1),
                         cv2.INTER_LINEAR).ravel()

    def resid(self, pts2d, nrm, search=5.0, step=0.5, use="drop", min_contrast=6.0,
              whalf=None, verify_ridge=False, verify_thr=10.0, verify_off=3.0):
        """→ (残差 d(N,), 权重 w(N,), 观测点 obs(N,2))。d>0 = 边缘在投影点外侧。

        方向约定：n 指向台面内部，所以「往外」= -n。
        use="drop"：内沿「台面(深) → 白带(亮)」，沿往外亮度上升 ⇒ score = +dI。
        use="ridge"：白带是窄亮脊——中心比内沿、外沿都亮。
        verify_ridge：在找到峰之后**再验一次**「峰处比内侧 3 px 明显更亮」。
            这一条专治「远角附近桌沿/地板上的强边缘被误当成白线」——
            地板上的边缘两侧都是地板，峰内不亮，会被拒。
        """
        N = len(pts2d)
        if N == 0:
            return np.zeros(0), np.zeros(0), pts2d.copy()
        offs = np.arange(-search, search + 1e-9, step)
        K = len(offs)
        u = -np.asarray(nrm, float)                      # 外法向
        base = pts2d[:, None, :] + offs[None, :, None] * u[:, None, :]   # (N,K,2)
        if use == "ridge" and whalf is not None:
            wh = np.asarray(whalf, float).reshape(N, 1, 1)
            inner = base
            mid = base + wh * u[:, None, :]
            outer = base + 2 * wh * u[:, None, :]
            Ii = self._sample(self.g, inner.reshape(-1, 2)).reshape(N, K)
            Im = self._sample(self.g, mid.reshape(-1, 2)).reshape(N, K)
            Io = self._sample(self.g, outer.reshape(-1, 2)).reshape(N, K)
            score = Im - 0.5 * (Ii + Io)
        else:
            Pf = base.reshape(-1, 2)
            gxs = self._sample(self.gx, Pf).reshape(N, K)
            gys = self._sample(self.gy, Pf).reshape(N, K)
            dI = -(gxs * nrm[:, 0:1] + gys * nrm[:, 1:2])     # dI / d(往外)
            score = dI if use == "drop" else np.abs(dI)
        k = np.argmax(score, axis=1)
        rows = np.arange(N)
        best = score[rows, k]
        contrast = best - np.median(score, axis=1)
        # 抛物线亚像素
        kk = np.clip(k, 1, K - 2)
        a = score[rows, kk - 1]
        b = score[rows, kk]
        c = score[rows, kk + 1]
        den = a - 2 * b + c
        sub = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0.0)
        val = offs[k] + sub * step
        ok = (contrast >= min_contrast) & (k >= 1) & (k <= K - 2) & (np.abs(val) < search - 0.75)
        d = np.where(ok, val, 0.0)
        obs = pts2d - d[:, None] * nrm
        if self.mask is not None:
            bad = self._masked(obs)
            ok = ok & (~bad)
            d = np.where(ok, d, 0.0)
            obs = pts2d - d[:, None] * nrm
        if verify_ridge and ok.any():
            # 峰处应当比「内侧 verify_off 像素」明显更亮（白线 vs 台面）
            pm = obs
            Ip = self._sample(self.g, pm)
            Ii = self._sample(self.g, pm + verify_off * nrm)
            ok = ok & ((Ip - Ii) > verify_thr)
            d = np.where(ok, d, 0.0)
            obs = pts2d - d[:, None] * nrm
        return d, ok.astype(float), obs


def _edge_resid_from_pts(gray, pts2d, nrm, search=5.0, step=0.5,
                         use="drop", min_contrast=6.0, field=None):
    """兼容接口：允许传入已缓存的 EdgeField。"""
    f = field if field is not None else EdgeField(gray)
    return f.resid(pts2d, nrm, search=search, step=step, use=use,
                   min_contrast=min_contrast)


def _parab_peak(vals, idx):
    """三点抛物线亚像素峰位置（相对 idx 的偏移，单位=采样步长）。"""
    if idx <= 0 or idx >= len(vals) - 1:
        return 0.0
    a, b, c = vals[idx - 1], vals[idx], vals[idx + 1]
    den = a - 2 * b + c
    if abs(den) < 1e-9:
        return 0.0
    return float(0.5 * (a - c) / den)


def _edge_samples(quad, n_per_edge, margin=0.06):
    """沿四边形四条边按固定参数采样，返回 (点, 内向法向)。

    采样顺序与 `_samples3d` 完全一致（4 条边 × n_per_edge），这样 2D 重采样与
    3D 投影点可以逐点对应。
    """
    q = np.asarray(quad, float).reshape(4, 2)
    ss = np.linspace(margin, 1 - margin, n_per_edge)
    pts = []
    for i in range(4):
        A, B = q[i], q[(i + 1) % 4]
        for s in ss:
            pts.append((1 - s) * A + s * B)
    pts = np.array(pts, float)
    eidx = np.repeat(np.arange(4), n_per_edge)
    return pts, _normals2d(q, eidx)


def edge_residuals(gray, quad, search=5.0, step=0.5, n_per_edge=28,
                   use="drop", min_contrast=6.0, field=None):
    """沿每条边的法向找「白带 → 台面」的下降沿，返回 (残差 px, 权重, 诊断)。

    残差符号：正 = 检出的边缘在投影线的**外侧**（法向朝内，越往外越负）。
    """
    pts, nrm = _edge_samples(quad, n_per_edge)
    if len(pts) == 0:
        return np.zeros(0), np.zeros(0), dict(ok=0, n=0)
    d, w, _ = _edge_resid_from_pts(gray, pts, nrm, search=search, step=step,
                                   use=use, min_contrast=min_contrast, field=field)
    return d, w, dict(ok=int(w.sum()), n=len(w))


def refine_pose(gray, f, pose, w, h, l=L_INNER, ww=W_INNER,
                search=5.0, n_per_edge=28, iters=16, huber=1.2,
                min_keep=0.45, use="drop", field=None, verbose=False,
                verify_ridge=False, verify_thr=10.0):
    """★ 把内沿矩形配到「白带→台面」的边缘上（LM + Huber）。

    参数是 6 维位姿，残差是每个采样点沿法向到边缘的距离。3D 采样点固定，
    投影后取法向——这样数值雅可比是对的。

    注意：`pose` 必须对应到**外沿矩形 2.74×1.525**（用 pose_from_quad 得到），
    内部自动换成内沿矩形 2.70×1.485 来做配准。
    """
    K = K_of(f, w, h)
    P3, eidx = _samples3d(l, ww, n_per_edge)
    P3o, _ = _samples3d(l + 2 * WHITE_W, ww + 2 * WHITE_W, n_per_edge)
    N = len(P3)
    F = field if field is not None else EdgeField(gray)
    p = np.concatenate([np.asarray(pose["rvec"], float).reshape(3),
                        np.asarray(pose["tvec"], float).reshape(3)])

    def proj(pp, P=None):
        pr, _ = cv2.projectPoints(P3 if P is None else P, pp[:3], pp[3:], K, None)
        return pr.reshape(-1, 2)

    def whalf_of(pp):
        pri = proj(pp)
        pro = proj(pp, P3o)
        return 0.5 * np.linalg.norm(pro - pri, axis=1)

    lam = 1e-3
    best_cost = None
    hist = []
    for it in range(iters):
        pts2d = proj(p)
        q = project_rect(dict(rvec=p[:3], tvec=p[3:]), f, w, h, l, ww)
        nrm = _normals2d(q, eidx)
        wh = whalf_of(p) if use == "ridge" else None
        res, wgt, obs = F.resid(pts2d, nrm, search=search, use=use, whalf=wh,
                                verify_ridge=verify_ridge, verify_thr=verify_thr)
        if wgt.sum() < min_keep * N:
            return dict(rvec=p[:3], tvec=p[3:]), dict(
                ok=False, reason="边缘证据不足", ok_ratio=float(wgt.mean()), iters=it)
        J = np.zeros((N, 6))
        for j in range(6):
            pj = p.copy()
            pj[j] += 1e-5
            J[:, j] = (((proj(pj) - pts2d) * nrm).sum(axis=1)) / 1e-5
        r = res.copy()
        a = np.abs(r)
        hw = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-9)) * wgt
        Jw = J * hw[:, None]
        rw = r * hw
        H = Jw.T @ Jw + lam * np.eye(6)
        g = Jw.T @ rw
        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        sl = np.linalg.norm(dp[:3]) + np.linalg.norm(dp[3:])
        if sl > 0.30:
            dp *= 0.30 / sl
        cand = p + dp
        if cand[5] <= 0.15:
            break
        cpts = proj(cand)
        cq = project_rect(dict(rvec=cand[:3], tvec=cand[3:]), f, w, h, l, ww)
        cnrm = _normals2d(cq, eidx)
        cwh = whalf_of(cand) if use == "ridge" else None
        cres, cwgt, _ = F.resid(cpts, cnrm, search=search, use=use, whalf=cwh,
                                verify_ridge=verify_ridge, verify_thr=verify_thr)
        cost = float(np.sum(np.minimum(np.abs(cres), huber * 4) ** 2 * cwgt) /
                     max(cwgt.sum(), 1))
        if best_cost is None or cost < best_cost - 1e-7:
            p = cand
            best_cost = cost
            lam = max(lam * 0.4, 1e-7)
            hist.append(cost)
        else:
            lam *= 8.0
            if lam > 1e5:
                break
        if len(hist) >= 3 and abs(hist[-2] - hist[-1]) < 1e-5:
            break
    pts2d = proj(p)
    q = project_rect(dict(rvec=p[:3], tvec=p[3:]), f, w, h, l, ww)
    nrm = _normals2d(q, eidx)
    wh = whalf_of(p) if use == "ridge" else None
    res, wgt, _ = F.resid(pts2d, nrm, search=search, use=use, whalf=wh,
                          verify_ridge=verify_ridge, verify_thr=verify_thr)
    out = dict(rvec=p[:3], tvec=p[3:])
    m = wgt > 0
    info = dict(ok=bool(wgt.mean() >= min_keep), ok_ratio=float(wgt.mean()),
                res_med=float(np.median(np.abs(res[m]))) if m.any() else 999.0,
                res_mean=float(np.mean(np.abs(res[m]))) if m.any() else 999.0,
                iters=len(hist), cost=best_cost)
    if verbose:
        print("    refine: ok=%.2f res_med=%.2f it=%d" % (info["ok_ratio"], info["res_med"], info["iters"]))
    return out, info


def refine_pose_ms(gray, f, pose, w, h, l=L_INNER, ww=W_INNER,
                   searches=(18.0, 11.0, 7.0, 4.5), n_per_edge=28, huber=1.2,
                   min_keep=0.45, use="drop", field=None, verbose=False,
                verify_ridge=False, verify_thr=10.0):
    """多尺度精配准：搜索窗从大到小，逐级加细。收敛域 ≈ 最大搜索窗。"""
    F = field if field is not None else EdgeField(gray)
    cur = pose
    infos = []
    for s in searches:
        cur, info = refine_pose(gray, f, cur, w, h, l=l, ww=ww, search=s,
                                n_per_edge=n_per_edge, huber=huber,
                                min_keep=min_keep, use=use, field=F, verbose=verbose,
                                verify_ridge=verify_ridge)
        infos.append(dict(search=s, **info))
        if not info.get("ok", False) and info.get("reason") == "边缘证据不足":
            break
    last = infos[-1] if infos else {}
    okr = float(last.get("ok_ratio", 0.0))
    return cur, dict(ok=bool(okr >= min_keep), ok_ratio=okr,
                     res_med=last.get("res_med", 999.0),
                     stages=infos)


def fit_pose_f(gray, q_hint, w, h, f_range=(0.35, 2.6), n_f=24, fine=True,
               use="drop", field=None, min_ok=0.35, verbose=False):
    """★ 联合定焦距和位姿：把 f 当未知量做剖面扫描。

    ## 为什么必须这样

    单张图的 4 个角**不足以稳定定 f**：`table_detect.rect_aspect` 给的值在
    退化成"近正面视角"时会错到 1.5 倍（实测 ball_trajectory__back：
    rect 给 979，但用边缘证据一扫，真正自洽的 f 在 640 附近，四角残差
    从 12.0 px 掉到 1.9 px）。f 错 1.5 倍，3D 位姿和深度就全错。

    但 f 也不是不可解：4 条边线的位置（不是 4 个角点）在透视下对 f 很敏感——
    f 决定"对边汇聚得多快"。所以这里对 f 做剖面扫描，每个 f 都跑一次
    6DoF 边缘精配准，取「边缘残差小 + 覆盖率高」的那个。

    返回 dict(f, pose, info, profile=[(f, res_med, ok_ratio, score), ...])
    """
    maxd = float(max(w, h))
    F = field if field is not None else EdgeField(gray)
    best = None
    prof = []

    def try_f(f):
        nonlocal best
        c = pose_candidates(q_hint, f, w, h, L_TABLE, W_TABLE, top_n=1)
        if not c:
            return None
        pose, info = refine_pose_ms(gray, f, c[0], w, h, field=F, use=use)
        if not np.isfinite(info.get("res_med", 999)):
            return None
        sc = -min(info["res_med"], 8.0) + 3.0 * info["ok_ratio"]
        if info["ok_ratio"] < min_ok:
            sc -= 2.0
        prof.append((f, info["res_med"], info["ok_ratio"], sc))
        if best is None or sc > best[0]:
            best = (sc, f, pose, info)
        return sc

    for fr in np.linspace(f_range[0], f_range[1], n_f):
        try_f(fr * maxd)
    if best is None:
        return None
    if fine:
        f0 = best[1]
        for f in np.arange(f0 - 0.08 * maxd, f0 + 0.08 * maxd + 1e-9, 0.02 * maxd):
            try_f(float(f))
    out = dict(f=best[1], pose=best[2], info=best[3], score=best[0], profile=prof)
    if verbose:
        print("    fit_pose_f: f=%.0f (%.3f*max) res=%.2f ok=%.2f"
              % (out["f"], out["f"] / maxd, out["info"]["res_med"], out["info"]["ok_ratio"]))
    return out


def refine_pose_frames(grays, f, pose, w, h, l=L_INNER, ww=W_INNER,
                       searches=(16.0, 10.0, 6.0, 4.0), n_per_edge=28,
                       huber=1.2, min_keep=0.35, use="drop", fields=None,
                       verbose=False, verify_ridge=False, verify_thr=10.0):
    """★★ 多帧联合精配准：**同一个台面位姿**去解释所有帧的边缘。

    固定机位下台面一动不动，所以 N 帧的边残差可以拼成一个大方程组共用 6 个
    位姿参数——等效于把 N 帧的证据叠加，抖动按 1/√N 收敛。这是"固定机位"
    这个场景里最省力也最有效的精度来源。

    返回 (pose, info)
    """
    K = K_of(f, w, h)
    P3, eidx = _samples3d(l, ww, n_per_edge)
    P3o, _ = _samples3d(l + 2 * WHITE_W, ww + 2 * WHITE_W, n_per_edge)
    N = len(P3)
    Fs = fields if fields is not None else [EdgeField(g) for g in grays]
    nfr = len(Fs)
    p = np.concatenate([np.asarray(pose["rvec"], float).reshape(3),
                        np.asarray(pose["tvec"], float).reshape(3)])

    def proj(pp, P=None):
        pr, _ = cv2.projectPoints(P3 if P is None else P, pp[:3], pp[3:], K, None)
        return pr.reshape(-1, 2)

    def gather(pp, search):
        """→ (res(N*nfr), wgt, J(N*nfr,6), 覆盖率)"""
        pts = proj(pp)
        q = project_rect(dict(rvec=pp[:3], tvec=pp[3:]), f, w, h, l, ww)
        nrm = _normals2d(q, eidx)
        wh = None
        if use == "ridge":
            pro = proj(pp, P3o)
            wh = 0.5 * np.linalg.norm(pro - pts, axis=1)
        res, wgt = [], []
        J = np.zeros((N * nfr, 6))
        for k, F in enumerate(Fs):
            d, ww_, _ = F.resid(pts, nrm, search=search, use=use, whalf=wh,
                                verify_ridge=verify_ridge, verify_thr=verify_thr)
            res.append(d)
            wgt.append(ww_)
        Jl = np.zeros((N, 6))
        for j in range(6):
            pj = pp.copy()
            pj[j] += 1e-5
            Jl[:, j] = (((proj(pj) - pts) * nrm).sum(axis=1)) / 1e-5
        J = np.tile(Jl, (nfr, 1))
        return np.concatenate(res), np.concatenate(wgt), J

    lam = 1e-3
    best = None
    hist = []
    for s in searches:
        for it in range(14):
            r, wgt, J = gather(p, s)
            m = N * nfr
            if wgt.sum() < min_keep * m:
                return dict(rvec=p[:3], tvec=p[3:]), dict(
                    ok=False, reason="边缘证据不足", ok_ratio=float(wgt.mean()),
                    res_med=999.0, n_frames=nfr, stages=[])
            a = np.abs(r)
            hw = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-9)) * wgt
            Jw = J * hw[:, None]
            H = Jw.T @ Jw + lam * np.eye(6)
            g = Jw.T @ (r * hw)
            try:
                dp = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            sl = np.linalg.norm(dp[:3]) + np.linalg.norm(dp[3:])
            if sl > 0.25:
                dp *= 0.25 / sl
            cand = p + dp
            if cand[5] <= 0.15:
                break
            r2, w2, _ = gather(cand, s)
            cost = float(np.sum(np.minimum(np.abs(r2), huber * 4) ** 2 * w2) /
                         max(w2.sum(), 1))
            if best is None or cost < best[0] - 1e-8:
                p = cand
                best = (cost, cost)
                lam = max(lam * 0.4, 1e-7)
                hist.append(cost)
            else:
                lam *= 8.0
                if lam > 1e5:
                    break
    # 末次评估用一个"够宽"的窗口：最后一层往往比噪声还窄，全判失败会报 999
    eval_search = max(min(float(searches[-2]) if len(searches) > 1 else 4.0, 6.0), 2.0)
    r, wgt, _ = gather(p, eval_search)
    m = wgt > 0
    info = dict(ok=bool(wgt.mean() >= min_keep), ok_ratio=float(wgt.mean()),
                res_med=float(np.median(np.abs(r[m]))) if m.any() else 999.0,
                n_frames=nfr, iters=len(hist))
    if verbose:
        print("    multi(%d帧): ok=%.2f res_med=%.2f" % (nfr, info["ok_ratio"], info["res_med"]))
    return dict(rvec=p[:3], tvec=p[3:]), info


# ---------------------------------------------------------------- 打分/自检

def white_score(gray, quad, n_per_edge=20, search=4.0):
    """白线证据：投影边上「亮于两侧」的程度（0-1）。"""
    g = gray.astype(np.float32)
    pts, nrm = _edge_samples(quad, n_per_edge)
    if len(pts) == 0:
        return 0.0
    I0 = _sample(g, pts)
    Io = _sample(g, pts - search * nrm)
    Ii = _sample(g, pts + search * nrm)
    side = 0.5 * (Io + Ii)
    d = I0 - side
    return float(np.mean(d > 4.0))


def inner_contrast(gray, quad, inset=0.06):
    """台面内部应当比白带暗、且颜色均匀。返回 (内部均值, 白带均值, 内部标准差)。"""
    g = gray.astype(np.float32)
    q = np.asarray(quad, float).reshape(4, 2)
    ctr = q.mean(axis=0)
    inner = q + (ctr - q) * inset
    mask = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(mask, [inner.astype(np.int32)], 1)
    vals = g[mask > 0]
    if len(vals) < 20:
        return 0, 0, 999
    return float(vals.mean()), float(g[_sample(g, np.asarray([ctr])).astype(int)[0]] if False else 0), float(vals.std())


def quad_iou(q1, q2):
    a = np.asarray(q1, np.float32)
    b = np.asarray(q2, np.float32)
    x0 = int(min(a[:, 0].min(), b[:, 0].min())) - 4
    y0 = int(min(a[:, 1].min(), b[:, 1].min())) - 4
    x1 = int(max(a[:, 0].max(), b[:, 0].max())) + 4
    y1 = int(max(a[:, 1].max(), b[:, 1].max())) + 4
    m1 = np.zeros((y1 - y0, x1 - x0), np.uint8)
    m2 = m1.copy()
    cv2.fillPoly(m1, [(a - [x0, y0]).astype(np.int32)], 1)
    cv2.fillPoly(m2, [(b - [x0, y0]).astype(np.int32)], 1)
    inter = float(np.logical_and(m1, m2).sum())
    uni = float(np.logical_or(m1, m2).sum())
    return inter / uni if uni > 0 else 0.0


def corner_err_px(qa, qb, best_perm=True):
    """四角误差（px）：对 8 种对应取逐角距离的均值最小。返回 (均值, 最大, 各角)。"""
    a = np.asarray(qa, float).reshape(4, 2)
    b = np.asarray(qb, float).reshape(4, 2)
    if not best_perm:
        d = np.linalg.norm(a - b, axis=1)
        return float(d.mean()), float(d.max()), d.tolist()
    best = None
    for k in range(4):
        for sgn in (1, -1):
            r = np.roll(b, -k, axis=0)
            if sgn < 0:
                r = r[::-1]
            d = np.linalg.norm(a - r, axis=1)
            if best is None or d.mean() < best.mean():
                best = d
    return float(best.mean()), float(best.max()), best.tolist()



# ---------------------------------------------------------------- 路径/IO 工具

def dir_of(sk):
    """场次名 → 安全的目录名（Windows 下 OpenCV 读写中文路径会失败）。"""
    import hashlib
    if all(ord(c) < 128 for c in sk):
        return sk.replace("/", "_")
    return "s_" + hashlib.md5(sk.encode("utf-8")).hexdigest()[:8]


def imread_safe(path):
    """读图（支持中文路径）。失败返回 None。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_safe(path, img, quality=95):
    """写图（支持中文路径）。"""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return False
    try:
        buf.tofile(path)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- 合成自测

def _render_scene(rng, W=1280, H=720, cam_h=1.6, dist=3.6, yaw=0.35, pitch=-18.0,
                  roll=2.0, f=None, noise=2.0, occl=0, net=True):
    """渲染一张合成台面图 + 真值四角。返回 (gray, quad_true, pose_true, f)。"""
    f = f if f else 1.0 * W
    K = K_of(f, W, H)
    # 台面系 → 相机系：相机在 (dx,dy,cam_h)，看向台面中心
    C = np.array([dist * math.sin(yaw), -dist * math.cos(yaw), cam_h], float)
    target = np.array([0, 0, 0], float)
    zc = target - C
    zc /= np.linalg.norm(zc)
    up = np.array([0, 0, 1.0])
    xc = np.cross(zc, up)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.stack([xc, yc, zc])          # world(台面系) → cam
    t = -R @ C
    rvec, _ = cv2.Rodrigues(R)
    pose = dict(rvec=rvec.reshape(3), tvec=t.reshape(3))
    # 画：地板 + 台面 + 白边 + 桌腿 + 网
    img = np.full((H, W), 70, np.uint8)
    def proj_pts(P):
        pr, _ = cv2.projectPoints(np.asarray(P, float), R, t, K, None)
        return pr.reshape(-1, 2)
    # 地板（大矩形）
    fl = proj_pts([[-8, -8, -0.76], [8, -8, -0.76], [8, 8, -0.76], [-8, 8, -0.76]])
    cv2.fillPoly(img, [fl.astype(np.int32)], 110)
    # 台面（深色）+ 白边
    top = proj_pts(rect3d(L_TABLE, W_TABLE))
    cv2.fillPoly(img, [top.astype(np.int32)], 70)
    inner = proj_pts(rect3d(L_INNER, W_INNER))
    cv2.fillPoly(img, [inner.astype(np.int32)], 45)
    # 中线（3mm，沿长边）
    mid = proj_pts([[-L_INNER / 2, 0, 0], [L_INNER / 2, 0, 0]])
    cv2.line(img, tuple(mid[0].astype(int)), tuple(mid[1].astype(int)), 190, 1, cv2.LINE_AA)
    if net:
        nl = proj_pts([[0, -W_TABLE / 2, NET_H], [0, W_TABLE / 2, NET_H]])
        nl2 = proj_pts([[0, -W_TABLE / 2, 0], [0, W_TABLE / 2, 0]])
        cv2.line(img, tuple(nl[0].astype(int)), tuple(nl[1].astype(int)), 205, 2, cv2.LINE_AA)
        for k in range(9):
            yy = -W_TABLE / 2 + W_TABLE * k / 8.0
            seg = proj_pts([[0, yy, 0], [0, yy, NET_H]])
            cv2.line(img, tuple(seg[0].astype(int)), tuple(seg[1].astype(int)), 130, 1, cv2.LINE_AA)
    # 桌腿
    for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        a = proj_pts([[sx * (L_TABLE / 2 - 0.15), sy * (W_TABLE / 2 - 0.12), 0]])[0]
        b = proj_pts([[sx * (L_TABLE / 2 - 0.18), sy * (W_TABLE / 2 - 0.14), -0.76]])[0]
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), 55, 3, cv2.LINE_AA)
    if occl:
        for _ in range(occl):
            cx, cy = rng.randint(W // 8, W * 7 // 8), rng.randint(H // 3, H * 7 // 8)
            cv2.rectangle(img, (cx - 40, cy - 110), (cx + 40, cy + 110), int(rng.randint(20, 200)), -1)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = np.clip(img.astype(np.float32) + rng.randn(H, W) * noise, 0, 255).astype(np.uint8)
    return img, top, pose, f


def self_test():
    rng = np.random.RandomState(44)
    fails = []
    print("== 合成自测 A：焦距反推 ==")
    for trial in range(5):
        f0 = rng.uniform(0.7, 1.6) * 1280
        img, qt, pt, f = _render_scene(rng, f=f0, noise=0.5, occl=0)
        fe = focal_from_quad(qt, 1280, 720)
        rel = abs(fe - f0) / f0 if fe else 9.9
        print("  真值 f=%.0f  反推 f=%s  相对误差 %.3f  %s"
              % (f0, "None" if fe is None else "%.0f" % fe, rel, "PASS" if rel < 0.1 else "FAIL"))
        if rel >= 0.1:
            fails.append(("focal", f0, fe))

    print("\n== 合成自测 B：精配准收敛域（初值 = 真值四角 + 各向随机偏移 e px）==")
    print("  e(px)  成功(<1px)  中位残差  平均末误差")
    for e in (2, 5, 10, 20, 40):
        ok = 0
        errs, meds = [], []
        n_try = 8
        for trial in range(n_try):
            cam_h = rng.uniform(0.9, 2.4)
            dist = rng.uniform(2.6, 6.0)
            yaw = rng.uniform(-0.9, 0.9)
            noise = rng.uniform(1.0, 4.0)
            occl = rng.randint(0, 3)
            img, qt, pt, f = _render_scene(rng, cam_h=cam_h, dist=dist, yaw=yaw,
                                           noise=noise, occl=occl)
            W, H = img.shape[1], img.shape[0]
            q0 = qt + rng.randn(4, 2) * e * 0.6
            cand = pose_candidates(q0, f, W, H, L_TABLE, W_TABLE, top_n=1)
            if not cand:
                continue
            p0 = cand[0]
            F = EdgeField(img)
            pose_r, info = refine_pose_ms(img, f, p0, W, H, field=F)
            qr = quad_from_pose(pose_r, f, W, H)
            em, ex, _ = corner_err_px(qt, qr)
            errs.append(em)
            meds.append(info.get("res_med", 999))
            if em < 1.0:
                ok += 1
        print("  %4d   %2d/%2d     %6.2f    %6.2f"
              % (e, ok, n_try, float(np.median(meds)) if meds else -1,
                 float(np.mean(errs)) if errs else -1))
        if e <= 10 and ok < n_try * 0.75:
            fails.append(("converge", e, ok, n_try))

    print("\n自测结果：%s（失败 %d 项）" % ("全过" if not fails else "有失败", len(fails)))
    return not fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        ok = self_test()
        sys.exit(0 if ok else 1)
    print(__doc__)
