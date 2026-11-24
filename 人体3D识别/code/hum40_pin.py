#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步（B 档）之二：逐脚接触约束的后处理优化（scipy，不训练）。

要解决什么：
  M2 每帧独立回归，脚会整体漂；M3 只会把**整个人**上下平移，
  所以「右脚贴地、左脚飘 10 cm」这种修不掉（v21 左脚 9.7–11.4 cm）。
  这里改成**逐脚**：着地的那只脚钉在地面上、水平不许滑；摆动帧放开；
  骨长不变；2D 观测尽量不动。

变量与残差（全部换成「米」，这样像素项和接触项能直接比）：
  X          (N,17,3) 世界系关节位置（球台系 z 向上；无标定场次用拟合平面）
  1) 2D      (u−u_obs)/(f/z)，权重 1.0               ← 唯一真实观测
  2) 骨长    (|p_a−p_b| − L)，L 取 M2 全段中位，权重 5.0
  3) 先验    (X − X_M2)，权重 0.15                    ← 只防没 2D 的关节跑飞
  4) 接触竖直 (z_踝 − 地面)，权重 8.0                 ← 逐脚、只在着地帧
  5) 接触水平 (x−x_ref, y−y_ref)，权重 3.0            ← 每段着地各自定参考，允许 1–2 cm 滚动
  6) 平滑    (X[f−1] − 2X[f] + X[f+1])，权重 0.8      ← 抑制「抽一下」

解法：稀疏 Gauss-Newton / LM，线性子问题用共轭梯度（变量 ~19k，直接 LU 会爆内存）。
逐个关节的 ±30 cm 上下界防止跑飞。
所有权重/门槛在 `hum40_cfg.json`，看结果之前已冻结。

自检：python analysis/hum40_pin.py --self-test
"""
import argparse
import json

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

import hum40_contact as C   # noqa: E402  同目录

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
ANK = C.ANKLES


def project(Xc, K):
    uvh = np.asarray(Xc, dtype=np.float64) @ np.asarray(K, dtype=np.float64).T
    z = uvh[..., 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvh[..., :2] / np.where(z > 1e-6, z, np.nan)
    return uv


def res_reproj_px(Xw, kp2d, conf, K, R, t, conf_min):
    """只算重投影像素误差（诊断用，和 032 的 reproj_px_median 同口径）。"""
    Xc = C.world_to_cam(Xw, R, t)
    uv = project(Xc, K)
    ok = (conf >= conf_min) & np.isfinite(uv).all(2) & np.isfinite(kp2d[..., :2]).all(2)
    if not ok.any():
        return None
    d = np.linalg.norm(uv - kp2d[..., :2], axis=2)[ok]
    return {"median": round(float(np.median(d)), 2),
            "p90": round(float(np.percentile(d, 90)), 2),
            "mean": round(float(d.mean()), 2), "n": int(ok.sum())}


def bone_lengths(X):
    return np.array([np.median(np.linalg.norm(X[:, b] - X[:, a], axis=1)) for a, b in BONES])


def bone_dev_mm(X, L):
    d = [np.abs(np.linalg.norm(X[:, b] - X[:, a], axis=1) - L[k])
         for k, (a, b) in enumerate(BONES)]
    return float(np.median(np.concatenate(d)) * 1000)


def smooth_dev_mm(X):
    if len(X) < 3:
        return 0.0
    d2 = X[:-2] - 2 * X[1:-1] + X[2:]
    return float(np.median(np.linalg.norm(d2, axis=2)) * 1000)


def contact_report(Xw, ground_z, contact):
    z = Xw[:, ANK, 2] - ground_z
    out = {}
    for k, name in enumerate(("左", "右")):
        m = contact["mask"][:, k]
        if m.sum() >= 3:
            out[name] = {"n": int(m.sum()),
                         "p50_cm": round(float(np.median(np.abs(z[m]))) * 100, 2),
                         "signed_p50_cm": round(float(np.median(z[m])) * 100, 2),
                         "max_cm": round(float(np.max(np.abs(z[m]))) * 100, 2)}
        else:
            out[name] = None
    return out


def _build(X0w, kp2d, cf, K, R, t, ground_z, stance, cfg, x, need_jac):
    """残差与稀疏雅可比。X 用【世界系】，Xc = R·X + t。"""
    o = cfg["opt"]
    N, J, _ = X0w.shape
    L = _build.L
    w_r, w_b, w_p = o["w_reproj"], o["w_bone"], o["w_prior"]
    w_cz, w_cxy, w_s = o["w_contact_z"], o["w_contact_xy"], o["w_smooth"]

    X = x.reshape(N, J, 3)
    Xc = X @ R.T + np.asarray(t, dtype=np.float64).reshape(1, 1, 3)
    uvh = Xc @ np.asarray(K, dtype=np.float64).T
    zc = uvh[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = uvh[..., 0] / zc
        v = uvh[..., 1] / zc

    valid = (cf >= o["conf_min"]) & np.isfinite(kp2d[..., :2]).all(2) & (zc > 0.1)

    parts, rows, cols, vals = [], [], [], []
    row = 0

    def add(r, jac=None):
        """jac: (子行号, 列号, 值) 三元组列表，子行号从 0 起。"""
        nonlocal row
        st = row
        r = np.asarray(r, dtype=np.float64).ravel()
        parts.append(r)
        row += r.size
        if need_jac and jac:
            for sub, cc, vv in jac:
                rows.append(np.asarray(sub).ravel() + st)
                cols.append(np.asarray(cc).ravel())
                vals.append(np.asarray(vv, dtype=np.float64).ravel())
        return st

    # ---- 1) 2D 重投影（除以 f/z 换成米）
    fi, ji = np.nonzero(valid)
    if len(fi):
        xx, yy, zz = Xc[fi, ji, 0], Xc[fi, ji, 1], zc[fi, ji]
        s = float(K[0, 0]) / zz
        ru = (u[fi, ji] - kp2d[fi, ji, 0]) / s
        rv = (v[fi, ji] - kp2d[fi, ji, 1]) / s
        r = np.stack([ru, rv], axis=1).ravel()
        if need_jac:
            base = ((fi * J + ji) * 3)[:, None] + np.arange(3)[None, :]
            # r = (u−u_obs)/(f/z) = x + (cx−u_obs)·z/f 是**线性**的，
            # 所以 ∂r/∂z = (r − x)/z，不是 −x/z（早先少了一项 r/z）。
            g_u = R[0][None, :] - ((xx - ru) / zz)[:, None] * R[2][None, :]
            g_v = R[1][None, :] - ((yy - rv) / zz)[:, None] * R[2][None, :]
            rr = np.repeat(2 * np.arange(len(fi))[:, None] + np.arange(2)[None, :], 3, axis=1)
            jac = [(rr.ravel(), np.concatenate([base, base], axis=1).ravel(),
                    np.concatenate([g_u * w_r, g_v * w_r], axis=1).ravel())]
        else:
            jac = None
        add(r, jac)
    else:
        add(np.zeros(0))

    # ---- 2) 骨长
    blk, jacb = [], []
    for k, (a, b) in enumerate(BONES):
        d = X[:, b] - X[:, a]
        n = np.linalg.norm(d, axis=1)
        blk.append((n - L[k]) * w_b)
        if need_jac:
            u_ = d / np.maximum(n, 1e-9)[:, None]
            fr = np.arange(N)
            sub = (np.arange(N)[:, None] + k * N).repeat(3, 1)     # 行号在本块内
            for jj, sgn in ((b, +1.0), (a, -1.0)):
                cc = ((fr * J + jj) * 3)[:, None] + np.arange(3)[None, :]
                jacb.append((sub.ravel(), cc.ravel(), (sgn * w_b * u_).ravel()))
    add(np.concatenate(blk), jacb)

    # ---- 3) 先验（弱）
    idx = np.arange(3 * N * J)
    add(((X - X0w) * w_p).ravel(), [(idx, idx, np.full(idx.size, w_p))])

    # ---- 4/5) 接触：逐脚、逐段
    if stance:
        zres, xyres = [], []
        jz, jx, jy = [], [], []
        offz = 0
        offxy = 0
        for k in range(2):
            for fr, ref in [(f2, r2) for fk, f2, r2 in stance if fk == k]:
                zres.append((X[fr, ANK[k], 2] - ground_z) * w_cz)
                if need_jac:
                    cc = (fr * J + ANK[k]) * 3 + 2
                    jz.append((np.arange(fr.size) + offz, cc, np.full(fr.size, w_cz)))
                offz += fr.size

                xyres.append((X[fr, ANK[k], 0] - ref[0]) * w_cxy)
                xyres.append((X[fr, ANK[k], 1] - ref[1]) * w_cxy)
                if need_jac:
                    cx = (fr * J + ANK[k]) * 3 + 0
                    cy = (fr * J + ANK[k]) * 3 + 1
                    jx.append((np.arange(fr.size) + offxy, cx, np.full(fr.size, w_cxy)))
                    offxy += fr.size
                    jy.append((np.arange(fr.size) + offxy, cy, np.full(fr.size, w_cxy)))
                    offxy += fr.size
                else:
                    offxy += 2 * fr.size
        add(np.concatenate(zres), jz)
        add(np.concatenate(xyres), jx + jy)

    # ---- 6) 平滑（二阶差分）
    if N >= 3:
        d2 = X[:-2] - 2 * X[1:-1] + X[2:]
        if need_jac:
            M = N - 2
            base = ((np.arange(M)[:, None] * J + np.arange(J)[None, :]) * 3)
            rr = np.arange(3 * M * J).reshape(M, J, 3)
            jacs = []
            for shift, coef in ((0, +1.0), (J * 3, -2.0), (2 * J * 3, +1.0)):
                cc = base[:, :, None] + np.arange(3)[None, None, :] + shift
                jacs.append((rr.ravel(), cc.ravel(), np.full(rr.size, coef * w_s)))
        else:
            jacs = None
        add((d2 * w_s).ravel(), jacs)

    r = np.concatenate(parts) if parts else np.zeros(0)
    if not need_jac:
        return r, None, row
    Jm = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(row, x.size))
    return r, Jm, row


def optimize_free(X0w, kp2d, conf, K, R, t, ground_z, contact, cfg, verbose=False):
    """返回 (X_out, diag)。X0w/kp2d/conf: (N,17,3)；R,t: world->cam。"""
    o = cfg["opt"]
    N, J, _ = X0w.shape
    R = np.asarray(R, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    X0w = np.asarray(X0w, dtype=np.float64)
    kp2d = np.asarray(kp2d, dtype=np.float64)
    cf = np.asarray(conf, dtype=np.float64)

    _build.L = bone_lengths(X0w)
    x0 = X0w.reshape(-1).copy()
    lo = x0 - o["max_corr_m"]
    hi = x0 + o["max_corr_m"]
    stance = [(s["foot"], np.arange(s["start"], s["end"] + 1), s["ref_xy"])
              for s in contact["segments"]]

    def build(x, need_jac):
        return _build(X0w, kp2d, cf, K, R, t, ground_z, stance, cfg, x, need_jac)

    x = x0.copy()
    r, Jm, _ = build(x, True)
    cost = 0.5 * float(r @ r)
    lam = 1e-2
    it_used = 0
    for it in range(int(o["max_iter"])):
        it_used = it + 1
        A = (Jm.T @ Jm).tocsr()
        g = Jm.T @ r
        diag = A.diagonal()
        M = A + sp.diags(lam * (diag + 1e-6))
        delta, _info = cg(M, -g, maxiter=int(o["cg_maxiter"]), rtol=1e-7, atol=0)
        if not np.isfinite(delta).all():
            lam *= 10
            continue
        trial = np.clip(x + delta, lo, hi)
        r2, J2, _ = build(trial, True)
        c2 = 0.5 * float(r2 @ r2)
        if c2 < cost:
            rel = (cost - c2) / max(cost, 1e-12)
            x, r, Jm, cost = trial, r2, J2, c2
            lam = max(lam * 0.3, 1e-10)
            if verbose:
                print("    it%02d cost %.6g λ %.1e Δ%.3g" % (it, cost, lam, rel))
            if rel < o["ftol"] or float(np.linalg.norm(delta)) < o["xtol"]:
                break
        else:
            lam *= 5.0
            if lam > 1e8:
                break

    X_out = x.reshape(N, J, 3)
    diag = {
        "iterations": it_used,
        "cost": round(float(cost), 6),
        "reproj_before": res_reproj_px(X0w, kp2d, cf, K, R, t, o["conf_min"]),
        "reproj_after": res_reproj_px(X_out, kp2d, cf, K, R, t, o["conf_min"]),
        "bone_dev_mm_before": round(bone_dev_mm(X0w, _build.L), 3),
        "bone_dev_mm_after": round(bone_dev_mm(X_out, _build.L), 3),
        "smooth_mm_before": round(smooth_dev_mm(X0w), 3),
        "smooth_mm_after": round(smooth_dev_mm(X_out), 3),
        "contact_before": contact_report(X0w, ground_z, contact),
        "contact_after": contact_report(X_out, ground_z, contact),
        "max_move_cm": round(float(np.abs(X_out - X0w).max()) * 100, 2),
        "move_p50_cm": round(float(np.median(np.abs(X_out - X0w))) * 100, 2),
    }
    return X_out, diag



LEG_J = (C.L_KN, C.R_KN, C.L_AN, C.R_AN)
LEG_IDX = {j: i for i, j in enumerate(LEG_J)}


def _build_rz(X0w, kp2d, cf, K, R, t, ground_z, stance, cfg, x, need_jac):
    """v3 参数化（采用）：X = X0 + dz[f]·上 + 腿的偏移 delta[f,4,3]。

    只让「竖直方向的整体平移」+「四条腿（膝/踝）」动，**上身一个点不动、水平方向整体不动**。

    这是被两次失败逼出来的：
      v1（17 个关节全自由）→ 2D 项把踝/膝拖着走，23% 的帧踝点顶到 30 cm 上限，
         重投影 17→3 px，那不是钉脚，是把骨架重新拟合到 2D 点上；
      v2（整体平移 3 个方向都放开）→ 深度方向是规范自由度（2D 对深度几乎不敏感），
         人整体被推远 37 cm，腿只动 4 cm。
    所以这里：整体只许上下（和 M3 同类），左右前后保持 M2 的位置，脚的前后差异用腿吸收。
    """
    o = cfg["opt"]
    N, J, _ = X0w.shape
    L = _build.L
    dz = x[:N]
    dl = x[N:].reshape(N, 4, 3)
    X = X0w + dz[:, None, None] * np.array([0.0, 0.0, 1.0])
    X[:, LEG_J, :] += dl

    Xc = X @ R.T + t.reshape(1, 1, 3)
    uvh = Xc @ K.T
    zc = uvh[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = uvh[..., 0] / zc
        v = uvh[..., 1] / zc

    w_r, w_b, w_p = o["w_reproj"], o["w_bone"], o["w_prior"]
    w_cz, w_cxy, w_s = o["w_contact_z"], o["w_contact_xy"], o["w_smooth"]
    valid = (cf >= o["conf_min"]) & np.isfinite(kp2d[..., :2]).all(2) & (zc > 0.1)

    parts, rows, cols, vals = [], [], [], []
    row = 0

    def add(r, jac=None):
        nonlocal row
        st = row
        r = np.asarray(r, dtype=np.float64).ravel()
        parts.append(r)
        row += r.size
        if need_jac and jac:
            for ii, (sub, cc, vv) in enumerate(jac):
                a_, b_, c_ = np.asarray(sub).ravel(), np.asarray(cc).ravel(), np.asarray(vv).ravel()
                if not (a_.size == b_.size == c_.size):
                    raise ValueError("块内第 %d 段雅可比长度不一致：row %d col %d val %d"
                                     % (ii, a_.size, b_.size, c_.size))
                rows.append(a_ + st)
                cols.append(b_)
                vals.append(c_)
        return st

    # 1) 2D
    fi, ji = np.nonzero(valid)
    if len(fi):
        xx, yy, zz = Xc[fi, ji, 0], Xc[fi, ji, 1], zc[fi, ji]
        sc = float(K[0, 0]) / zz
        ru = (u[fi, ji] - kp2d[fi, ji, 0]) / sc
        rv = (v[fi, ji] - kp2d[fi, ji, 1]) / sc
        jac = []
        if need_jac:
            # r = (u−u_obs)/(f/z) = x + (cx−u_obs)·z/f 是**线性**的，
            # 所以 ∂r/∂z = (r − x)/z，不是 −x/z（早先少了一项 r/z）。
            g_u = R[0][None, :] - ((xx - ru) / zz)[:, None] * R[2][None, :]
            g_v = R[1][None, :] - ((yy - rv) / zz)[:, None] * R[2][None, :]
            rr = 2 * np.arange(len(fi))[:, None] + np.arange(2)[None, :]
            # 竖直平移：世界 z 方向的导数（g 的第三个分量）
            gz = np.stack([g_u[:, 2] * w_r, g_v[:, 2] * w_r], axis=1)
            jac.append((rr.ravel(), np.repeat(fi, 2), gz.ravel()))
            # 腿偏移
            legmask = np.isin(ji, LEG_J)
            if legmask.any():
                k2 = np.nonzero(legmask)[0]
                legi = np.array([LEG_IDX[int(j)] for j in ji[k2]])
                base_d = (N + (fi[k2] * 4 + legi) * 3)[:, None] + np.arange(3)[None, :]
                gd = np.concatenate([g_u[k2] * w_r, g_v[k2] * w_r], axis=1)
                jac.append((np.repeat(rr[k2], 3, axis=1).ravel(),
                            np.concatenate([base_d, base_d], axis=1).ravel(),
                            gd.ravel()))
        add(np.stack([ru, rv], axis=1).ravel(), jac)
    else:
        add(np.zeros(0))

    # 2) 骨长
    blk, jacb = [], []
    fr_all = np.arange(N)
    for k, (a, b) in enumerate(BONES):
        d = X[:, b] - X[:, a]
        n = np.linalg.norm(d, axis=1)
        blk.append((n - L[k]) * w_b)
        if need_jac:
            u_ = d / np.maximum(n, 1e-9)[:, None]
            sub = (fr_all[:, None] + k * N).repeat(3, 1)
            for jj, sgn in ((b, +1.0), (a, -1.0)):
                # dz 只有一个变量，每个骨长残差行只该有 **一条** 记录；
                # 之前按 x/y/z 三个分量写了 3 遍同列，COO 会累加成 3 倍。
                jacb.append((k * N + fr_all, fr_all.copy(), sgn * w_b * u_[:, 2]))
                if jj in LEG_IDX:
                    cd = ((N + (fr_all * 4 + LEG_IDX[jj]) * 3)[:, None]
                          + np.arange(3)[None, :])
                    jacb.append((sub.ravel(), cd.ravel(), (sgn * w_b * u_).ravel()))
    add(np.concatenate(blk), jacb)

    # 3) 先验：只作用在「腿相对 M2 的偏移」
    idx = np.arange(4 * N * 3)
    add((dl.reshape(-1) * w_p), [(idx, idx + N, np.full(idx.size, w_p))])

    # 4/5) 接触
    if stance:
        zres, xyres = [], []
        jz, jxy = [], []
        offz = offxy = 0
        for k in range(2):
            for fr, ref in [(f2, r2) for fk, f2, r2 in stance if fk == k]:
                zres.append((X[fr, ANK[k], 2] - ground_z) * w_cz)
                if need_jac:
                    # 两路：整体竖直平移 + 这只脚自己的腿偏移。**少写任何一路，
                    # 优化器就会以为「挪腿没用」，只剩整体上下一条路**（v3 第一版就是这样，
                    # 结果脚反而被抬高）。
                    rows_z = np.arange(fr.size) + offz
                    jz.append((rows_z, fr.copy(), np.full(fr.size, w_cz)))
                    jz.append((rows_z, N + (fr * 4 + LEG_IDX[ANK[k]]) * 3 + 2,
                               np.full(fr.size, w_cz)))
                offz += fr.size

                xyres.append((X[fr, ANK[k], 0] - ref[0]) * w_cxy)
                xyres.append((X[fr, ANK[k], 1] - ref[1]) * w_cxy)
                # 水平只由腿吸收（整体不平移），所以这里没有 dz 的列
                if need_jac:
                    nfr = fr.size
                    rx = np.arange(nfr) + offxy
                    ry = np.arange(nfr) + offxy + nfr
                    cd0 = N + (fr * 4 + LEG_IDX[ANK[k]]) * 3
                    jxy.append((rx, cd0 + 0, np.full(nfr, w_cxy)))
                    jxy.append((ry, cd0 + 1, np.full(nfr, w_cxy)))
                offxy += 2 * fr.size
        add(np.concatenate(zres), jz)
        add(np.concatenate(xyres), jxy)

    # 6) 平滑：对「修正量」做二阶差分（整体竖直 + 腿），不平滑真实运动
    if N >= 3:
        corr = np.concatenate([dz[:, None], dl.reshape(N, -1)], axis=1)   # (N, 1+12)
        d2 = corr[:-2] - 2 * corr[1:-1] + corr[2:]
        if need_jac:
            M = N - 2
            # corr 的列：0 = dz，1..12 = 腿偏移。它的扁平下标不等于变量下标
            # （dz 每帧 1 个变量，腿每帧 12 个），必须显式映射，否则平滑项会写到别的变量上。
            vidx = np.empty((N, corr.shape[1]), dtype=np.int64)
            vidx[:, 0] = np.arange(N)                                  # dz 每帧一个变量
            vidx[:, 1:] = N + np.arange(N * 12).reshape(N, 12)          # 腿：每帧 12 个
            rr = np.arange(M * corr.shape[1]).reshape(M, corr.shape[1])
            jacs = []
            for shift, coef in ((0, +1.0), (1, -2.0), (2, +1.0)):
                cc = vidx[shift:shift + M, :]
                jacs.append((rr.ravel(), cc.ravel(), np.full(rr.size, coef * w_s)))
        else:
            jacs = None
        add((d2 * w_s).ravel(), jacs)

    r = np.concatenate(parts) if parts else np.zeros(0)
    if not need_jac:
        return r, None, row
    Jm = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(row, x.size))
    return r, Jm, row


def optimize_rl(X0w, kp2d, conf, K, R, t, ground_z, contact, cfg, verbose=False):
    """v3 主流程（竖直整体 + 腿）。返回 (X_out, diag)。"""
    o = cfg["opt"]
    N, J, _ = X0w.shape
    R = np.asarray(R, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    X0w = np.asarray(X0w, dtype=np.float64)
    kp2d = np.asarray(kp2d, dtype=np.float64)
    cf = np.asarray(conf, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)

    _build.L = bone_lengths(X0w)
    x0 = np.zeros(N + 4 * N * 3)
    lo = np.concatenate([np.full(N, -o["max_corr_m"]), np.full(4 * N * 3, -o["max_corr_m"])])
    hi = -lo
    stance = [(s["foot"], np.arange(s["start"], s["end"] + 1), s["ref_xy"])
              for s in contact["segments"]]

    def build(x, need_jac):
        return _build_rz(X0w, kp2d, cf, K, R, t, ground_z, stance, cfg, x, need_jac)

    def unpack(x):
        X = X0w + x[:N][:, None, None] * np.array([0.0, 0.0, 1.0])
        X[:, LEG_J, :] += x[N:].reshape(N, 4, 3)
        return X

    x = x0.copy()
    r, Jm, _ = build(x, True)
    cost = 0.5 * float(r @ r)
    lam = 1e-2
    it_used = 0
    for it in range(int(o["max_iter"])):
        it_used = it + 1
        A = (Jm.T @ Jm).tocsr()
        g = Jm.T @ r
        diag = A.diagonal()
        M = A + sp.diags(lam * (diag + 1e-6))
        delta, _info = cg(M, -g, maxiter=int(o["cg_maxiter"]), rtol=1e-7, atol=0)
        if not np.isfinite(delta).all():
            lam *= 10
            continue
        trial = np.clip(x + delta, lo, hi)
        r2, J2, _ = build(trial, True)
        c2 = 0.5 * float(r2 @ r2)
        if c2 < cost:
            rel = (cost - c2) / max(cost, 1e-12)
            x, r, Jm, cost = trial, r2, J2, c2
            lam = max(lam * 0.3, 1e-10)
            if verbose:
                print("    it%02d cost %.6g λ %.1e Δ%.3g" % (it, cost, lam, rel))
            if rel < o["ftol"] or float(np.linalg.norm(delta)) < o["xtol"]:
                break
        else:
            lam *= 5.0
            if lam > 1e8:
                break

    X_out = unpack(x)
    dz = x[:N]
    diag = {
        "model": "root_z_legs",
        "iterations": it_used,
        "cost": round(float(cost), 6),
        "reproj_before": res_reproj_px(X0w, kp2d, cf, K, R, t, o["conf_min"]),
        "reproj_after": res_reproj_px(X_out, kp2d, cf, K, R, t, o["conf_min"]),
        "bone_dev_mm_before": round(bone_dev_mm(X0w, _build.L), 3),
        "bone_dev_mm_after": round(bone_dev_mm(X_out, _build.L), 3),
        "smooth_mm_before": round(smooth_dev_mm(X0w), 3),
        "smooth_mm_after": round(smooth_dev_mm(X_out), 3),
        "contact_before": contact_report(X0w, ground_z, contact),
        "contact_after": contact_report(X_out, ground_z, contact),
        "max_move_cm": round(float(np.abs(X_out - X0w).max()) * 100, 2),
        "move_p50_cm": round(float(np.median(np.abs(X_out - X0w))) * 100, 2),
        "root_z_cm": [round(float(dz.min()) * 100, 2), round(float(np.median(dz)) * 100, 2),
                      round(float(dz.max()) * 100, 2)],
        # 上身是不是只做了竖直平移
        "upper_body_rigid_mm": round(float(np.median(np.std(
            (X_out - X0w)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], :]
            - np.array([0.0, 0.0, 1.0]) * dz[:, None, None], axis=1))) * 1000, 4),
        # 水平方向整体有没有动（应恒为 0）
        "root_xy_cm": round(float(np.abs(
            (X_out - X0w)[:, [0, 5, 6], :2]).max()) * 100, 3),
    }
    return X_out, diag


def optimize(X0w, kp2d, conf, K, R, t, ground_z, contact, cfg, verbose=False,
             model="root_legs"):
    if model == "free":
        return optimize_free(X0w, kp2d, conf, K, R, t, ground_z, contact, cfg, verbose)
    return optimize_rl(X0w, kp2d, conf, K, R, t, ground_z, contact, cfg, verbose)


# ---------------------------------------------------------------- 自检
def _body(N, ankle_z=0.0):
    """造一个站姿。ankle_z 默认 0 = 踝点就在地面（和 hum40_cfg.json 的钉地口径一致）。"""
    X = np.zeros((N, 17, 3))
    X[:, C.L_HIP] = [-0.12, 0.0, 0.95]
    X[:, C.R_HIP] = [0.12, 0.0, 0.95]
    X[:, C.L_SH] = [-0.18, 0.0, 1.40]
    X[:, C.R_SH] = [0.18, 0.0, 1.40]
    X[:, 0] = [0.0, 0.12, 1.58]
    X[:, 1] = [-0.03, 0.14, 1.60]
    X[:, 2] = [0.03, 0.14, 1.60]
    X[:, 3] = [-0.07, 0.10, 1.59]
    X[:, 4] = [0.07, 0.10, 1.59]
    X[:, C.L_KN] = [-0.13, 0.0, 0.50 + ankle_z]
    X[:, C.R_KN] = [0.13, 0.0, 0.50 + ankle_z]
    X[:, C.L_AN] = [-0.14, 0.0, ankle_z]
    X[:, C.R_AN] = [0.14, 0.0, ankle_z]
    for j, p in ((C.L_EL, (-0.22, 0.0, 1.16)), (C.R_EL, (0.22, 0.0, 1.16)),
                 (C.L_WR, (-0.24, 0.05, 0.98)), (C.R_WR, (0.24, 0.05, 0.98))):
        X[:, j] = p
    return X


def self_test():
    ok = True
    cfg = C.load_cfg()
    print("== hum40_pin 自检 ==")

    N, J, fps = 90, 17, 30.0
    K = C.make_K(1000.0, 1280, 720)
    # 世界 z 向上；相机放在 (0, -1.55, -5) 朝 +y：Xc = R·Xw + t
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    t = np.array([0.0, 1.55, 5.0])

    true = _body(N)
    tt = np.arange(N) / fps
    true[:, C.R_AN, 0] += 0.03 * np.sin(2 * np.pi * 0.5 * tt)
    uv = project(C.world_to_cam(true, R, t), K)
    assert np.isfinite(uv).all(), "自检的相机摆错了，画面外"

    kp2d = np.concatenate([uv, np.full((N, J, 1), 0.9)], axis=2)
    conf = np.full((N, J), 0.9)

    # 3D 初值：把左腿「弯起来」让脚抬高约 10 cm（骨长保持不变），2D 仍是真值的。
    # 注意不能直接把踝点抬 10 cm——那会顺手改短大腿/小腿骨长，优化器就只能靠整体下沉去够地，
    # 测的就不是「能不能把弯着的腿伸直」。真实 M2 的骨长是自洽的，只是腿弯得不对。
    X0 = true.copy()
    hip = true[0, C.L_HIP].copy()
    L1 = float(np.linalg.norm(true[0, C.L_KN] - hip))
    L2 = float(np.linalg.norm(true[0, C.L_AN] - true[0, C.L_KN]))
    knee_y = 0.20
    knee_z = hip[2] - np.sqrt(max(L1 ** 2 - knee_y ** 2, 1e-6))
    X0[:, C.L_KN] = [hip[0], knee_y, knee_z]
    X0[:, C.L_AN] = [hip[0], 0.0, knee_z - np.sqrt(max(L2 ** 2 - knee_y ** 2, 1e-6))]
    print("  0) 造病：左踝 %.1f cm（真值 %.1f），骨长 %.3f/%.3f 保持不变" % (
        X0[0, C.L_AN, 2] * 100, true[0, C.L_AN, 2] * 100, L1, L2))

    contact = C.detect_contact(X0, fps, 0.0, cfg, conf)
    print("  1) 着地判定 左 %.2f / 右 %.2f（都应为 1.0）" % tuple(contact["stance_ratio"]))
    ok &= min(contact["stance_ratio"]) > 0.95

    t0 = __import__("time").time()
    Xb, db = optimize(X0, kp2d, conf, K, R, t, 0.0, contact, cfg, model="free")
    dt = __import__("time").time() - t0
    zl = float(Xb[:, C.L_AN, 2].mean())
    zr = float(Xb[:, C.R_AN, 2].mean())
    print("  2) 钉脚：左踝 %.3f m（初值 0.100 / 真值 0.000）、右踝 %.3f m；两踝差 %.1f cm"
          % (zl, zr, (zl - zr) * 100))
    ok &= abs(zl) < 0.015 and abs(zr) < 0.015 and abs((zl - zr) * 100) < 2.0

    print("  3) 骨长偏差 %.3f mm -> %.3f mm（应 <1 mm）" % (
        db["bone_dev_mm_before"], db["bone_dev_mm_after"]))
    ok &= db["bone_dev_mm_after"] < 1.0

    print("  4) 重投影中位 %.2f px -> %.2f px（2D 来自真值，应基本不变）" % (
        db["reproj_before"]["median"], db["reproj_after"]["median"]))
    ok &= db["reproj_after"]["median"] < 2.0

    print("  5) 最大位移 %.1f cm，迭代 %d 次，用时 %.1f s" % (
        db["max_move_cm"], db["iterations"], dt))
    ok &= db["max_move_cm"] <= cfg["opt"]["max_corr_m"] * 100 + 1e-6

    # 6) 反例：接触目标压到 -20 cm，同时把 2D 权重压过接触 -> 必须如实「没钉住」
    cfg2 = json.loads(json.dumps(cfg))
    cfg2["opt"]["w_reproj"] = 60.0
    Xc2, db2 = optimize(X0, kp2d, conf, K, R, t, -0.20, contact, cfg2, model="free")
    ca = db2["contact_after"]["左"]
    print("  6) 2D 压过接触时：左踝 |离地| 中位 %s cm（应 >3，即如实报『没钉住』）"
          % (ca["p50_cm"] if ca else None))
    ok &= (ca is None) or ca["p50_cm"] > 3.0

    # 7) v2（root+腿，主用）：上身必须一点不动、脚必须钉住
    Xb3, db3 = optimize(X0, kp2d, conf, K, R, t, 0.0, contact, cfg, model="root_legs")
    zl3 = float(Xb3[:, C.L_AN, 2].mean())
    zr3 = float(Xb3[:, C.R_AN, 2].mean())
    root_move = float(np.median(np.abs((Xb3 - X0)[:, 11:13, :]).max(axis=(1, 2))))
    print("  7) v2：左踝 %.3f、右踝 %.3f（真值 0.000）；上身刚性偏差 %.4f mm；骨长 %.2f mm；"
          "髋位移中位 %.1f cm"
          % (zl3, zr3, db3["upper_body_rigid_mm"], db3["bone_dev_mm_after"], root_move * 100))
    ok &= abs(zl3) < 0.015 and abs(zr3) < 0.015
    ok &= db3["upper_body_rigid_mm"] < 0.01
    ok &= db3["bone_dev_mm_after"] < 1.0
    print("     重投影 %.2f -> %.2f px；最大位移 %.1f cm"
          % (db3["reproj_before"]["median"], db3["reproj_after"]["median"],
             db3["max_move_cm"]))

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
