#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 H 档（G3）：置信度加权 + 生物力学约束的整段拟合。

用户 2026-11-09 06:31 / 06:39 的两条纠正
------------------------------------------
1) 「并不是让脚定死在地上！是脚的最低点一定在地上。」
   → 脚只有**单边约束**：脚底最低点 >= 地面。水平位置不锁，只对着地帧的**切向速度**罚（摩擦锥）。
2) 「如果出现关节反扭，那只能说明这一帧需要被修改，而且还说明这一帧的置信度很低。
   对于置信度很低的帧允许大幅修改。」
   → 置信度不能只看 2D：`w = c_2d · exp(−生物力学违反量/σ)`。反关节的帧权重自动掉下去，
     解由平滑和约束驱动，**改动量不设上限**（G2 的 12 cm 上限、每轮 0.8 cm 都删掉）。

用上的成熟路线
--------------
- 关节限位（膝/肘是铰链，不许过伸）：Burenius 2011 的箱式约束、SMPLify 的 exp 罚、Winter 2009 的 172° 上限。
- 非法角度判据（膝跑到髋-踝连线背面）：《Learning 3D Human Pose from Structure and Motion》的法向量符号法。
- 置信度加权重投影：SMPLify / OpenCap Monocular（arXiv 2603.24733）。
- 着地期罚切向速度而不是锁位置：OpenCap Monocular 的 foot-contact penalty。
- 骨长：解完按固定骨长重建（构造保证），不是罚出来的。

实现：整段一次解（scipy 稀疏 Jacobian + soft_l1），置信度重估若干轮。
自检：python analysis/hum40_fit.py --self-test
批量：python analysis/hum40_batch_h.py
"""
import argparse

import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares

import hum40_contact as C
import hum40_smooth as S
import hum40_swivel as SW

SIDE_DEAD = 0.02        # 反关节死区 2 cm：膝盖偏连线 2 cm 以内，视觉上分不出前后，符号是噪声
KNEES = [(C.L_HIP, C.L_KN, C.L_AN), (C.R_HIP, C.R_KN, C.R_AN)]
HINGES = KNEES + [(C.L_SH, C.L_EL, C.L_WR), (C.R_SH, C.R_EL, C.R_WR)]
LO = np.array([30.0, 30.0, 20.0, 20.0])
HI = np.array([178.0, 178.0, 178.0, 178.0])
NB = len(S.BONES)
NJ = 17


# ------------------------------------------------------------------ 几何量
def hinge_angles(X):
    """(N,4) 每个铰链的夹角（度）：180 = 伸直。"""
    out = np.zeros((len(X), len(HINGES)))
    for i, (a, b, c) in enumerate(HINGES):
        # 是「膝盖处」的夹角：膝->髋 与 膝->踝。伸直 = 180°。
        # 早先写成「髋->膝」与「膝->踝」，伸直变成 0°，限位就把直腿当折叠去掰（自检抓到）。
        v1 = X[:, a] - X[:, b]
        v2 = X[:, c] - X[:, b]
        n = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12
        out[:, i] = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1) / n, -1, 1)))
    return out


def hinge_sides(X):
    """(N,4) 「反关节」判据：关节相对两端连线的偏离在身体朝前方向上的分量。

    **只对膝盖有意义，肘一律返回 0**（= 永不判反关节）。
    原因：膝盖天生朝前弯、肘天生朝后弯，用同一个「朝前为正」的符号判，
    正常人的肘会被全部判成反关节，然后被 _fix_hinges 绕肩-腕轴翻 180°，
    肘就被甩到身体前面 30–48 cm（v66 实测：肘改动中位 33 cm、腕几乎不动）。
    肘的过伸由角度限位（HI=178°）管，不需要方向判据。
    """
    N = len(X)
    f = X[:, 0] - 0.5 * (X[:, C.L_HIP] + X[:, C.R_HIP])
    f = f.copy()
    f[:, 2] = 0.0
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
    out = np.zeros((N, len(HINGES)))
    for i, (a, b, c) in enumerate(HINGES):
        if i >= len(KNEES):          # 肘/其它：不做方向判据
            continue
        v = X[:, c] - X[:, a]
        tt = np.sum((X[:, b] - X[:, a]) * v, axis=1) / (np.sum(v * v, axis=1) + 1e-12)
        perp = X[:, b] - (X[:, a] + tt[:, None] * v)
        out[:, i] = np.sum(perp * f, axis=1)
    return out


def project(Xw, sess, shape):
    """世界系 -> 像素 (u,v)。Xw: (N,17,3)。"""
    R = np.asarray(sess["R"], np.float64)
    t = np.asarray(sess["t"], np.float64).reshape(3)
    f = float(sess["focal"])
    H, W = float(shape[0]), float(shape[1])
    Xc = Xw @ R.T + t
    z = np.maximum(Xc[..., 2], 1e-6)
    return np.stack([f * Xc[..., 0] / z + W / 2.0, f * Xc[..., 1] / z + H / 2.0], axis=-1)


def confidence(X, kp2d, cfg):
    """逐帧逐关节置信度 = 2D 置信度 × 生物力学可行性。

    反关节、超限的帧权重自动降下来 —— 这就是「低置信帧允许大改」。
    直腿（>165°）不判反关节：那时膝盖几乎落在连线上，符号是噪声。
    """
    c = np.clip(np.asarray(kp2d)[..., 2].astype(np.float64), 0.0, 1.0)
    th = hinge_angles(X)
    side = hinge_sides(X)
    for i, (a, b, cc) in enumerate(HINGES):
        viol = np.maximum(0.0, LO[i] - th[:, i]) + np.maximum(0.0, th[:, i] - HI[i])
        c[:, b] *= np.exp(-viol / 15.0)
        bad = (th[:, i] < 165.0) & (side[:, i] < -0.005)
        c[bad, b] *= 0.05
    return np.clip(c, 1e-3, 1.0)


# ------------------------------------------------------------------ 残差
def _blocks(x, X0, w2, w3, L, sess, kp, hw, scale2, gz, ah, planted, cfg):
    g = cfg["fit"]
    N = len(X0)
    X = x.reshape(N, NJ, 3)
    if planted is None:                 # 没有着地信息时按「全部抬脚」处理（只有单边约束）
        planted = np.zeros((N, 2), bool)
    else:
        planted = np.asarray(planted, bool)
    out = []

    uv = project(X, sess, hw)
    out.append((np.sqrt(w2)[..., None] * (uv - kp[..., :2]) * scale2).ravel())
    out.append((w3[..., None] * (X - X0)).ravel())

    bl = np.zeros((N, NB))
    for i, (a, b) in enumerate(S.BONES):
        bl[:, i] = g["w_bone"] * (np.linalg.norm(X[:, b] - X[:, a], axis=1) - L[(a, b)])
    out.append(bl.ravel())

    th = hinge_angles(X)
    lim = np.maximum(0.0, LO[None, :] - th) + np.maximum(0.0, th - HI[None, :])
    out.append((g["w_limit"] * lim).ravel())

    # 反关节残差：超过 SIDE_DEAD 的部分才算违反。
    # 膝盖离「髋-踝连线」只有几毫米时，符号完全由噪声决定（实测那些"反关节"帧
    # side 只有 3–20 mm），按 0 罚等于逼求解器去追噪声。
    side = hinge_sides(X)
    excess = np.maximum(0.0, -side - SIDE_DEAD)
    out.append((g["w_side"] * np.where(th < 165.0, excess, 0.0)).ravel())

    # 脚底：**着地帧是等式约束（必须正好贴地），抬脚帧才是单边（不许穿地）**。
    # 之前只罚穿地、不罚离地，解就靠「把脚抬起来」来省事：踝一旦能自由上浮，
    # 腿只能蜷起来把那段距离吃掉，膝盖被顶到 30° 下限 —— H 档第一版就是这么坏的。
    zh = np.stack([X[:, C.L_AN, 2], X[:, C.R_AN, 2]], axis=1)
    gap = zh - (gz + ah[None, :])
    sole = np.where(planted, g["w_contact"] * gap, g["w_sole"] * np.maximum(0.0, -gap))
    out.append(sole.ravel())

    # 关节角本身的时域平滑：位置平滑 ≠ 角度平滑。
    # 膝盖是绕一个轴转的铰链，两根骨的位置可以各自很稳、夹角却在跳
    # （用户看到的「关节一直在跳变」就是这种）。这里直接对夹角做速度/加速度约束。
    if N > 1:
        out.append((g["w_angvel"] * (th[1:] - th[:-1])).ravel())
    if N > 2:
        out.append((g["w_angacc"] * (th[2:] - 2 * th[1:-1] + th[:-2])).ravel())

    # 着地期脚不许打滑（静摩擦）：两帧都着地时，踝的水平位移要小。
    # 这不是「把脚钉死」——着地/抬起的判定来自 F，只在连续着地的那几帧里罚。
    if N > 1:
        both = planted[1:] & planted[:-1]                     # (N-1,2)
        slip = X[1:][:, [C.L_AN, C.R_AN], :2] - X[:-1][:, [C.L_AN, C.R_AN], :2]
        out.append((g["w_slip"] * slip * both[..., None]).ravel())

    if N > 1:
        out.append((g["w_vel"] * (X[1:] - X[:-1])).ravel())
    if N > 2:
        out.append((g["w_acc"] * (X[2:] - 2 * X[1:-1] + X[:-2])).ravel())
    return np.concatenate(out)


def _sparsity(N, cfg):
    """残差对变量的精确依赖。**行顺序必须和 _blocks 完全一致**：
    先全部帧的 2D，再全部帧的 3D，然后骨长、限位、反关节、脚底、速度、加速度。
    （早先按帧交错拼，行错位，Jacobian 丢了大半元素，求解器一步都不动。）
    """
    nv = N * NJ * 3
    rows, cols = [], []
    off = 0

    def add(n_rows, col_mat):
        nonlocal off
        col_mat = np.asarray(col_mat)
        if col_mat.ndim > 2:            # (行, 变量组, 3) 这种要先展平，否则行数对不上
            col_mat = col_mat.reshape(col_mat.shape[0], -1)
        R = np.repeat(np.arange(off, off + n_rows), col_mat.shape[1])
        rows.append(R)
        cols.append(np.asarray(col_mat).ravel())
        off += n_rows

    ar3 = np.arange(3)
    jj2 = np.repeat(np.arange(NJ), 2)
    jj3 = np.repeat(np.arange(NJ), 3)
    bone_cols = np.array([np.r_[a * 3 + ar3, b * 3 + ar3] for (a, b) in S.BONES])
    lim_cols = np.array([np.r_[a * 3 + ar3, m * 3 + ar3, c * 3 + ar3] for (a, m, c) in HINGES])
    side_cols = np.array([np.r_[a * 3 + ar3, m * 3 + ar3, c * 3 + ar3,
                                ar3, C.L_HIP * 3 + ar3, C.R_HIP * 3 + ar3]
                          for (a, m, c) in HINGES])
    sole_cols = np.array([C.L_AN * 3 + ar3, C.R_AN * 3 + ar3])

    for t in range(N):                      # 2D
        b = t * 51
        add(NJ * 2, b + jj2[:, None] * 3 + ar3[None, :])
    for t in range(N):                      # 3D
        b = t * 51
        add(NJ * 3, b + jj3[:, None] * 3 + ar3[None, :])
    for t in range(N):                      # 骨长
        add(NB, t * 51 + bone_cols)
    for t in range(N):                      # 限位
        add(len(HINGES), t * 51 + lim_cols)
    for t in range(N):                      # 反关节
        add(len(HINGES), t * 51 + side_cols)
    for t in range(N):                      # 脚底
        add(2, t * 51 + sole_cols)
    for t in range(N - 1):                  # 关节角速度（相邻两帧的铰链三点）
        add(len(HINGES), np.stack([t * 51 + lim_cols, (t + 1) * 51 + lim_cols], axis=1))
    for t in range(N - 2):                  # 关节角加速度（三帧）
        add(len(HINGES), np.stack([t * 51 + lim_cols, (t + 1) * 51 + lim_cols,
                                   (t + 2) * 51 + lim_cols], axis=1))
    for t in range(N - 1):                  # 着地期踝水平不打滑
        add(4, np.stack([t * 51 + sole_cols, (t + 1) * 51 + sole_cols], axis=1).reshape(4, -1))
    for t in range(N - 1):                  # 速度
        add(51, np.stack([np.arange(t * 51, t * 51 + 51),
                          np.arange(t * 51 + 51, t * 51 + 102)], axis=1))
    for t in range(N - 2):                  # 加速度
        add(51, np.stack([np.arange(t * 51, t * 51 + 51),
                          np.arange(t * 51 + 51, t * 51 + 102),
                          np.arange(t * 51 + 102, t * 51 + 153)], axis=1))
    return sp.coo_matrix((np.ones(len(np.concatenate(rows)), np.int8),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(off, nv)).tocsr()


# ------------------------------------------------------------------ 主函数
def fit(Xf, kp2d, sess, cfg, planted=None, ground_z=0.0, a_h=None,
        image_hw=(720, 1280), verbose=False):
    """Xf: F 档的 (N,17,3)（同时当 3D 先验）。返回 (X, info)。

    image_hw 是**图像**的 (高, 宽)，别拿 kp 的 shape 顶替——kp 是 (N,17,3)，
    那样会把 H=N、W=17 传进投影，整段结果全错（自检 3 抓到过）。
    """
    g = cfg["fit"]
    N = len(Xf)
    L = S.bone_lengths(Xf)
    a_h = np.array([0.06, 0.06]) if a_h is None else np.asarray(a_h, np.float64)
    kp = np.asarray(kp2d, np.float64)
    if sess is not None:
        depth = max(float(np.asarray(sess.get("t", [0, 0, 5])).reshape(3)[2]), 1.0)
        scale2 = depth / float(sess["focal"]) * g["w_2d"]
    else:
        scale2 = 0.005

    X = Xf.copy()
    rounds, hist = 0, []
    for _ in range(g["max_rounds"]):
        rounds += 1
        w2 = confidence(X, kp, cfg)
        w3 = g["w_prior"] * (0.35 + 0.65 * w2)
        before = X.copy()
        r = least_squares(
            _blocks, X.ravel(),
            args=(Xf, w2, w3, L, sess, kp, image_hw, scale2, ground_z, a_h, planted, cfg),
            jac_sparsity=_sparsity(N, cfg), method="trf", loss="soft_l1",
            f_scale=g["f_scale"], max_nfev=g["max_nfev"], verbose=0)
        X = r.x.reshape(N, NJ, 3)
        moved = float(np.abs(X - before).max()) * 100
        hist.append(round(moved, 3))
        if verbose:
            print("    轮 %d：最大改动 %.2f cm（nfev %d）" % (rounds, moved, r.nfev))
        if moved < g["tol_cm"]:
            break

    X = S.rigid_rebuild(X, Xf, L)        # 骨长精确（构造保证）
    X = _fix_hinges(X, cfg)              # 限位投影：反关节在这里被彻底消掉
    X = _lift_to_ground(X, ground_z, a_h)   # 重建/投影后可能又沉下去，整体抬回地面

    # 膝盖的旋转自由度（swivel）单独平滑：两骨 IK 里膝盖可以绕「髋-踝」轴转到任意方位，
    # 原来逐帧独立取方位 → 膝盖「扭来扭去、往两边挤」（用户 09:03 的原话）。
    # 这一步只改「膝盖朝哪边凸」：髋、踝一个字节都不动，膝角只由 |髋-踝| 决定所以不变，
    # 骨长按构造精确（hum40_swivel 自检第 2 条直接断言这三件事）。
    # 放在 _fix_hinges 之后：反关节已经翻到正面，平滑只在正面附近微调，不会转回背面。
    X, sw_info = SW.apply(X, cfg, L=L)

    info = _diag(X, Xf, kp, sess, cfg, ground_z, a_h, rounds, hist, image_hw)
    info["swivel"] = sw_info
    return X, info


def _lift_to_ground(X, gz, ah):
    """整体竖直抬升：脚底最低点不许低于地面（刚体平移，不改骨长、不改姿态）。"""
    need = np.maximum(0.0, np.maximum(gz + ah[0] - X[:, C.L_AN, 2],
                                      gz + ah[1] - X[:, C.R_AN, 2]))
    if not need.any():
        return X
    sm = S._smooth1d(need, 5)
    need = np.maximum(sm, need)          # 平滑后可能不够，取大的
    X[:, :, 2] += need[:, None]
    return X


def _fix_hinges(X, cfg, a_side_dead=SIDE_DEAD, min_flip_run=2):
    """把越界的膝/肘/反关节投影回合法范围。

    两种错法要分开修：
    - 夹角越界（过伸/折成零）→ 绕关节转**末端骨**；
    - 反关节（膝盖跑到连线背面）→ 绕「髋-踝」轴把**膝盖**翻 180°。
      翻膝盖保骨长、保踝位置（膝到髋、踝的距离都不变），所以夹角也不变。

    反关节这一段必须**先整段找出来、批量翻、再整段验收**，不能逐帧顺序做：
    逐帧做时邻居还没被翻，比较对象是「未修正的邻居」，结果一帧都翻不了（自检抓到）；
    而阈值卡在 0 时，直腿附近 side 的符号是噪声，又会翻一帧不翻下一帧，
    凭空造出 34 cm 的单帧尖峰（v72 459-550 帧 57、v73 13-201 帧 185）。
    所以：① 死区 2 cm；② 只翻连续 ≥2 帧的段；③ 翻完若整段更抖，整体回退。
    """
    N = len(X)
    for i, (a, b, c) in enumerate(HINGES):
        for _ in range(3):                       # 角度限位（这个逐帧做没问题）
            th = hinge_angles(X)[:, i]
            over = (th < LO[i]) | (th > HI[i])
            if not over.any():
                break
            for t in np.where(over)[0]:
                X[t, c] = _rotate_to(X[t, a], X[t, b], X[t, c], min(max(th[t], LO[i]), HI[i]))

        th = hinge_angles(X)[:, i]
        side = hinge_sides(X)[:, i]
        m = (th < 165.0) & (side < -a_side_dead)
        if not m.any() or b == c:
            continue
        # 只保留连续 ≥ min_flip_run 帧的段（单帧的符号噪声不翻）
        keep = np.zeros(N, bool)
        t = 0
        while t < N:
            if m[t]:
                u = t
                while u + 1 < N and m[u + 1]:
                    u += 1
                if u - t + 1 >= min_flip_run:
                    keep[t:u + 1] = True
                t = u + 1
            else:
                t += 1
        if not keep.any():
            continue
        before = X[:, b].copy()
        for t in np.where(keep)[0]:
            X[t, b] = _flip_about(X[t, a], X[t, b], X[t, c])
        # 逐帧复查：翻完**仍然反关节**的帧才回退。
        # 早先用「翻完整段更抖就整体回退」，在求解器输出上几乎总会触发
        # （原序列本来就有帧间变化），结果一帧都不翻，反关节全留着（自检 30/30 抓到）。
        still = hinge_sides(X)[:, i] < -a_side_dead
        for t in np.where(keep & still)[0]:
            X[t, b] = before[t]
    return X


def _flip_about(a, b, c):
    """把 b 绕 a-c 轴旋转 180°（保 |b-a|、|b-c|）。"""
    axis = c - a
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    v = b - a
    return a + (2.0 * np.outer(axis, axis) - np.eye(3)) @ v


def _rotate_to(a, b, c, target_deg):
    u = b - a
    v = c - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    u = u / (nu + 1e-12)
    v = v / (nv + 1e-12)
    cosang = float(np.clip(np.dot(u, v), -1, 1))
    axis = np.cross(u, v)
    if np.linalg.norm(axis) < 1e-6:
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        axis = np.cross(u, ref)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    keep = 180.0 - target_deg
    R = _axis_angle(axis, keep - float(np.degrees(np.arccos(cosang))))
    return b + (R @ v) * nv


def _axis_angle(axis, deg):
    th = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def _diag(X, Xf, kp, sess, cfg, gz, ah, rounds, hist, hw):
    L = S.bone_lengths(Xf)
    # 分两个口径：腿/臂（我们重建的，必须 0）和躯干（原样搬 F 的，F 自己就不刚）
    moving = set()
    for (h, kn, an) in S.LEGS:
        moving |= {(h, kn), (kn, an)}
    for (h, el, wr) in ((C.L_SH, C.L_EL, C.L_WR), (C.R_SH, C.R_EL, C.R_WR)):
        moving |= {(h, el), (el, wr)}
    berr, berr_all = 0.0, 0.0
    for (a, b) in S.BONES:
        ln = np.linalg.norm(X[:, b] - X[:, a], axis=1)
        e = float(np.max(np.abs(ln - L[(a, b)])))
        berr_all = max(berr_all, e)
        if (a, b) in moving:
            berr = max(berr, e)
    th = hinge_angles(X)
    side = hinge_sides(X)
    bad_lim = int(((th < LO[None, :] - 1e-6) | (th > HI[None, :] + 1e-6)).sum())
    bad_side = int((((th < 165.0) & (side < -SIDE_DEAD))).sum())
    below = int(((X[:, [C.L_AN, C.R_AN], 2] - gz - ah[None, :]) < -1e-6).sum())
    uv = project(X, sess, hw) if sess is not None else None
    rep = float(np.median(np.linalg.norm(uv - kp[:, :, :2], axis=2))) if uv is not None else 0.0
    mv = np.linalg.norm(X - Xf, axis=2) * 100
    jb, ja = S.jump_stats(Xf), S.jump_stats(X)

    # 关节「跳不跳」要直接量夹角，不能只看位置：膝盖绕一个轴转，
    # 两根骨的位置可以各自很稳、夹角却在跳。这是用户抱怨的那个问题。
    dth = np.abs(np.diff(th, axis=0)) * 1000.0        # 度/帧 *1000 便于整数比较
    thf = hinge_angles(Xf)
    dth_f = np.abs(np.diff(thf, axis=0)) * 1000.0
    # 脏帧（锁错人）前后各 2 帧排除在统计外：那些跳变是原始跟踪的，不是算法的产物。
    # 用户 06:31：「跳变过大的就是脏数据，不用管，剔除就好了」。
    rootF = 0.5 * (Xf[:, C.L_HIP] + Xf[:, C.R_HIP])
    dirty = S.dirty_frames(rootF, Xf, cfg)
    far = dirty.copy()
    for _ in range(2):
        nxt = far.copy()
        nxt[1:] |= far[:-1]
        nxt[:-1] |= far[1:]
        far = nxt
    keep = (~far)[1:] & (~far)[:-1] if len(Xf) > 1 else np.zeros(0, bool)

    def _clean(dd, stat):
        if not keep.any():
            return None
        return round(float(stat(dd.max(1)[keep])), 2)

    def _ang(dd):
        return ([round(float(np.median(dd)) / 1000, 2), round(float(np.percentile(dd, 95)) / 1000, 2),
                 round(float(dd.max()) / 1000, 2)] if dd.size else [0.0, 0.0, 0.0])
    return {
        "method": "conf_weighted_biomech_fit",
        "rounds": rounds, "hist_cm": hist[-6:],
        "bone_err_mm_max": round(berr * 1000, 6),
        "bone_err_all_mm": round(berr_all * 1000, 6),
        "limit_violations": bad_lim, "bend_violations": bad_side,
        "below_floor": below,
        "knee_min_deg": round(float(th[:, :2].min()), 1),
        "knee_p50_deg": round(float(np.median(th[:, :2])), 1),
        "reproj_med_px": round(rep, 2),
        "move_p50_cm": round(float(np.median(mv)), 2),
        "move_max_cm": round(float(np.max(mv)), 2),
        "angvel_before": _ang(dth_f), "angvel_after": _ang(dth),
        "dirty_frames": int(dirty.sum()),
        "all_p95_clean_before": _clean(np.linalg.norm(np.diff(Xf, axis=0), axis=2) * 100, lambda v: np.percentile(v, 95)),
        "all_p95_clean_after": _clean(np.linalg.norm(np.diff(X, axis=0), axis=2) * 100, lambda v: np.percentile(v, 95)),
        "ankle_max_clean_before": _clean(np.linalg.norm(np.diff(Xf[:, [C.L_AN, C.R_AN]], axis=0), axis=2) * 100, np.max),
        "ankle_max_clean_after": _clean(np.linalg.norm(np.diff(X[:, [C.L_AN, C.R_AN]], axis=0), axis=2) * 100, np.max),
        "jump_before": {k: [round(x, 2) for x in v] for k, v in jb.items()},
        "jump_after": {k: [round(x, 2) for x in v] for k, v in ja.items()},
    }


# ------------------------------------------------------------------ 自检
def self_test():
    ok = True
    cfg = C.load_cfg()
    print("== hum40_fit（H 档：置信度加权 + 生物力学约束）自检 ==")
    N = 30
    base = S._person(N, 0.0, 0.06)
    kp = np.zeros((N, 17, 3))
    # 相机：世界 z 向上 -> 相机 -y；世界 y -> 相机 -z（人站在相机前方）。
    # 不能用 R=I：那样「站直的人」在画面里是沿视线躺着的，2D 项完全没有约束力。
    Rc = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])
    sess = {"R": Rc, "t": np.array([0.0, 0.0, 5.0]), "focal": 1000.0}
    ah = np.array([0.06, 0.06])

    bad = base.copy()
    bad[:, C.R_KN] += np.array([0.0, -0.30, 0.0])          # 膝盖被掰到背面
    Y, i1 = fit(bad, kp, sess, cfg, ground_z=0.0, a_h=ah)
    print("  1) 反关节：修后 bend=%d（应 0）、limit=%d、骨长 %.6f mm" % (
        i1["bend_violations"], i1["limit_violations"], i1["bone_err_mm_max"]))
    ok &= i1["bend_violations"] == 0 and i1["bone_err_mm_max"] < 0.01

    bad2 = base.copy()
    bad2[:, [C.L_AN, C.R_AN], 2] -= 0.08                   # 穿地 8 cm
    Y2, i2 = fit(bad2, kp, sess, cfg, ground_z=0.0, a_h=ah)
    print("  2) 穿地 8 cm：修后 below_floor=%d（应 0）" % i2["below_floor"])
    ok &= i2["below_floor"] == 0

    bad3 = base.copy()
    bad3[15] += np.array([0.0, 0.30, 0.0])                 # 单帧无观测、偏 30 cm
    uv0 = project(base, sess, (720, 1280))
    kp3 = np.zeros((N, 17, 3))
    kp3[:, :, :2] = uv0                                    # 观测 = 真实投影
    kp3[:, :, 2] = 0.9
    kp3[15, :, 2] = 0.0
    Y3, i3 = fit(bad3, kp3, sess, cfg, ground_z=0.0, a_h=ah)
    back = float(np.linalg.norm(Y3[15] - base[15], axis=1).max()) * 100
    other = max(float(np.linalg.norm(Y3[t] - base[t], axis=1).max()) * 100
                for t in range(N) if t != 15)
    print("  3) 无观测帧拉回到 %.1f cm（应 <8）；其余帧最多动 %.1f cm" % (back, other))
    ok &= back < 8.0

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
