#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步 G 档（G2）：先定脚、再定胯、最后解膝。

为什么换成这个顺序（2026-11-09 06:15 实测教训）
------------------------------------------------
上一版是「逐根骨独立平滑方向」，结果在 v66 0-274 第 158→159 帧把脚甩出去 17.6 cm：
F 档为了保住钉死的脚，让大腿甩 24.6°、小腿**反向**甩 33.8°，两者抵消、踝位移 0.00 cm。
G 里大腿锚点 0 个（膝 2D 置信度中位 0.27）→ 原样保留翻转；小腿有 3 个锚点 → 被插值抹平。
一正一反只剩正的，抵消失效，脚就飞了。

**骨架是串联的，任何一根骨的改动都会推到末端。逐骨独立平滑必然破坏末端约束。**

所以这一版改成三条，顺序不能换：
1) **先定脚**：踩地的帧，踝的位置就是 F 那个点，一点都不许动（硬约束，不是目标）。
   抬脚的帧按「抬多高」这条一维曲线平滑（去闪烁 + 5 帧平滑 + 两端拉回 0）。
2) **再定胯**：胯的轨迹按高置信帧双侧锚定、每轮限步（cm）、总位移有预算；
   而且**被脚锁住**——两只脚踩地时，胯只能在「腿够得到」的范围内动（逐帧投影到两球交集）。
3) **最后解膝**：从胯到踝用两骨 IK 解膝，膝盖是算出来的，不是平滑出来的。
   于是「一正一反的抵消」由几何天然保证，骨长精确，脚不滑。

其他保留的规矩
--------------
- 脏数据（锁错人）：胯一帧位移 >25cm（7.5m/s）或关节位移中位 >20cm → 连前后各 1 帧剔除，
  不锚定、不平滑、不跨过它插值，输出原样保留。
- 低置信帧的目标 = **前后两个锚点插值**；只有一侧有锚点 → **不外推**，保持原样。
- 每轮每帧的改动量有硬上限；多轮迭代到收敛（不是一轮改到位）。
- **上身（0..12 号点）整块跟着胯平移，相对形状一点不改** —— 这版不动肩肘腕，
  因为 F 档的上身本来就是好的，动了只会引入新问题。

自检：python analysis/hum40_smooth.py --self-test
批量：python analysis/hum40_batch_g.py
"""
import argparse

import numpy as np

import hum40_contact as C
import hum40_ik as IK

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
GROUPS = {"foot": (15, 16), "knee": (13, 14), "hip": (11, 12)}
LEGS = ((C.L_HIP, C.L_KN, C.L_AN), (C.R_HIP, C.R_KN, C.R_AN))


# ------------------------------------------------------------------ 小工具
def _runs(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _segments(valid):
    return _runs(valid)


def bone_lengths(X):
    """每根骨的长度（米）。X:(N,17,3)。"""
    return {b: float(np.median(np.linalg.norm(X[:, b[1]] - X[:, b[0]], axis=1)))
            for b in BONES}


def dirty_frames(root, X, cfg):
    """脏数据：根节点一帧位移过大（锁错人/骨架飞到别人身上），返回 bool (N,)。"""
    g = cfg["smooth"]
    N = len(root)
    bad = np.zeros(N, bool)
    if N < 2:
        return bad
    droot = np.linalg.norm(np.diff(root, axis=0), axis=1) * 100
    dj = np.median(np.linalg.norm(np.diff(X, axis=0), axis=2), axis=1) * 100
    hit = (droot > g["dirty_root_cm"]) | (dj > g["dirty_joint_cm"])
    for f in np.where(hit)[0]:
        bad[max(0, f - 1):min(N, f + 2)] = True
    return bad


def _anchor_mask(w, w_hi, min_run):
    """高置信帧**本身就是锚点**，但要把长度 <min_run 的孤立毛刺剔掉。

    注意：不能把连续的高置信段压成「一个中点」。v72 0-367 有 94% 的帧髋部置信度够高，
    压成一个中点后只剩 6 个锚点、间隔 49–91 帧、中间胯横跨 47–118 cm，
    于是在两个中点之间拉一条直线，把人拖走 15 cm。锚点是观测，不是摘要。
    """
    idx = np.where(w >= w_hi)[0]
    m = np.zeros(len(w), bool)
    if len(idx) == 0:
        return m
    runs, s = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b != a + 1:
            runs.append((s, a))
            s = b
    runs.append((s, idx[-1]))
    for a, b in runs:
        if b - a + 1 >= min_run:
            m[a:b + 1] = True
    return m


def _target(vec, anchor):
    """只有**低置信帧**动：取它前后最近的锚点做插值；只有一侧 → 不外推，保持原样。"""
    tgt = vec.copy()
    A = np.where(anchor)[0]
    if len(A) < 2:
        return tgt
    for i in range(len(vec)):
        if anchor[i]:
            continue                                  # 本身是观测，不许动
        lo = A[A < i]
        hi = A[A > i]
        if len(lo) == 0 or len(hi) == 0:
            continue                                  # 单侧：不外推
        a, b = lo[-1], hi[0]
        t = (i - a) / float(b - a)
        tgt[i] = vec[a] * (1 - t) + vec[b] * t
    return tgt


def _smooth1d(h, win):
    if win < 3 or len(h) < win:
        return h.copy()
    k = np.ones(win) / win
    pad = win // 2
    hp = np.pad(h, (pad, pad), mode="edge")
    return np.convolve(hp, k, mode="valid")[:len(h)]


def deflicker(mask, min_run, pos=None, max_jump_cm=3.0):
    """踩地/抬起掩码去闪烁：把短于 min_run 的段并到邻段。

    F 档的「抬脚量 = 离自己最低点 − 6cm」会在阈值附近来回跳，出现「只抬起 1 帧又落地」，
    画面上就是脚在抖。这是脚抖的直接来源。

    但**不能见短段就填**：如果那几帧里脚真的移动了（比如一步跨出去），把它填成"踩地"
    等于凭空造一个大台阶（实测造出过 25 cm）。所以抬起段要填，前提是两端位置差
    < max_jump_cm；踩地短段（一次浅触地）一律并到抬起。
    """
    m = np.asarray(mask, bool).copy()
    n = len(m)
    for _ in range(12):
        work = []
        for (a, b) in _runs(m):
            if b - a + 1 < min_run:
                work.append((a, b, True))            # 短踩地段 → 并到抬起
        for (a, b) in _runs(~m):
            if b - a + 1 < min_run:
                work.append((a, b, False))           # 短抬起段 → 看情况
        if not work:
            break
        did = False
        for (a, b, is_planted) in work:
            if is_planted:
                m[a:b + 1] = False
                did = True
                continue
            if pos is None or a - 1 < 0 or b + 1 >= n:
                m[a:b + 1] = True
                did = True
                continue
            d = float(np.linalg.norm(np.asarray(pos[b + 1]) - np.asarray(pos[a - 1]))) * 100
            if d <= max_jump_cm:
                m[a:b + 1] = True
                did = True
        if not did:
            break
    return m


# ------------------------------------------------------------------ ① 先定脚
def ankle_target(Af, planted, bad, gz, ah, cfg):
    """返回 ((N,3) 踝目标, 诊断 dict)。

    踩地段：如果这段里脚总共漂得不多（< freeze_cm），就**钉在段首位置**——
    真站住的时候脚不该有一点位移，抖的全部是模型噪声。
    如果漂得多（>= freeze_cm），说明这段时间里人真的走了（F 的踩地判定只看高度，
    一次低抬腿跨步也会被判成踩地），那就保留 F 原来的阶梯，只把竖直方向治干净。

    抬脚段：水平按 F（脚在空中的轨迹本来就是估的）；竖直用「抬脚高度」这条
    一维曲线平滑（5 帧 + 两端拉回 0），去掉 1 帧闪动。
    """
    g = cfg["smooth"]
    N = len(Af)
    out = np.asarray(Af, np.float64).copy()
    P = np.asarray(planted, bool) & ~bad

    frozen, kept = 0, 0
    for (a, b) in _runs(P):
        if b - a < 2:
            continue
        drift = float(np.max(np.linalg.norm(out[a:b + 1, :2] - out[a, :2], axis=1))) * 100
        if drift < g["freeze_cm"]:
            out[a:b + 1, :2] = out[a, :2]
            frozen += 1
        else:
            kept += 1

    # 水平速度上限：脚必须挪的时候，摊成慢速滑动，不许一帧瞬移。
    # F 原来是 3 帧斜坡（8 cm/3 帧 = 2.7 cm/帧），最坏的一帧跳了 25 cm。
    vmax = g["vmax_foot_cm"] / 100.0
    out[:, :2] = _rate_limit(out[:, :2], vmax)

    h = np.maximum(Af[:, 2] - (gz + ah), 0.0)
    h[P] = 0.0
    hs = np.maximum(_smooth1d(h, g["lift_smooth_win"]), 0.0)
    for (a, b) in _runs(~P):
        n = b - a + 1
        if n < 2:
            hs[a:b + 1] = 0.0
            continue
        t = np.arange(n) / (n - 1.0)
        h0, h1 = hs[a], hs[b]
        if a - 1 >= 0 and P[a - 1]:
            hs[a:b + 1] -= h0 * (1 - t)
        if b + 1 < N and P[b + 1]:
            hs[a:b + 1] -= h1 * t
        hs[a:b + 1] = np.maximum(hs[a:b + 1], 0.0)
    out[:, 2] = gz + ah + hs
    out[P, 2] = gz + ah

    zerr = float(np.max(np.abs(out[P, 2] - (gz + ah)))) if P.any() else 0.0
    return out, {"planted_runs": len(_runs(P)), "frozen": frozen, "kept": kept,
                 "z_err_cm": zerr * 100}


# ------------------------------------------------------------------ ② 再定胯
def _clamp_reach(root, off, A, P, reach):
    """胯被脚锁住：把胯投影回「两只脚都够得到」的范围（逐帧两球交集）。"""
    root = root.copy()
    for _ in range(20):
        worst = 0.0
        for k in range(2):
            m = P[:, k]
            if not m.any():
                continue
            H = root + off[:, k]
            d = np.linalg.norm(H - A[:, k], axis=1)
            over = m & (d > reach[k])
            if over.any():
                u = (A[:, k] - H) / np.maximum(d, 1e-9)[:, None]
                root[over] += u[over] * (d[over] - reach[k])[:, None]
                worst = max(worst, float((d[over] - reach[k]).max()))
        if worst < 1e-9:
            break
    return root


def _rate_limit(x, vmax, rounds=3):
    """斜坡限制：|x[f+1]-x[f]| <= vmax，且改动最小。

    前向一遍 + 后向一遍（再迭代几轮）。**不要用「两边各让一半」的写法**：
    那种写法的超量会一帧一帧往外扩散，25 cm 的一跳会被摊成整段 60 帧的缓慢滑动
    （实测把静帧中位数从 0 顶到 3.0 cm/帧）。这里只在必须的地方摊开，
    一跳 25 cm / 3 cm 上限 = 摊 8 帧，其它帧不动。
    """
    y = x.copy()
    n = len(y)
    if n < 2:
        return y
    for _ in range(rounds):
        for f in range(1, n):
            d = y[f] - y[f - 1]
            m = float(np.linalg.norm(d))
            if m > vmax:
                y[f] = y[f - 1] + d / m * vmax
        for f in range(n - 2, -1, -1):
            d = y[f] - y[f + 1]
            m = float(np.linalg.norm(d))
            if m > vmax:
                y[f] = y[f + 1] + d / m * vmax
    return y


def hip_target(rootF, conf, bad, cfg):
    g = cfg["smooth"]
    tgt = rootF.copy()
    for (a, b) in _segments(~bad):
        sl = slice(a, b + 1)
        A = _anchor_mask(conf[sl], g["w_hi"], g["min_run"])
        if A.sum() < 2:
            continue
        tgt[sl] = _target(rootF[sl], A)
    return tgt


# ------------------------------------------------------------------ 主函数
def smooth(Xw, kp2d, cfg, planted=None, ground_z=None, a_h=None, height=720.0,
           verbose=False):
    """返回 (Y, info)。Xw:(N,17,3) 世界系。骨长恒等于输入值，踩地脚位置恒等于 F。"""
    g = cfg["smooth"]
    X = np.asarray(Xw, dtype=np.float64)
    N = len(X)
    L = bone_lengths(X)
    rootF = 0.5 * (X[:, C.L_HIP] + X[:, C.R_HIP])
    bad = dirty_frames(rootF, X, cfg)

    if a_h is None:
        a_h = np.array([0.06, 0.06])
    a_h = np.asarray(a_h, np.float64)
    if ground_z is None:
        ground_z = float(np.min(X[:, [C.L_AN, C.R_AN], 2]) - a_h.min())

    kp2d = np.asarray(kp2d, np.float64)
    if planted is None:
        zh = X[:, [C.L_AN, C.R_AN], 2] - ground_z
        planted = np.abs(zh - a_h[None, :]) < 5e-3
    planted = np.asarray(planted, bool)
    P = np.zeros((N, 2), bool)
    flips = 0
    for k in range(2):
        P[:, k] = deflicker(planted[:, k], g["deadband_run"],
                            pos=X[:, LEGS[k][2], :2], max_jump_cm=g["deadband_jump_cm"])
        flips += int((P[:, k] != planted[:, k]).sum())

    # ① 先定脚
    A = np.zeros((N, 2, 3))
    tinfo = []
    for k in range(2):
        A[:, k], ti = ankle_target(X[:, LEGS[k][2]], P[:, k], bad, ground_z, a_h[k], cfg)
        tinfo.append(ti)

    # ② 再定胯
    if kp2d.ndim == 3:
        conf = 0.5 * (kp2d[:, C.L_HIP, 2] + kp2d[:, C.R_HIP, 2])
        conf = np.where(np.isfinite(conf), conf, 1.0)
    else:
        conf = np.ones(N)
    tgt = hip_target(rootF, conf, bad, cfg)
    off = np.stack([X[:, C.L_HIP] - rootF, X[:, C.R_HIP] - rootF], axis=1)   # (N,2,3)
    reach = np.array([(L[(LEGS[k][0], LEGS[k][1])] + L[(LEGS[k][1], LEGS[k][2])])
                      * cfg["anthro"]["reach_frac"] for k in range(2)])

    root = rootF.copy()
    step = g["step_root_cm"] / 100.0
    rounds = 0
    for _ in range(g["max_rounds"]):
        rounds += 1
        d = np.clip(tgt - root, -step, step)
        root = root + d
        root = _clamp_reach(root, off, A, P, reach)
        moved = float(np.abs(d).max()) * 100
        if moved < g["tol_cm"]:
            break
    # 物理速度上限：按段做（不跨脏帧拉平）
    vmax = g["vmax_root_cm"] / 100.0
    for (a, b) in _segments(~bad):
        if b - a >= 1:
            root[a:b + 1] = _rate_limit(root[a:b + 1], vmax)
    num_cap = 0
    for _ in range(6):                     # 夹紧和「够得到」会互相打，交替几轮再收敛
        dv = root - rootF
        nd = np.linalg.norm(dv, axis=1)
        cap = g["max_root_cm"] / 100.0
        over = nd > cap
        if over.any():
            root = np.where(over[:, None],
                            rootF + dv * (cap / np.maximum(nd, 1e-9))[:, None], root)
            num_cap = int(over.sum())
        root = _clamp_reach(root, off, A, P, reach)
        if not over.any():
            break

    dv = root - rootF
    nd = np.linalg.norm(dv, axis=1)
    nd_precap = nd.copy()
    over = np.zeros(len(root), bool)

    # ③ 上身刚性平移 + 解膝
    Y = X.copy()
    Y[:, :13] += (root - rootF)[:, None, :]
    unreachable = 0
    pulled_cm = 0.0
    for f in range(N):
        if bad[f]:
            continue
        for k in range(2):
            h, kn, an = LEGS[k]
            H = Y[f, h]
            T = A[f, k].copy()
            L1 = L[(h, kn)]
            L2 = L[(kn, an)]
            K, ok = IK.two_bone_ik(H, T, L1, L2, X[f, kn])
            if not ok:
                unreachable += 1
                dd = T - H
                nn = float(np.linalg.norm(dd))
                lim = L1 + L2 - 1e-6
                if nn > lim:
                    pulled_cm = max(pulled_cm, (nn - lim) * 100)
                    T = H + dd / max(nn, 1e-9) * lim
            Y[f, kn] = K
            Y[f, an] = T
    Y[bad] = X[bad]

    # ---------------- 诊断 ----------------
    # 骨长要分三个量看，混在一起会得出错误结论：
    #   leg      = 腿的两根骨（11-13/13-15/12-14/14-16），IK 用固定骨长解的，必须恒 0
    #   change   = 相对输入，任何一根骨的长度被改了多少（上身刚性平移 → 0；腿 → 0）
    #   spread   = 输入自己每帧的骨长散差。M2/GVHMR 的躯干骨长本来就不是刚性的
    #              （v72 0-367 的 5-11 在 0.39–0.52 m 之间变），这不是 G 造成的。
    legset = set()
    for (h, kn, an) in LEGS:
        legset.add((h, kn))
        legset.add((kn, an))
    berr = 0.0
    max_change = 0.0
    for (p, q) in BONES:
        ln = np.linalg.norm(Y[:, q] - Y[:, p], axis=1)
        lx = np.linalg.norm(X[:, q] - X[:, p], axis=1)
        max_change = max(max_change, float(np.max(np.abs(ln - lx))))
        if (p, q) in legset:
            berr = max(berr, float(np.max(np.abs(ln - L[(p, q)]))))
    # 踩地帧上踝的帧间位移：这才是「脚有没有滑」的正确口径
    # （不能拿「离段首的距离」量——F 的踩地段本身就有 8cm 阶梯式踏步）
    step = np.zeros(0)
    for k in range(2):
        for (a, b) in _runs(P[:, k] & ~bad):
            if b - a >= 1:
                step = np.concatenate([step, np.linalg.norm(
                    np.diff(Y[a:b + 1, LEGS[k][2]], axis=0), axis=1) * 100])
    slip_stats = ([round(float(np.median(step)), 4), round(float(np.percentile(step, 99)), 3),
                   round(float(step.max()), 3)] if len(step) else [0.0, 0.0, 0.0])
    slip = slip_stats[2]
    # 有多少帧卡在速度上限（判断「摊开」是不是变成了整段慢滑）
    capn = 0
    capt = 0
    for k in range(2):
        dd = np.linalg.norm(np.diff(Y[:, LEGS[k][2], :2], axis=0), axis=1) * 100
        capn += int((dd >= g["vmax_foot_cm"] - 1e-6).sum())
        capt += len(dd)
    # 脏帧不参与跳变统计（那是锁错人，本来就该剔除，不是算法结果）
    # 脏帧前后各 2 帧都不算：那几帧的跳变是「锁错人」留下的，不是算法结果。
    # （只冻结紧邻帧没用——会把台阶推到再外面一帧，反而更差，试过。）
    far = bad.copy()
    for _ in range(2):
        nxt = far.copy()
        nxt[1:] |= far[:-1]
        nxt[:-1] |= far[1:]
        far = nxt
    keep = (~far)[1:] & (~far)[:-1]          # 长度 N-1，对应 diff 的每一条边
    jc = 0.0
    for k in (15, 16):
        dd = np.linalg.norm(np.diff(Y[:, k], axis=0), axis=1) * 100
        if keep.any():
            jc = max(jc, float(dd[keep].max()))
    def _p95_clean(Z):
        dd = np.linalg.norm(np.diff(Z, axis=0), axis=2) * 100
        m = dd.max(1)
        return float(np.percentile(m[keep], 95)) if keep.any() else 0.0
    zmin = float(np.min(Y[:, [C.L_AN, C.R_AN], 2] - ground_z - a_h[None, :])) * 100
    spread = 0.0
    for (p, q) in BONES:
        lx = np.linalg.norm(X[:, q] - X[:, p], axis=1)
        spread = max(spread, float(lx.max() - lx.min()))
    info = {
        "method": "foot_first_hip_second_knee_ik",
        "rounds": rounds,
        "bone_err_mm_max": round(berr * 1000, 6),
        "bone_change_mm_max": round(max_change * 1000, 6),
        "input_bone_spread_mm": round(spread * 1000, 2),
        "foot_slip_max_cm": round(slip, 6),
        "foot_step_cm": slip_stats,
        "ankle_below_floor_cm": round(min(0.0, zmin), 6),
        "dirty_frames": int(bad.sum()),
        "dirty_segments": len(_segments(~bad)),
        "deflicker_flips": int(flips),
        "planted_runs": [t["planted_runs"] for t in tinfo],
        "frozen_runs": [t["frozen"] for t in tinfo],
        "kept_runs": [t["kept"] for t in tinfo],
        "root_move_cm": [round(float(np.median(np.linalg.norm(root - rootF, axis=1))) * 100, 2),
                         round(float(np.max(np.linalg.norm(root - rootF, axis=1))) * 100, 2)],
        "root_want_cm": round(float(np.max(nd_precap)) * 100, 2),
        "root_cap_hit": int(num_cap),
        "unreachable_frames": int(unreachable),
        "ankle_pull_max_cm": round(pulled_cm, 3),
        "planted_ratio": [round(float(P[:, 0].mean()), 3), round(float(P[:, 1].mean()), 3)],
        "at_vmax_ratio": round(capn / max(capt, 1) * 100, 2),
        "ankle_max_clean_cm": round(jc, 2),
        "all_p95_clean_before": round(_p95_clean(X), 2),
        "all_p95_clean_after": round(_p95_clean(Y), 2),
        "jump_before": {k: [round(x, 2) for x in v] for k, v in jump_stats(X).items()},
        "jump_after": {k: [round(x, 2) for x in v] for k, v in jump_stats(Y).items()},
    }
    if verbose:
        print("    轮数 %d 骨长 %.6f mm 脚滑 %.6f cm 脏帧 %d 够不到 %d 帧" % (
            rounds, info["bone_err_mm_max"], info["foot_slip_max_cm"],
            info["dirty_frames"], unreachable))
    return Y, info


def _rot_between(u, v):
    """把 u 转到 v 的最小旋转矩阵（都是单位向量）。"""
    a = np.cross(u, v)
    c = float(np.dot(u, v))
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        if c > 0:
            return np.eye(3)
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(u, ref)
        ax = ax / np.linalg.norm(ax)
        return 2.0 * np.outer(ax, ax) - np.eye(3)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + K + (K @ K) / (1.0 + c)


def rigid_rebuild(X, Xref, L):
    """按固定骨长重建：上身整块做刚体变换，腿/臂保留方向、长度用固定值。

    上身（0..12）不做任何相对变形——用 (11,12) 定义刚体变换，把 Xref 的上身搬过来；
    腿和手臂保留 X 里的**方向**，长度换成固定值 L。所以 16 根骨长精确。
    """
    X = np.asarray(X, np.float64)
    Xref = np.asarray(Xref, np.float64)
    Y = np.zeros_like(X)
    LEGS_ = ((C.L_HIP, C.L_KN, C.L_AN), (C.R_HIP, C.R_KN, C.R_AN))
    ARMS_ = ((C.L_SH, C.L_EL, C.L_WR), (C.R_SH, C.R_EL, C.R_WR))
    for t in range(len(X)):
        p = 0.5 * (X[t, C.L_HIP] + X[t, C.R_HIP])
        p0 = 0.5 * (Xref[t, C.L_HIP] + Xref[t, C.R_HIP])
        h = X[t, C.R_HIP] - X[t, C.L_HIP]
        h0 = Xref[t, C.R_HIP] - Xref[t, C.L_HIP]
        R = _rot_between(h0 / (np.linalg.norm(h0) + 1e-12), h / (np.linalg.norm(h) + 1e-12))
        Y[t, :13] = (Xref[t, :13] - p0) @ R.T + p
        for (a, b, c) in LEGS_ + ARMS_:
            d1 = X[t, b] - X[t, a]
            Y[t, b] = Y[t, a] + d1 / (np.linalg.norm(d1) + 1e-12) * L[(a, b)]
            d2 = X[t, c] - X[t, b]
            Y[t, c] = Y[t, b] + d2 / (np.linalg.norm(d2) + 1e-12) * L[(b, c)]
    return Y


def jump_stats(X):
    dv = np.linalg.norm(np.diff(X, axis=0), axis=2) * 100.0
    out = {}
    for k, js in GROUPS.items():
        m = np.max(dv[:, list(js)], axis=1)
        out[k] = (float(np.median(m)), float(np.percentile(m, 95)), float(m.max()))
    m = dv.reshape(len(dv), -1).max(1)
    out["all"] = (float(np.median(m)), float(np.percentile(m, 95)), float(m.max()))
    return out


# ------------------------------------------------------------------ 自检
def _person(N, gz=0.0, ah=0.06):
    X = np.zeros((N, 17, 3))
    X[:, C.L_HIP] = [-0.11, 0.0, 1.00]
    X[:, C.R_HIP] = [0.11, 0.0, 1.00]
    X[:, C.L_KN] = [-0.12, 0.02, 0.58]
    X[:, C.R_KN] = [0.12, 0.02, 0.58]
    X[:, C.L_AN] = [-0.12, 0.02, gz + ah]
    X[:, C.R_AN] = [0.12, 0.02, gz + ah]
    X[:, 5] = [-0.17, -0.01, 1.43]
    X[:, 6] = [0.17, -0.01, 1.43]
    X[:, 7] = [-0.21, 0.0, 1.19]
    X[:, 8] = [0.21, 0.0, 1.19]
    X[:, 9] = [-0.23, 0.02, 0.96]
    X[:, 10] = [0.23, 0.02, 0.96]
    X[:, 0] = [0.0, 0.10, 1.60]
    X[:, 1] = [-0.03, 0.08, 1.63]
    X[:, 2] = [0.03, 0.08, 1.63]
    X[:, 3] = [-0.07, 0.09, 1.61]
    X[:, 4] = [0.07, 0.09, 1.61]
    return X


def self_test():
    ok = True
    cfg = C.load_cfg()
    g = cfg["smooth"]
    print("== hum40_smooth（G2：先定脚、再定胯、最后解膝）自检 ==")
    N = 60
    gz, ah = 0.0, 0.06
    X = _person(N, gz, ah)
    t = np.arange(N) / 30.0
    lift = 0.10 * np.maximum(0.0, np.sin(2 * np.pi * 1.0 * t)) ** 2
    X[:, [C.L_AN, C.R_AN], 2] += lift[:, None]
    P = np.stack([lift < 1e-9, lift < 1e-9], axis=1)
    L0 = bone_lengths(X)
    Y, info = smooth(X, np.full((N, 17, 3), 0.9), cfg, planted=P,
                     ground_z=gz, a_h=np.array([ah, ah]))

    worst = 0.0
    for (a, b) in BONES:
        l1 = np.linalg.norm(Y[:, b] - Y[:, a], axis=1)
        worst = max(worst, float(np.max(np.abs(l1 - L0[(a, b)]))))
    print("  1) 16 根骨长最大误差 %.10f m（必须 0）" % worst)
    ok &= worst < 1e-12

    print("  2) 踩地帧最大滑移 %.8f cm（必须 0）；踝最低 %.6f cm（必须 ≥0）" % (
        info["foot_slip_max_cm"], info["ankle_below_floor_cm"]))
    ok &= info["foot_slip_max_cm"] < 1e-6
    ok &= info["ankle_below_floor_cm"] >= -1e-9

    hs = Y[:, C.L_AN, 2] - (gz + ah)
    print("  3) 抬脚高度 最小 %.6f / 最大 %.3f m（应 0 ~ ≈0.10）" % (hs.min(), hs.max()))
    ok &= hs.min() > -1e-9 and hs.max() < 0.13

    bad = _person(40, gz, ah)                       # 底子是踩地（踝高 = gz+a_h）
    bad[18, C.L_AN, 2] += 0.05                     # 只有一帧抬起 → 应被去闪烁填平
    bad[25:31, C.L_AN, 2] += 0.06                  # 6 帧真抬脚 → 必须保留
    Pb = np.abs(bad[:, [C.L_AN, C.R_AN], 2] - (gz + ah)) < 1e-6
    Yb, ib = smooth(bad, np.full((40, 17, 3), 0.9), cfg, planted=Pb,
                    ground_z=gz, a_h=np.array([ah, ah]))
    print("  4) 1 帧抬起被填平 %d 帧；处理后踩地滑移 %.8f cm" % (
        ib["deflicker_flips"], ib["foot_slip_max_cm"]))
    ok &= ib["deflicker_flips"] >= 1
    ok &= ib["foot_slip_max_cm"] < 1e-6

    jump = _person(40, gz, ah)
    jump[20:] += np.array([0.0, 0.60, 0.0])
    Yj, ij = smooth(jump, np.full((40, 17, 3), 0.9), cfg, planted=np.ones((40, 2), bool),
                    ground_z=gz, a_h=np.array([ah, ah]))
    print("  5) 60cm 瞬移：脏帧 %d、段数 %d（应判脏并切开）" % (
        ij["dirty_frames"], ij["dirty_segments"]))
    ok &= ij["dirty_frames"] > 0 and ij["dirty_segments"] >= 2

    print("  6) 胯最大移动 %.2f cm（预算 %.1f）" % (info["root_move_cm"][1], g["max_root_cm"]))
    ok &= info["root_move_cm"][1] <= g["max_root_cm"] + 1e-6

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
