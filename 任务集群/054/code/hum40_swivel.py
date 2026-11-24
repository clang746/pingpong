#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 膝盖的旋转自由度（swivel angle）约束。

## 为什么需要这个

「上半身和脚的位置定住，反解出膝盖」——这正是现在 H 档的结构（先定脚、再定胯、
最后两骨 IK 解膝）。两骨 IK 有一个**绕「髋-踝」轴的旋转自由度**（文献里叫 swivel
angle / 旋转角，Korein & Badler 1982、Tolani 2000）：

    膝角只由 |髋-踝| 决定（余弦定理），跟这个自由度无关；
    但膝盖在垂直于该轴的圆上可以转到任意方位。

我原来逐帧独立地取「离上一版膝盖最近的那个方位」，两个相邻帧的几何稍有不同，
这个方位就会跳；**腿越接近伸直，圆的半径越小，方位一转膝盖就横着甩出去**——
用户看到的「膝盖扭来扭去、往两边挤」就是它。

## 怎么修

把 swivel 当成一条一维时间序列：
1. 从当前骨架反算每帧每腿的 swivel；
2. 展开相位 → 双向低通 → 前向/后向限速（只削抖动，保留真实的转身）；
3. 用平滑后的 swivel 重新放膝盖，**髋和踝一个字节都不动**。

因为膝角只由 |髋-踝| 决定，所以这一步：
- 骨长 **不变**（构造保证：膝盖到髋 = L1、到踝 = L2）；
- 膝角 **不变**；
- 踝 **不动**（着地约束、滑移指标全不受影响）；
- 只改「膝盖朝哪个方向凸」。
"""

import numpy as np

import hum40_contact as C
import hum40_smooth as S

EPS = 1e-9


# ------------------------------------------------------------------ 基与角
def _basis(hip, ankle, fwd):
    """返回 (轴 a 单位向量, e1 = fwd 在垂直面内的投影, e2 = a×e1, |ankle-hip|)。"""
    v = ankle - hip
    d = float(np.linalg.norm(v))
    if d < EPS:
        d = EPS
    a = v / d
    e1 = fwd - float(np.dot(fwd, a)) * a
    n = float(np.linalg.norm(e1))
    if n < 1e-6:                       # forward 与轴几乎平行（腿正对镜头）：退化
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = ref - float(np.dot(ref, a)) * a
        n = float(np.linalg.norm(e1))
        if n < 1e-9:
            return a, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), d
    e1 = e1 / n
    e2 = np.cross(a, e1)
    return a, e1, e2, d


def swivel_of(hip, knee, ankle, fwd):
    """膝盖绕「髋→踝」轴的方位角（弧度）。0 = 膝盖朝 fwd 方向凸。"""
    a, e1, e2, _ = _basis(hip, ankle, fwd)
    v = knee - hip
    v = v - float(np.dot(v, a)) * a
    return float(np.arctan2(float(np.dot(v, e2)), float(np.dot(v, e1))))


def knee_from(hip, ankle, L1, L2, sw, fwd):
    """给定 swivel（弧度）反解膝盖位置。骨长精确、踝不动。

    |髋-踝| 比 L1+L2 还长时（够不到）就按伸直处理：膝盖落在髋→踝连线上的 L1 处。
    """
    a, e1, e2, d = _basis(hip, ankle, fwd)
    reach = L1 + L2
    if d >= reach - 1e-9:
        return hip + a * L1
    cosh = (L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d)
    cosh = float(np.clip(cosh, -1.0, 1.0))
    h = L1 * cosh
    r = L1 * float(np.sqrt(max(0.0, 1.0 - cosh * cosh)))
    return hip + a * h + r * (np.cos(sw) * e1 + np.sin(sw) * e2)


def body_forward(X):
    """身体朝前方向（水平面内）：由左右髋定轴、用鼻子定正负。

    不用「鼻子-髋」直接当方向：人转头时鼻子会甩，膝盖不该跟着甩。
    """
    right = X[:, C.R_HIP] - X[:, C.L_HIP]
    right[:, 2] = 0.0
    up = np.array([0.0, 0.0, 1.0])
    fwd = np.cross(right, up)
    nose = X[:, 0] - 0.5 * (X[:, C.L_HIP] + X[:, C.R_HIP])
    sgn = np.sign(np.sum(fwd * nose, axis=1))
    sgn[sgn == 0] = 1.0
    fwd = fwd * sgn[:, None]
    n = np.linalg.norm(fwd, axis=1, keepdims=True)
    n[n < EPS] = 1.0
    return fwd / n


# ------------------------------------------------------------------ 平滑
def _rate_limit_1d(x, vmax, rounds=3):
    """|x[f+1]-x[f]| <= vmax，前向一遍 + 后向一遍（学 G 档的教训：
    「两边各让一半」会把一次跳变摊成整段慢滑）。"""
    y = np.asarray(x, np.float64).copy()
    n = len(y)
    if n < 2 or vmax <= 0:
        return y
    for _ in range(rounds):
        for f in range(1, n):
            d = y[f] - y[f - 1]
            if abs(d) > vmax:
                y[f] = y[f - 1] + np.sign(d) * vmax
        for f in range(n - 2, -1, -1):
            d = y[f] - y[f + 1]
            if abs(d) > vmax:
                y[f] = y[f + 1] + np.sign(d) * vmax
    return y


def radius(X, L=None):
    """膝盖到「髋-踝」轴的距离 r（米），(N,2)。

    r = L1·sin(∠髋)，由余弦定理算，只依赖 |髋-踝| 和骨长。
    **r 小 = 腿接近伸直 = 膝盖贴着轴，此时 swivel 反算出来是纯噪声**：
    实测 v72 0-367 右腿 d/reach 到 0.994、r 只剩 6.5 cm，反算的 swivel 在 ±180° 之间乱跳
    （范围 354°），其中 r 最小的 10% 帧就贡献了 187°。
    """
    if L is None:
        L = S.bone_lengths(X)
    N = len(X)
    out = np.zeros((N, 2))
    for k, (h, kn, an) in enumerate(S.LEGS):
        L1, L2 = L[(h, kn)], L[(kn, an)]
        d = np.linalg.norm(X[:, an] - X[:, h], axis=1)
        d = np.maximum(d, 1e-6)
        cosh = (L1 * L1 + d * d - L2 * L2) / (2.0 * L1 * d)
        out[:, k] = L1 * np.sqrt(np.maximum(0.0, 1.0 - np.clip(cosh, -1.0, 1.0) ** 2))
    return out


def measure(X, fwd=None):
    """每帧每腿的 swivel（度）。返回 (N,2)。"""
    N = len(X)
    if fwd is None:
        fwd = body_forward(X)
    out = np.zeros((N, 2))
    for k, (h, kn, an) in enumerate(S.LEGS):
        for t in range(N):
            out[t, k] = np.degrees(swivel_of(X[t, h], X[t, kn], X[t, an], fwd[t]))
    return out


def smooth_swivel(sw_deg, cfg, trust=None):
    """展开相位 → 只用可信帧插值 → 低通 → 限速。

    trust: (N,) 或 (N,2) 的布尔掩码，False 表示这一帧的 swivel 反算值不可信
    （腿太直、膝盖贴着轴），要用前后可信帧插值补上。
    """
    g = cfg["swivel"]
    arr = np.asarray(sw_deg, np.float64)
    one = arr.ndim == 1
    A = arr[:, None] if one else arr
    T = None
    if trust is not None:
        T = np.asarray(trust, bool)
        T = T[:, None] if T.ndim == 1 else T
    out = np.empty_like(A)
    for k in range(A.shape[1]):
        raw = A[:, k]
        tk = None if T is None else T[:, k]
        if tk is not None and tk.sum() >= 3:
            idx = np.where(tk)[0]
            # 先在可信子序列上展开相位，再插值到全部帧：
            # 直接在含噪帧上 unwrap 会被那些 ±180 的乱跳带偏。
            sub = np.degrees(np.unwrap(np.radians(raw[idx])))
            s = np.interp(np.arange(len(raw)), idx, sub)
        else:
            s = np.degrees(np.unwrap(np.radians(raw)))
        s = S._smooth1d(s, int(g["win"]))
        s = _rate_limit_1d(s, float(g["max_deg_per_frame"]), int(g["rounds"]))
        s = _soft_limit(s, float(g["soft_limit_deg"]), float(g["hard_limit_deg"]))
        out[:, k] = s
    return out[:, 0] if one else out


def _soft_limit(s, soft, hard):
    """把 |swivel| 软压到 hard 以内：soft 以内原样，超出部分按 1:0.25 压。

    为什么必须有：swivel 是膝盖相对**身体前方**的方位角。膝盖朝后弯是反关节，
    所以解剖上 |swivel| 不该超过 90°。实测有几段平滑后仍有 100–183°
    （v72 459-550 183°、v74 766-923 117°）——那就是膝盖绕到腿后面去了，
    看起来就是「膝盖扭到不该在的地方」。硬切会产生台阶，所以按 1:0.25 软压。
    """
    a = np.abs(s)
    out = np.where(a <= soft, a, soft + (a - soft) * 0.25)
    out = np.minimum(out, hard)
    return np.sign(s) * out


def apply(X, cfg, L=None, fwd=None):
    """把膝盖按平滑后的 swivel 重新放一遍。X:(N,17,3)，返回 (X_out, info)。

    髋、踝一个字节都不动；骨长、膝角按构造不变。
    """
    X = np.asarray(X, np.float64).copy()
    N = len(X)
    if L is None:
        L = S.bone_lengths(X)
    if fwd is None:
        fwd = body_forward(X)

    r = radius(X, L)
    trust = r > (cfg["swivel"]["min_r_cm"] / 100.0)
    sw0 = measure(X, fwd)
    sw1 = smooth_swivel(sw0, cfg, trust=trust)

    moved = []
    for k, (h, kn, an) in enumerate(S.LEGS):
        L1 = L[(h, kn)]
        L2 = L[(kn, an)]
        for t in range(N):
            new = knee_from(X[t, h], X[t, an], L1, L2, np.radians(sw1[t, k]), fwd[t])
            moved.append(float(np.linalg.norm(new - X[t, kn])))
            X[t, kn] = new

    # 诊断
    th = _knee_angles(X)
    d_sw = np.abs(np.diff(sw1, axis=0))
    info = {
        "swivel_trust_ratio": [round(float(trust[:, k].mean()), 3) for k in range(2)],
        "radius_p50_cm": [round(float(np.median(r[:, k])) * 100, 1) for k in range(2)],
        "swivel_raw_p50": [round(float(np.median(sw0[:, k])), 1) for k in range(2)],
        "swivel_raw_range": [round(float(sw0[:, k].max() - sw0[:, k].min()), 1) for k in range(2)],
        "swivel_smooth_range": [round(float(sw1[:, k].max() - sw1[:, k].min()), 1) for k in range(2)],
        "swivel_step_p50": round(float(np.median(d_sw)), 2),
        "swivel_step_max": round(float(d_sw.max()), 2),
        "knee_moved_p50_cm": round(float(np.median(moved)) * 100, 2),
        "knee_moved_max_cm": round(float(np.max(moved)) * 100, 2),
        "knee_min_deg": round(float(th.min()), 1),
        "knee_p50_deg": round(float(np.median(th)), 1),
    }
    return X, info


def _knee_angles(X):
    out = []
    for (h, kn, an) in S.LEGS:
        v1 = X[:, h] - X[:, kn]
        v2 = X[:, an] - X[:, kn]
        n = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + EPS
        out.append(np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1) / n, -1, 1))))
    return np.concatenate(out)


# ------------------------------------------------------------------ 自检
def self_test():
    ok = True
    cfg = C.load_cfg()
    print("== hum40_swivel（膝盖旋转自由度）自检 ==")

    rng = np.random.default_rng(0)
    N = 60
    X = np.zeros((N, 17, 3))
    hip = np.array([-0.10, 0.0, 1.00])
    ank = np.array([-0.10, 0.05, 0.22])      # |髋-踝| = 0.78 < L1+L2 = 0.83，腿是弯的
    L1, L2 = 0.40, 0.43
    for t in range(N):
        X[t, C.L_HIP] = hip + np.array([0.0, 0.01 * np.sin(t * 0.2), 0.0])
        X[t, C.L_AN] = ank + np.array([0.0, 0.01 * np.sin(t * 0.35), 0.0])
        X[t, C.R_HIP] = X[t, C.L_HIP] + np.array([0.20, 0.0, 0.0])
        X[t, C.R_AN] = X[t, C.L_AN] + np.array([0.20, 0.0, 0.0])
        X[t, 0] = 0.5 * (X[t, C.L_HIP] + X[t, C.R_HIP]) + np.array([0.0, 0.15, 0.55])
    fwd = np.tile(np.array([0.0, 1.0, 0.0]), (N, 1))

    # 1) 往返：给定 swivel 造膝盖，再反算 swivel，应一致
    err = 0.0
    for sw in (-80.0, -30.0, 0.0, 25.0, 70.0):
        k = knee_from(X[0, C.L_HIP], X[0, C.L_AN], L1, L2, np.radians(sw), fwd[0])
        back = np.degrees(swivel_of(X[0, C.L_HIP], k, X[0, C.L_AN], fwd[0]))
        err = max(err, abs(back - sw))
    print("  1) 往返误差 %.2e 度（应 < 1e-6）" % err)
    ok &= err < 1e-6

    # 2) 骨长与膝角：用带噪声的 swivel 重放，两者都不许变
    sw_raw = 20.0 * np.sin(np.arange(N) * 0.9) + 8.0 * rng.normal(size=N)
    for t in range(N):
        X[t, C.L_KN] = knee_from(X[t, C.L_HIP], X[t, C.L_AN], L1, L2,
                                 np.radians(sw_raw[t]), fwd[t])
        # 右腿也要摆好：bone_lengths 是取中位数，右腿若留在原点会把腿骨长算成垃圾，
        # 后面校验膝角时就会把右腿的乱值算进来（自检第一版就是这么误报 0.86 度的）。
        X[t, C.R_KN] = knee_from(X[t, C.R_HIP], X[t, C.R_AN], L1, L2,
                                 np.radians(-sw_raw[t] * 0.5), fwd[t])
    th0 = _knee_angles(X)
    L0 = S.bone_lengths(X)
    Y, info = apply(X, cfg, fwd=fwd)
    th1 = _knee_angles(Y)
    e_bone = 0.0
    for (a, b) in ((C.L_HIP, C.L_KN), (C.L_KN, C.L_AN)):
        ln = np.linalg.norm(Y[:, b] - Y[:, a], axis=1)
        e_bone = max(e_bone, float(np.max(np.abs(ln - L0[(a, b)]))))
    e_th = float(np.max(np.abs(th1 - th0)))
    e_ank = float(np.max(np.abs(Y[:, C.L_AN] - X[:, C.L_AN])))
    print("  2) 重放后：骨长误差 %.2e m、膝角变化 %.2e 度、踝位移 %.2e m（都应为 0）"
          % (e_bone, e_th, e_ank))
    ok &= e_bone < 1e-9 and e_th < 1e-6 and e_ank < 1e-12

    # 3) 抖动必须被压掉，膝不动也要保持不动
    sw_s = smooth_swivel(sw_raw, cfg)
    sd0 = float(np.median(np.abs(np.diff(sw_raw))))
    sd1 = float(np.median(np.abs(np.diff(sw_s))))
    print("  3) swivel 帧间变化 中位 %.2f → %.2f 度/帧；最大 %.2f → %.2f（上限 %.1f）"
          % (sd0, sd1, np.abs(np.diff(sw_raw)).max(), np.abs(np.diff(sw_s)).max(),
             cfg["swivel"]["max_deg_per_frame"]))
    ok &= sd1 < sd0 * 0.6
    ok &= np.abs(np.diff(sw_s)).max() <= cfg["swivel"]["max_deg_per_frame"] + 1e-6

    # 4) 腿伸直时膝盖不许横甩：|髋-踝| 接近 L1+L2 时，圆的半径 → 0
    st_ank = X[0, C.L_HIP] + np.array([0.0, 0.0, -(L1 + L2) * 0.999])
    k_straight = knee_from(X[0, C.L_HIP], st_ank, L1, L2, np.radians(60.0), fwd[0])
    _u = np.array([0.0, 0.0, -1.0])
    _v = k_straight - X[0, C.L_HIP]
    r_off = float(np.linalg.norm(_v - np.dot(_v, _u) * _u))
    print("  4) 腿伸直到 99.9%% 时，膝盖离轴的横向距离 %.2f mm（应 < 20）" % (r_off * 1000))
    ok &= r_off < 0.02

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print(__doc__)
