#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032 方案 M0s：M0（4D-Humans 逐帧）+ 前后帧双向平滑。纯 numpy，不装 filterpy。

模型：每个关节、每个坐标轴独立一个「匀加速」卡尔曼滤波 + RTS 双向平滑
（任务单指定匀加速模型）。观测噪声随置信度变低而放大。
RTS 用教科书公式：C = P_f F^T / P_pred，均值项用预测值 x_pred（两处必须一致，
初版把 C 的分母写成滤波后协方差导致发散，已修）。

阈值/参数（写死在开头，任务单要求）：
- SIG_A = 20 mm/帧²：加速度过程噪声。合成数据调参：抖动降到 52%、挥拍保留 89%
  （目标：抖动比 <60%、挥拍保留 >85%；"挥拍被抹平"是 CLAUDE.md 里的重错，宁顺着勿压平）。
- R_BASE = 25 mm²：conf=1 时的观测噪声。
- CONF_FLOOR = 0.3：置信度下限（防除零爆炸）。

用法：
    python analysis/hum32_smooth.py --in out/v66_0-274__M0.npz --out out/v66_0-274__M0s.npz
    python analysis/hum32_smooth.py --selftest     # 合成数据自检（应打出 达标）
输入 npz 至少含 joints_cam (N,17,3)；有 conf (N,17) 就用，没有按 1.0。
输出 = 输入全部键 + 平滑后的 joints_cam / joints_table / joints_2d_reproj + smoothed=True。
"""
import argparse

import numpy as np

SIG_A = 20.0        # 加速度过程噪声标准差（mm/帧²）
R_BASE = 25.0       # 观测噪声基准（mm²）
CONF_FLOOR = 0.3


def smooth_ca(z, conf_ax, sig_a=SIG_A, r_base=R_BASE):
    """单关节单轴：z (N,) 观测（可含 nan=无观测），conf_ax (N,) 置信度。返回平滑序列。"""
    n = len(z)
    dt = 1.0
    F = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]], float)
    qa = np.array([[dt ** 4 / 4, dt ** 3 / 2, dt ** 2 / 2],
                   [dt ** 3 / 2, dt ** 2, dt],
                   [dt ** 2 / 2, dt, 1]])
    Q = qa * (sig_a ** 2)
    H = np.array([[1.0, 0.0, 0.0]])

    valid = ~np.isnan(z)
    if not valid.any():
        return z.copy()
    z0 = np.nan_to_num(z, nan=0.0)
    first = int(np.argmax(valid))
    x = np.array([z0[first], 0.0, 0.0])
    P = np.diag([r_base, 1.0, 1.0])
    xf, Pf, xp, Pp = [], [], [], []
    for k in range(n):
        if k > first:
            x = F @ x
            P = F @ P @ F.T + Q
        xp.append(x.copy())
        Pp.append(P.copy())
        if valid[k]:
            c = max(conf_ax[k], CONF_FLOOR)
            R = r_base / c ** 2
            K = (P @ H.T) / ((H @ P @ H.T)[0, 0] + R)
            x = x + K.flatten() * (z0[k] - (H @ x)[0])
            P = (np.eye(3) - K @ H) @ P
        xf.append(x.copy())
        Pf.append(P.copy())
    xs = [None] * n
    xs[-1] = xf[-1]
    for k in range(n - 2, -1, -1):
        C = Pf[k] @ F.T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
    out = np.array([x[0] for x in xs])
    out[~valid] = np.nan
    return out


def smooth_field(arr, conf=None):
    arr = arr.astype(np.float64)
    n, j, _ = arr.shape
    conf = np.ones((n, j)) if conf is None else conf
    conf = np.clip(conf.astype(np.float64), CONF_FLOOR, 1.0)
    out = np.empty_like(arr)
    for j_ in range(j):
        for ax in range(3):
            out[:, j_, ax] = smooth_ca(arr[:, j_, ax], conf[:, j_])
    return out


def selftest():
    """合成数据自检：平稳段抖动应明显下降，挥拍保留应 >85%。"""
    rng = np.random.RandomState(7)
    n = 121
    t = np.arange(n) / 30.0
    base = np.stack([20 * np.sin(2 * np.pi * 0.5 * t + o) + 0.5 * t + 50 for o in range(3)], axis=1)
    base = np.tile(base[:, None, :], (1, 17, 1))
    base[:, 9, 0] += np.where((t > 2.0) & (t < 2.2), (t - 2.0) * (2.2 - t) * 4 * 1000, 0)
    pos = base + rng.randn(n, 17, 3) * 3
    conf = rng.uniform(0.4, 1.0, (n, 17))

    sm = smooth_field(pos, conf)

    def metrics(b, orig):
        sw = slice(55, 70)
        jump = (np.abs(np.diff(b[sw, 9, 0])).mean()
                / np.abs(np.diff(orig[sw, 9, 0])).mean())
        ca = slice(75, 115)
        jit = (np.abs(np.diff(b[ca, 0, 0], axis=0)).mean()
               / np.abs(np.diff(orig[ca, 0, 0], axis=0)).mean())
        return jump, jit

    jump, jit = metrics(sm, pos)
    ok = jit < 0.6 and jump > 0.85
    print(f"自检：挥拍保留 {jump * 100:.0f}%（要求 >85%），平稳段抖动比 {jit * 100:.0f}%（要求 <60%）"
          f" → {'达标' if ok else '不达标'}")
    assert ok, "M0s 自检不达标"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out", dest="out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.inp or not a.out:
        raise SystemExit("需要 --in/--out 或 --selftest")

    z = np.load(a.inp)
    out = {k: z[k] for k in z.files}
    conf = z["conf"] if "conf" in z.files else None
    for key in ("joints_cam", "joints_table", "joints_2d_reproj"):
        if key in z.files:
            sm = smooth_field(z[key], conf)
            out[key] = sm.astype(np.float32) if key == "joints_2d_reproj" else sm
            print(f"{key}: 平均改动 {np.abs(sm - z[key]).mean():.2f}")
    out["smoothed"] = np.array(True)
    np.savez(a.out, **out)
    print("写出", a.out)


if __name__ == "__main__":
    main()
