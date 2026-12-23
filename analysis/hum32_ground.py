#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032 方案 M3：地面约束后处理（纯 CPU / numpy，不装 filterpy）。

原理（任务单第 2 步第 5 条）：
  单目人体 3D 最容易算错的是"离镜头多远"，表现为整个人在 z（高度）上漂移。
  球台面是 z=0，地面是 z=-0.76 米。脚真的着地时，脚底应该贴在 -0.76。
  所以只优化**人的整体平移**，让着地帧的脚贴地，同时让平移随时间平滑；
  **不动姿态、不动骨架形状**。

红线（照任务-012 与任务单）：
  - 只在脚确实拍进画面时才用：RTMW 脚点置信度 > 0.5 且点在画面内。
    除 front_side 外其余场次双脚可见只有 0–11%，画面外的腿是模型编的，
    不能拿编出来的脚去压地面。
  - **只用脚踩地，不用身高**：这两个约束互相打架（任务-012 的坑）。
  - 这是"约束生效了"的几何自检，不是"准"的证明；准不准以用户看图为准。

自检跑法：python analysis/hum32_ground.py --self-test
"""
import argparse
import json
import numpy as np

# ---- 阈值一律写死在这里，方便核对 ----
GROUND_Z = -0.76          # 米，球台面 z=0
ANKLE_IDS = (15, 16)      # COCO17 的左右脚踝（0 起）
CONF_MIN = 0.5            # RTMW 脚点置信度下限
FOOT_SPEED_MAX = 0.06     # 米/帧，脚踝比这慢就算"着地候选"
SMOOTH_LAMBDA = 8.0       # 平移序列二阶差分惩罚权重
MAX_SHIFT = 0.60          # 米，单次修正上限，防止把人搬飞

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]


def pick_ground_frames(joints_table, conf=None, visible=None,
                       conf_min=CONF_MIN, foot_speed_max=FOOT_SPEED_MAX, axis=2):
    """返回 (usable[N] bool, z_target[N] float, speed[N,2] float)。

    usable 的帧同时满足：
      1) 至少一只脚踝置信度 > conf_min 且在画面内（visible）；
      2) 该脚踝相邻帧位移 < foot_speed_max（脚没在挥）。
    z_target 用**可用脚踝**的 z 中位数，避免一只脚在画面外拖偏。
    """
    j = np.asarray(joints_table, dtype=np.float64)
    n = j.shape[0]
    if j.ndim != 3 or j.shape[1] != 17 or j.shape[2] != 3:
        raise ValueError("joints_table 必须是 (N,17,3)，COCO17 顺序")
    if conf is None:
        conf = np.ones((n, 17))
    if visible is None:
        visible = np.ones((n, 17), dtype=bool)
    conf = np.asarray(conf, dtype=np.float64)
    visible = np.asarray(visible, dtype=bool)

    ok = (conf[:, list(ANKLE_IDS)] > conf_min) & visible[:, list(ANKLE_IDS)]
    speed = np.full((n, 2), np.inf)
    speed[1:] = np.linalg.norm(np.diff(j[:, list(ANKLE_IDS), :], axis=0), axis=2)
    speed[0] = speed[1]
    slow = speed < foot_speed_max

    usable = np.zeros(n, dtype=bool)
    z_target = np.full(n, np.nan)
    for i in range(n):
        cand = ok[i] & slow[i]
        if cand.any():
            usable[i] = True
            z_target[i] = float(np.median(j[i, list(ANKLE_IDS), axis][cand]))
    return usable, z_target, speed


def solve_smooth_shift(n, usable, desired, lam=SMOOTH_LAMBDA,
                       max_shift=MAX_SHIFT, ground_level=GROUND_Z):
    """加权最小二乘：着地帧贴近 (GROUND_Z - z_foot)，其余帧靠二阶平滑插值。

      min  sum_i w_i (t_i - d_i)^2 + lam * sum_i (t_{i+1}-2t_i+t_{i-1})^2
    闭式解，用 numpy 解一个 (N,N) 稠密线性系统（N 通常 ≤ 几百，够快）。
    """
    w = np.zeros(n)
    d = np.zeros(n)
    w[usable] = 1.0
    d[usable] = np.clip(ground_level - desired[usable], -max_shift, max_shift)
    w[~usable] = 1e-4          # 不硬拉，但给一点回归 0 的弱约束，保证满秩

    A = np.diag(w + 1e-6)
    b = w * d
    # 二阶差分算子 D，惩罚 D @ t
    D = np.zeros((max(0, n - 2), n))
    for i in range(n - 2):
        D[i, i] = 1.0
        D[i, i + 1] = -2.0
        D[i, i + 2] = 1.0
    if D.size:
        A += lam * (D.T @ D)
    t = np.linalg.solve(A, b)
    return np.clip(t, -max_shift, max_shift)


def ground_correct(joints_table, conf=None, visible=None, axis=2,
                   ground_level=None):
    """只动整体平移（默认 z 方向），返回 (修正后 joints, info dict)。

    axis：竖直轴。世界系（球台面 z=0）用 2；GVHMR 的 joints_cam 是相机系，
          竖直是 y（图像向下为正），要传 axis=1。
    ground_level：目标地面高度。给 None 时：
          - axis==2 用 GROUND_Z（世界系常量）
          - 其它轴用「着地帧脚踝高度的中位数」自参考，
            这样只消除上下漂移、不擅自抬高或压低整个人。
    """
    j = np.asarray(joints_table, dtype=np.float64).copy()
    usable, z_target, speed = pick_ground_frames(j, conf, visible, axis=axis)
    if ground_level is None:
        if axis == 2:
            ground_level = GROUND_Z
        else:
            vals = z_target[np.isfinite(z_target)]
            if vals.size == 0:
                return j, {"status": "SKIPPED_NO_GROUND", "frames": int(j.shape[0])}
            ground_level = float(np.median(vals))
    info = {
        "frames": int(j.shape[0]),
        "ground_frames": int(usable.sum()),
        "ground_frame_ratio": round(float(usable.mean()), 4),
        "ground_z": round(float(ground_level), 4),
        "axis": int(axis),
        "conf_min": CONF_MIN,
        "foot_speed_max": FOOT_SPEED_MAX,
        "smooth_lambda": SMOOTH_LAMBDA,
    }
    if usable.sum() < 2:
        info["status"] = "SKIPPED_TOO_FEW_GROUND_FRAMES"
        info["note"] = "画面内可用脚帧不足 2 帧，按规矩不施加约束"
        return j, info

    shift = solve_smooth_shift(j.shape[0], usable, z_target, ground_level=ground_level)
    j[:, :, axis] += shift[:, None]

    after = np.full(j.shape[0], np.nan)
    for i in range(j.shape[0]):
        c = ((conf[i, list(ANKLE_IDS)] > CONF_MIN) if conf is not None
             else np.ones(2, dtype=bool))
        v = (visible[i, list(ANKLE_IDS)] if visible is not None
             else np.ones(2, dtype=bool))
        mask = c & v
        if mask.any():
            after[i] = float(np.median(j[i, list(ANKLE_IDS), axis][mask]))
    m = usable & np.isfinite(after)
    # 自参考模式下「相对中位数的偏差」恒为 0，改成记录着地帧高度的离散度，
    # 否则这一栏永远是 0，看不出约束前后到底差多少
    info["before_foot_spread_cm"] = (
        round(float(np.std(z_target[usable]) * 100), 2) if usable.any() else None)
    info["before_foot_z_median_cm"] = (
        round(float(np.median(z_target[usable] - ground_level) * 100), 2)
        if usable.any() else None)
    info["after_foot_error_cm"] = (
        round(float(np.median(np.abs(after[m] - ground_level)) * 100), 2)
        if m.any() else None)
    info["after_foot_spread_cm"] = (
        round(float(np.std(after[m]) * 100), 2) if m.any() else None)
    info["max_shift_cm"] = round(float(np.max(np.abs(shift)) * 100), 2)
    info["status"] = "APPLIED" if m.any() else "NO_MEASURABLE_FRAMES"
    return j, info


def self_test():
    """合成数据自检：整段人被抬高 12 cm、带缓慢漂移，看能否压回 -0.76。"""
    n = 120
    j = np.zeros((n, 17, 3))
    # 横向位置逐帧固定：真实"脚着地"的人脚踝 xy 不应逐帧乱跳。
    # 早先版本给每帧随机 x，脚踝帧间位移 0.28m 全被判成"在动"，
    # 是合成数据自己不合格，不是约束逻辑的问题。
    j[:, :, 0] = np.linspace(-0.15, 0.15, 17)[None, :]
    j[:, :, 1] = 0.0
    j[:, :, 2] = 0.0
    j[:, list(ANKLE_IDS), 2] = GROUND_Z
    drift = 0.12 + 0.03 * np.sin(np.linspace(0, 3.0, n))
    j[:, :, 2] += drift[:, None]
    # 前 90 帧双脚在画面内且慢，后 30 帧脚在画面外（不许拿来压地面）
    conf = np.full((n, 17), 0.9)
    visible = np.ones((n, 17), dtype=bool)
    visible[90:, list(ANKLE_IDS)] = False
    conf[90:, list(ANKLE_IDS)] = 0.1
    out, info = ground_correct(j, conf, visible)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    assert info["status"] == "APPLIED", info
    assert info["ground_frames"] == 90, "画面外的腿被误用了"
    assert info["after_foot_error_cm"] is not None
    assert info["after_foot_error_cm"] <= 2.0, info
    print("GROUND_SELFTEST_OK 着地帧脚底误差 %.2f cm（<=2cm，约束生效；非准度证明）"
          % info["after_foot_error_cm"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        ap.error("请指定 --self-test；正式调用请从 hum32_gvhmr_run.py import ground_correct")
