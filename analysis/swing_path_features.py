#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
挥拍**轨迹形状**特征 —— 补上现有特征集最大的窟窿。

诊断结论(diagnose_bottleneck.py,2026-08-29):
    训练集自测 99.7%,跨视频只有 58.2%,学习曲线从 30 段视频起就压平了。
    → 瓶颈**不是标注量**,是特征。再标 39 段同类视频也提不上去。

窟窿在哪:
    现有 15 个特征全是"关节角度在 ±0.5s 窗口内的统计量"(均值/极值/幅度)。
    可是正手攻球与正手弧圈的差别在**球拍怎么走**——攻球向前压、弧圈向上摩擦。
    手臂可以摆出几乎一样的角度序列,而拍走的路完全不同。
    角度统计量物理上就看不见这个区别,所以两类必然互相混淆(实测召回 5%~42%)。

本模块做的事:
    从手腕坐标轨迹里提取**方向与形状**特征,并做两级归一化让它尽量抗机位:
      ① 位置减去肩部坐标 → 消掉人在画面里的位置
      ② 距离除以躯干长度(肩到髋) → 消掉机位远近/人的高矮
    余下的量是"相对身体的挥拍路径长什么样",这才是技术的签名。

依赖: 角度CSV里要有 wrist_x/wrist_y/shoulder_x/shoulder_y/hip_x/hip_y
      (batch_reference 2026-08-29 起输出;更早跑的视频需要 --force 重跑)。

用法:
    python swing_path_features.py <角度CSV>     # 打印该视频每拍的轨迹特征
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_to_reference import (read_angle_csv, find_contacts,  # noqa: E402
                                  infer_fps, load_ball_hits)

PATH_FEATURE_NAMES = [
    "path_rise",        # 触球前后手腕净上升(躯干长为单位,正=向上)
    "path_forward",     # 净前进(正=向击球方向)
    "path_updown_ratio",  # 上升 / 水平位移 —— 弧圈应明显大于攻球
    "path_angle_deg",   # 触球瞬间的运动方向角(0=水平,+90=竖直向上)
    "path_len",         # 轨迹总长(躯干长为单位)= 动作大小
    "path_straightness",  # 直线距离/轨迹长,1=笔直,小=绕圈
    "path_height_at_contact",  # 触球时手腕相对肩的高度
    "path_range_y",     # 竖直活动范围
    "path_range_x",     # 水平活动范围
    "path_backswing_rise",  # 引拍段的高度变化(负=先下沉再上提,弧圈典型)
]
HALF_WIN_S = 0.5
REQUIRED = ("wrist_x", "wrist_y", "shoulder_x", "shoulder_y", "hip_x", "hip_y")


def has_path_columns(cols):
    return all(k in cols for k in REQUIRED)


def _interp(x):
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if ok.sum() < 3:
        return None
    return np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])


def extract_path(angles_csv, ball_csv=None, ball_tol_s=0.3):
    """→ (P[n_strokes, n_path_features], contact_times, fps)。

    列不全(老CSV)时返回全 NaN 的矩阵,调用方据此决定是否启用轨迹特征。
    """
    cols = read_angle_csv(angles_csv)
    fps = infer_fps(cols)
    contacts = find_contacts(cols["wrist_speed_px_s"], fps)
    if ball_csv and os.path.exists(ball_csv):
        hits = load_ball_hits(ball_csv)
        if hits is not None and len(hits):
            contacts = [c for c in contacts
                        if np.min(np.abs(hits - c / fps)) <= ball_tol_s]
    times = np.array([c / fps for c in contacts])
    if not has_path_columns(cols):
        return (np.full((len(contacts), len(PATH_FEATURE_NAMES)), np.nan),
                times, fps)

    wx, wy = _interp(cols["wrist_x"]), _interp(cols["wrist_y"])
    sx, sy = _interp(cols["shoulder_x"]), _interp(cols["shoulder_y"])
    hx, hy = _interp(cols["hip_x"]), _interp(cols["hip_y"])
    if any(v is None for v in (wx, wy, sx, sy, hx, hy)):
        return (np.full((len(contacts), len(PATH_FEATURE_NAMES)), np.nan),
                times, fps)

    # 躯干长度当尺子: 机位远近、人高矮都被它消掉
    torso = np.hypot(sx - hx, sy - hy)
    torso = np.where(torso < 1e-3, np.nan, torso)
    scale = float(np.nanmedian(torso))
    if not np.isfinite(scale) or scale <= 0:
        return (np.full((len(contacts), len(PATH_FEATURE_NAMES)), np.nan),
                times, fps)

    # 相对肩部、以躯干长为单位。y 轴翻号 → 正数表示"向上"(图像 y 向下增长)
    rx = (wx - sx) / scale
    ry = -(wy - sy) / scale

    hw = max(3, int(HALF_WIN_S * fps))
    n = len(rx)
    out = []
    for c in contacts:
        a, b = max(0, c - hw), min(n, c + hw + 1)
        if b - a < 6:
            out.append([np.nan] * len(PATH_FEATURE_NAMES))
            continue
        px, py = rx[a:b], ry[a:b]
        ci = c - a                       # 触球点在窗口内的下标
        # 前挥段 = 触球前后各一小段;引拍段 = 窗口起点到触球前
        f0, f1 = max(0, ci - hw // 2), min(len(px) - 1, ci + hw // 2)
        rise = float(py[f1] - py[f0])
        fwd = float(px[f1] - px[f0])
        # 触球瞬间方向: 用触球前后各 2 帧的位移
        d0, d1 = max(0, ci - 2), min(len(px) - 1, ci + 2)
        dx, dy = float(px[d1] - px[d0]), float(py[d1] - py[d0])
        ang = float(np.degrees(np.arctan2(dy, abs(dx)))) if (dx or dy) else np.nan
        seg = np.hypot(np.diff(px), np.diff(py))
        plen = float(seg.sum())
        chord = float(np.hypot(px[-1] - px[0], py[-1] - py[0]))
        out.append([
            rise,
            fwd,
            float(rise / abs(fwd)) if abs(fwd) > 1e-3 else np.nan,
            ang,
            plen,
            float(chord / plen) if plen > 1e-6 else np.nan,
            float(py[ci]),
            float(np.nanmax(py) - np.nanmin(py)),
            float(np.nanmax(px) - np.nanmin(px)),
            float(py[ci] - py[0]),
        ])
    return np.array(out, dtype=float), times, fps


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if len(sys.argv) < 2:
        sys.exit("用法: python swing_path_features.py <角度CSV> [球CSV]")
    csv_path = sys.argv[1]
    ball = sys.argv[2] if len(sys.argv) > 2 else None
    cols = read_angle_csv(csv_path)
    if not has_path_columns(cols):
        sys.exit("[跳过] 这个角度CSV没有轨迹坐标列(是 2026-08-29 之前跑的)。\n"
                 "       用 batch_reference.py --force 重跑该视频即可。")
    P, times, fps = extract_path(csv_path, ball)
    print(f"{os.path.basename(csv_path)}  {len(P)} 拍  fps={fps:.0f}")
    print(f"{'时间':>7}" + "".join(f"{n.replace('path_',''):>13}"
                                   for n in PATH_FEATURE_NAMES))
    for t, row in zip(times, P):
        print(f"{t:>7.1f}" + "".join(
            f"{v:>13.2f}" if np.isfinite(v) else f"{'—':>13}" for v in row))


if __name__ == "__main__":
    main()
