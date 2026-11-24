#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双路触球时刻印证:姿态(腕速峰值) × 球轨迹(vx反转) 交叉验证。

意义(方案 Tier 2 修订):
    我们承诺"用视频代替 IMU 定位触球时刻"。现在同一段视频有两个独立信号:
      A. 姿态分析的腕速峰值(挥拍最快的瞬间≈触球)
      B. 球轨迹的 vx 反转(球被打回去的瞬间=触球,物理定义上更"真")
    两者对齐率 = 触球定位的可信度度量。对得上 → 两个都可信;
    对不上 → 至少一个有系统性偏差,需要排查。

注意:
    - 对打视频里球的 vx 反转来自**两个人**的击打;姿态只跟踪画面主角(一人)。
      因此预期约一半的球事件能匹配到主角腕速峰。
    - 匹配容差默认 ±0.25s(30fps 下 ±7 帧)。

用法:
    python fuse_contact_events.py --angles 角度.csv --ball 球轨迹.csv [--tol 0.25]
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ball_tracker import detect_events  # noqa: E402
from compare_to_reference import read_angle_csv, find_contacts, infer_fps  # noqa: E402


def read_ball_csv(path):
    frames, xs, ys = [], [], []
    fps = 30.0
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = max(int(r["frame"]) for r in rows) + 1
    track = np.full((n, 2), np.nan)
    for r in rows:
        i = int(r["frame"])
        if r["x_px"]:
            track[i] = [float(r["x_px"]), float(r["y_px"])]
        if i > 0 and r["time_s"]:
            pass
    # fps 从 time_s 推
    ts = [float(r["time_s"]) for r in rows if r["time_s"]]
    if len(ts) > 1:
        dt = np.median(np.diff(ts))
        if dt > 0:
            fps = 1.0 / dt
    return track, fps


def main():
    ap = argparse.ArgumentParser(description="双路触球印证")
    ap.add_argument("--angles", required=True, help="姿态角度CSV")
    ap.add_argument("--ball", required=True, help="球轨迹CSV")
    ap.add_argument("--tol", type=float, default=0.25, help="匹配容差(秒)")
    args = ap.parse_args()

    # A 路: 腕速峰值
    ang = read_angle_csv(args.angles)
    fps_a = infer_fps(ang)
    pose_peaks = find_contacts(ang["wrist_speed_px_s"], fps_a)
    pose_times = np.array([p / fps_a for p in pose_peaks])

    # B 路: 球 vx 反转
    track, fps_b = read_ball_csv(args.ball)
    events = detect_events(track, fps_b)
    hit_times = np.array([e["frame"] / fps_b for e in events if "vx" in e["type"]])
    bounce_times = [e["frame"] / fps_b for e in events if "vy" in e["type"]]

    print("=" * 62)
    print("双路触球时刻印证(姿态腕速峰 × 球vx反转)")
    print("=" * 62)
    print(f"姿态检出挥拍(主角): {len(pose_times)} 次")
    print(f"球轨迹检出击打(双方): {len(hit_times)} 次, 弹跳 {len(bounce_times)} 次")
    if len(pose_times) == 0 or len(hit_times) == 0:
        sys.exit("[错误] 至少一路没有事件,无法印证。")

    # 每个姿态峰找最近的球击打事件
    matched, offsets = 0, []
    for t in pose_times:
        d = np.abs(hit_times - t)
        if d.min() <= args.tol:
            matched += 1
            offsets.append(float(hit_times[np.argmin(d)] - t))
    rate = matched / len(pose_times)
    print(f"\n主角挥拍中,±{args.tol}s 内能对上球击打事件的: "
          f"{matched}/{len(pose_times)} ({rate*100:.0f}%)")
    if offsets:
        print(f"匹配对的时间差: 中位 {np.median(offsets)*1000:+.0f}ms, "
              f"平均 {np.mean(offsets)*1000:+.0f}ms "
              f"(正=球事件晚于腕速峰)")
    print("-" * 62)
    if rate >= 0.6:
        print("✅ 两路独立信号显著吻合——视频定位触球时刻的路线成立。")
    elif rate >= 0.35:
        print("△ 部分吻合。可能原因: 球轨迹有缺口/腕速峰偶尔卡在引拍。可用两路")
        print("   信号互补(任一路检出即记触球),精度足够按拍切分动作。")
    else:
        print("❌ 吻合率低,两路至少一路有系统性问题,需要逐例排查。")


if __name__ == "__main__":
    main()
