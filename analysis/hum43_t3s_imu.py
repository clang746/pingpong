# -*- coding: utf-8 -*-
"""T3Set IMU 解析：raw_sensor.txt（100 Hz，WT901）→ t / gyro(°/s) / R(t)。

列（tab 分隔）：0 时间, 1 设备, 2 片上时间, 3-5 加速度(g), 6-8 角速度(°/s),
9-11 角度, 12-14 磁场, 15 温度, 16-19 四元数(q0,q1,q2,q3)。

用法：
  python analysis/hum43_t3s_imu.py --round <round 目录> --out imu.npz [--stroke 0] [--win 0.5]
"""
import argparse
import json
import os
import sys

import numpy as np


def parse_time(s):
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def quat_to_R(q):
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_angle(A, B):
    c = np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sp = os.path.join(a.round, "sensor", "raw_sensor.txt")
    t, gyro, quat = [], [], []
    with open(sp, encoding="utf-8", errors="replace") as f:
        header = f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 20:
                continue
            try:
                t.append(parse_time(p[0]))
                gyro.append([float(p[6]), float(p[7]), float(p[8])])
                quat.append([float(p[16]), float(p[17]), float(p[18]), float(p[19])])
            except ValueError:
                continue
    t = np.asarray(t); gyro = np.asarray(gyro); quat = np.asarray(quat)
    # 跨零点：差分出现负的大跳就补 24h
    dt = np.diff(t)
    for i in np.where(dt < -1)[0]:
        t[i + 1:] += 86400.0
    t = t - t[0]
    qn = np.linalg.norm(quat, axis=1)
    ok = qn > 0.1
    t, gyro, quat = t[ok], gyro[ok], quat[ok]
    qn = np.linalg.norm(quat, axis=1, keepdims=True)
    quat = quat / qn
    R = np.stack([quat_to_R(q) for q in quat])          # (N,3,3) 拍柄系→世界
    w = np.linalg.norm(gyro, axis=1)
    print("IMU %d 采样，时长 %.1fs，|ω| 中位 %.0f°/s，峰 %.0f°/s" % (
        len(t), t[-1] - t[0], np.median(w), np.max(w)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, t=t, gyro=gyro, R=R, w=w)
    # 0.5s 相对转角曲线
    for frac in (0.5,):
        idx = np.searchsorted(t, t + frac)
        idx = np.clip(idx, 0, len(t) - 1)
        ang = np.asarray([rot_angle(R[i], R[j]) for i, j in zip(range(len(t)), idx)])
        good = idx < len(t) - 1
        print("  %s 的 %.1fs 相对转角：中位 %.1f°，p90 %.1f°（n=%d）" % (
            "IMU", frac, np.median(ang[good]), np.percentile(ang[good], 90), good.sum()))


if __name__ == "__main__":
    main()
