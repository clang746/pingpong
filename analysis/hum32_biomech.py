#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""发力感能不能量化？——从现有 3D 关节算生物力学指标（A 档第 1、2 项）

只做四件事，全部只用 joints_cam + fps，不依赖任何新模型：

1. 质心（COM）轨迹、速度、加速度。用 Winter 人体测量学的质量分配，
   17 个 COCO 点各代表一个体段，权重和为 1。
2. 动力链时序：髋线 → 肩线 → 上臂 → 前臂 的角速度峰值时刻。
   正常击球应「近端先、远端后」，依次延迟约 30–50 ms。
   如果顺序乱、或全挤在同一帧，就是「没有力的传导」。
3. 逐脚接触：脚踝速度小且贴近地面 → 着地帧；统计着地占比、
   着地期间的滑移量（打滑 = 脚在地上却还在动）。
4. 手腕速度峰值（拍头速度的代理，给 033/球拍接口用）。

约定：输入是相机系，x 右 / y 下 / z 前；因此**竖直方向是 y，取负为高度**。
角度都换算成「水平面内绕竖直轴的转角」（乒乓球转体主要在这个平面）。

用法：
  python analysis/hum32_biomech.py --npz <a.npz> [<b.npz> ...]
  python analysis/hum32_biomech.py --npz-dir E:/pingpong_data/_wb_032/npz --csv out.csv
  python analysis/hum32_biomech.py --self-test
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

# COCO17 顺序：0 鼻 1/2 眼 3/4 耳 5/6 肩 7/8 肘 9/10 腕 11/12 髋 13/14 膝 15/16 踝
L_SH, R_SH = 5, 6
L_EL, R_EL = 7, 8
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12
L_KN, R_KN = 13, 14
L_AN, R_AN = 15, 16

# Winter 体段质量分数（左右各一），加起来 = 1
SEGMENTS = [
    ("头颈", 0.081, [(0, 0.5), (5, 0.25), (6, 0.25)]),
    ("上躯干", 0.250, [(5, 0.5), (6, 0.5)]),
    ("下躯干", 0.247, [(11, 0.5), (12, 0.5)]),
    ("左上臂", 0.028, [(5, 0.5), (7, 0.5)]),
    ("右上臂", 0.028, [(6, 0.5), (8, 0.5)]),
    ("左前臂手", 0.022, [(7, 0.5), (9, 0.5)]),
    ("右前臂手", 0.022, [(8, 0.5), (10, 0.5)]),
    ("左大腿", 0.100, [(11, 0.5), (13, 0.5)]),
    ("右大腿", 0.100, [(12, 0.5), (14, 0.5)]),
    ("左小腿", 0.0465, [(13, 0.5), (15, 0.5)]),
    ("右小腿", 0.0465, [(14, 0.5), (16, 0.5)]),
    ("左足", 0.0145, [(15, 1.0)]),
    ("右足", 0.0145, [(16, 1.0)]),
]


def com(joints):
    """(N,17,3) → (N,3) 质心。"""
    out = np.zeros((joints.shape[0], 3))
    for _, w, pts in SEGMENTS:
        p = np.zeros((joints.shape[0], 3))
        for idx, frac in pts:
            p += joints[:, idx, :] * frac
        out += w * p
    return out


def _speed(x, fps):
    """中心差分速度（首末用单边）。x: (N,3)"""
    v = np.zeros_like(x)
    if len(x) < 2:
        return v
    v[1:-1] = (x[2:] - x[:-2]) * fps / 2.0
    v[0] = (x[1] - x[0]) * fps
    v[-1] = (x[-1] - x[-2]) * fps
    return v


def _horiz_angle(p, q):
    """两点连线在水平面（x-z）内的角度，已解卷绕。"""
    a = np.unwrap(np.arctan2(q[:, 2] - p[:, 2], q[:, 0] - p[:, 0]))
    return a


def _omega(angle, fps):
    """角度序列 → 角速度 rad/s（中心差分）。"""
    w = np.zeros_like(angle)
    if len(angle) < 2:
        return w
    w[1:-1] = (angle[2:] - angle[:-2]) * fps / 2.0
    w[0] = (angle[1] - angle[0]) * fps
    w[-1] = (angle[-1] - angle[-2]) * fps
    return w


def _smooth(x, k=5):
    """滑动均值，压掉单帧噪声（30fps 下 k=5 ≈ 0.17 s）。"""
    if k <= 1 or len(x) < k:
        return x
    ker = np.ones(k) / k
    return np.convolve(x, ker, mode="same")


def _ang_speed_3d(p, q, fps):
    """两个点连线的三维方向角速度（rad/s）：相邻帧方向夹角 × fps。"""
    d = q - p
    n = np.linalg.norm(d, axis=1, keepdims=True)
    d = d / np.where(n > 1e-9, n, 1e-9)
    ang = np.zeros(len(d))
    if len(d) > 1:
        c = np.clip((d[1:] * d[:-1]).sum(1), -1.0, 1.0)
        ang[1:] = np.arccos(c)
    return ang * fps


def contact(joints, fps, height_thr=0.10, speed_thr=0.35):
    """逐脚接触统计。返回 {脚: {duty, height_cm, slip_cm}}。

    height_cm 是这只脚相对「全局地面」的中位高度——**这才是判断"哪只脚一直飘"的量**。
    地面取两踝高度的 5% 分位（相机系 y 向下，越小越高，所以 5% 分位≈最高点附近？
    不对：y 向下为正，脚越低 y 越大，所以地面应取 **95% 分位**）。
    """
    ank = joints[:, [L_AN, R_AN], :]
    y = ank[..., 1]
    ground = float(np.percentile(y, 95))          # y 向下：95% 分位 = 最低处
    sp = np.linalg.norm(_speed(ank.reshape(-1, 3), fps).reshape(-1, 2, 3), axis=2)
    out = {}
    for k, name in enumerate(("左", "右")):
        above = (ground - y[:, k]) * 100.0        # 高于地面多少 cm
        near = above < height_thr * 100.0
        m = near & (sp[:, k] < speed_thr)
        if m.sum() >= 3:
            d = np.linalg.norm(np.diff(ank[:, k, [0, 2]], axis=0), axis=1)
            slip = float(np.median(d[m[1:]]) * 100) if m[1:].any() else None
        else:
            slip = None
        out[name] = {"duty": round(float(m.mean()), 3),
                     "height_cm": round(float(np.median(above)), 2),
                     "slip_cm": (round(slip, 2) if slip is not None else None)}
    return out, ground


def find_swings(wrist_speed, fps, thr=1.2, min_gap_s=0.4):
    """按手腕速度找挥拍事件（局部极大 + 最小间隔）。"""
    n = len(wrist_speed)
    gap = max(3, int(min_gap_s * fps))
    peaks = []
    for i in range(1, n - 1):
        if wrist_speed[i] >= wrist_speed[i - 1] and wrist_speed[i] >= wrist_speed[i + 1] \
                and wrist_speed[i] > thr:
            if not peaks or i - peaks[-1] >= gap:
                peaks.append(i)
            elif wrist_speed[i] > wrist_speed[peaks[-1]]:
                peaks[-1] = i
    return peaks


def analyse(path):
    d = np.load(path, allow_pickle=True)
    j = np.asarray(d["joints_cam"], dtype=np.float64)
    fps = float(d["fps"]) if "fps" in d.files else 30.0
    n = j.shape[0]

    c = com(j)
    v = _speed(c, fps)
    a = _speed(v, fps)
    com_speed = np.linalg.norm(v, axis=1)
    com_acc = np.linalg.norm(a, axis=1)

    # 物理上不可能的量级：人跑起来 COM 也就 5 m/s 上下，超 6 m/s 一定是位置跳变
    spikes = int((com_speed > 6.0).sum())

    # 各段角速度
    hip_a = np.abs(_smooth(_omega(_horiz_angle(j[:, L_HIP], j[:, R_HIP]), fps), 5))
    sh_a = np.abs(_smooth(_omega(_horiz_angle(j[:, L_SH], j[:, R_SH]), fps), 5))
    ua = np.abs(_smooth(0.5 * (_ang_speed_3d(j[:, L_SH], j[:, L_EL], fps) +
                               _ang_speed_3d(j[:, R_SH], j[:, R_EL], fps)), 5))
    fa = np.abs(_smooth(0.5 * (_ang_speed_3d(j[:, L_EL], j[:, L_WR], fps) +
                               _ang_speed_3d(j[:, R_EL], j[:, R_WR], fps)), 5))
    wr = j[:, [L_WR, R_WR], :]
    wr_sp = np.linalg.norm(_speed(wr.reshape(-1, 3), fps).reshape(-1, 2, 3), axis=2).max(axis=1)

    # 按挥拍分段：每拍在 [峰-0.4s, 峰+0.15s] 窗口内找各段角速度峰，
    # 整段取全局峰是错的——一段里好几拍，峰各在不同拍上。
    swings = find_swings(wr_sp, fps)
    back = int(0.40 * fps)
    fwd = int(0.15 * fps)
    delays = {"髋": [], "肩": [], "上臂": [], "前臂": []}
    mono = 0
    for p in swings:
        lo, hi = max(0, p - back), min(n, p + fwd + 1)
        seg = {}
        for k, sig in (("髋", hip_a), ("肩", sh_a), ("上臂", ua), ("前臂", fa)):
            seg[k] = lo + int(np.argmax(sig[lo:hi]))
        base = seg["髋"]
        for k in delays:
            delays[k].append((seg[k] - base) * 1000.0 / fps)
        order = [seg[k] for k in ("髋", "肩", "上臂", "前臂")]
        if all(order[i] <= order[i + 1] + 1 for i in range(3)):
            mono += 1

    def med(xs):
        return round(float(np.median(xs)), 0) if xs else None

    con, ground = contact(j, fps)

    return {
        "file": os.path.basename(path),
        "frames": int(n),
        "fps": fps,
        "com_speed_p95": round(float(np.percentile(com_speed, 95)), 2),
        "com_speed_max": round(float(com_speed.max()), 2),
        "com_acc_p95": round(float(np.percentile(com_acc, 95)), 2),
        "spike_frames": spikes,
        "swings": len(swings),
        "swing_monotonic_pct": (round(100.0 * mono / len(swings), 0) if swings else None),
        "chain_delay_ms": {k: med(v2) for k, v2 in delays.items()},
        "wrist_speed_p95_mps": round(float(np.percentile(wr_sp, 95)), 2),
        "contact": con,
        "ground_y": round(ground, 3),
    }


def self_test():
    ok = True
    # 造一个「近端先、远端后」的理想动作：髋 30 帧、肩 33、上臂 36、前臂 39 依次启动。
    # 用 logistic 阶跃而不是高斯包络——阶跃的角速度峰值就落在启动帧，峰值时刻可预期。
    n, fps = 120, 30
    j = np.zeros((n, 17, 3))
    t = np.arange(n, dtype=float)
    AMP = np.radians(55)

    def step(t0, k=1.5):
        return 1.0 / (1.0 + np.exp(-(t - t0) / k))

    def line(cx, cy, cz, ang, r, side=1.0):
        return np.stack([cx + side * r * np.cos(ang), np.full(n, cy),
                         cz + side * r * np.sin(ang)], axis=1)

    j[:, L_HIP] = line(0.0, 0.0, 4.0, AMP * step(30), 0.15, -1.0)
    j[:, R_HIP] = line(0.0, 0.0, 4.0, AMP * step(30), 0.15, +1.0)
    j[:, L_SH] = line(0.0, -0.6, 4.0, AMP * step(33), 0.20, -1.0)
    j[:, R_SH] = line(0.0, -0.6, 4.0, AMP * step(33), 0.20, +1.0)
    ua = AMP * step(36)
    fa = AMP * step(39)
    for base, (sh, el, wr) in ((-np.pi / 2, (L_SH, L_EL, L_WR)),
                               (np.pi / 2, (R_SH, R_EL, R_WR))):
        s0 = j[:, sh, :]
        a1 = base + ua
        j[:, el] = np.stack([s0[:, 0] + 0.40 * np.cos(a1), s0[:, 1] + 0.05,
                             s0[:, 2] + 0.40 * np.sin(a1)], axis=1)
        a2 = base + fa
        j[:, wr] = np.stack([j[:, el, 0] + 0.50 * np.cos(a2), j[:, el, 1] + 0.02,
                             j[:, el, 2] + 0.50 * np.sin(a2)], axis=1)
    for hp, kn, an in ((L_HIP, L_KN, L_AN), (R_HIP, R_KN, R_AN)):
        j[:, kn, 0] = j[:, hp, 0] * 1.1; j[:, kn, 1] = 0.35
        j[:, an, 0] = j[:, hp, 0] * 1.2; j[:, an, 1] = 0.95; j[:, an, 2] = j[:, hp, 2]

    c = com(j)
    print("  1) 质量分数合计 = %.4f（应 1.0000）" % sum(w for _, w, _ in SEGMENTS))
    ok &= abs(sum(w for _, w, _ in SEGMENTS) - 1.0) < 1e-9
    print("  2) 质心形状 = %s，位移量级 = %.3f m" % (c.shape, np.linalg.norm(c - c[0], axis=1).max()))
    ok &= c.shape == (n, 3)

    hip_w = _omega(_horiz_angle(j[:, L_HIP], j[:, R_HIP]), fps)
    print("  3) 髋线角速度峰值 %.2f rad/s（应 > 0）" % np.abs(hip_w).max())
    ok &= np.abs(hip_w).max() > 0.1

    con, gy = contact(j, fps)
    print("  4) 着地占比 左 %.2f / 右 %.2f（站着不动应接近 1.0），脚高 左 %.1f / 右 %.1f cm" % (
        con["左"]["duty"], con["右"]["duty"], con["左"]["height_cm"], con["右"]["height_cm"]))
    ok &= con["左"]["duty"] > 0.8 and con["右"]["duty"] > 0.8

    r = analyse_from_arrays(j, fps, "synthetic")
    print("  5) 挥拍数 %d，动力链成立比例 %s%%，延迟 %s（造的应 100%%、依次变晚）" % (
        r["swings"], r["swing_monotonic_pct"], r["chain_delay_ms"]))
    ok &= r["swings"] >= 1 and (r["swing_monotonic_pct"] or 0) == 100

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def analyse_from_arrays(j, fps, name):
    """analyse() 的内核抽出，供自检用（不落盘）。"""
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "_bio_%s.npz" % name)
    np.savez(tmp, joints_cam=j, frames=np.arange(len(j)), fps=fps)
    try:
        return analyse(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="*", default=[])
    ap.add_argument("--npz-dir", default="")
    ap.add_argument("--pattern", default="v1_hum32_*.npz")
    ap.add_argument("--csv", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        return self_test()

    files = list(a.npz)
    if not files and a.npz_dir:
        files = sorted(glob.glob(os.path.join(a.npz_dir, a.pattern)))
    files = [f for f in files if os.path.exists(f) and "_wrist" not in f]
    if not files:
        print("没找到 npz")
        return 1

    rows = []
    for f in files:
        try:
            rows.append(analyse(f))
        except Exception as e:
            print("失败 %s：%s" % (os.path.basename(f), e))

    print("%-18s %5s %3s %6s %6s %5s %6s  %-14s %8s %8s %8s" % (
        "片段", "帧", "拍", "COMp95", "尖峰", "顺序%", "腕速", "延迟 髋/肩/上臂/前臂 ms",
        "左脚高", "右脚高", "脚滑移"))
    for r in rows:
        dl = r["chain_delay_ms"]
        print("%-18s %5d %3d %6.2f %6d %5s %6.2f  %-14s %8.1f %8.1f %8s" % (
            r["file"].replace("v1_hum32_", "").replace(".npz", "")[:18],
            r["frames"], r["swings"], r["com_speed_p95"], r["spike_frames"],
            ("%d" % r["swing_monotonic_pct"]) if r["swing_monotonic_pct"] is not None else "—",
            r["wrist_speed_p95_mps"],
            "/".join("—" if dl[k] is None else "%.0f" % dl[k]
                     for k in ("髋", "肩", "上臂", "前臂")),
            r["contact"]["左"]["height_cm"], r["contact"]["右"]["height_cm"],
            "%.1f/%.1f" % (r["contact"]["左"]["slip_cm"] or -1,
                           r["contact"]["右"]["slip_cm"] or -1)))
    print("\n说明：COMp95=质心速度 95 分位(m/s)；尖峰=COM 速度>6 m/s 的帧数（位置跳变）；"
          "顺序%=挥拍中动力链近端→远端成立的比例；")
    print("      脚高=该脚相对地面（两踝 95 分位）的中位高度 cm——**正数大 = 一直飘**；"
          "脚滑移=着地期水平位移中位 cm。")

    if a.csv:
        import csv as _csv
        cols = ["file", "frames", "fps", "swings", "swing_monotonic_pct",
                "com_speed_p95", "com_speed_max", "com_acc_p95", "spike_frames",
                "wrist_speed_p95_mps", "ground_y"]
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = _csv.writer(fh)
            w.writerow(cols + ["延迟_髋_ms", "延迟_肩_ms", "延迟_上臂_ms", "延迟_前臂_ms",
                               "着地_左", "着地_右", "脚高_左_cm", "脚高_右_cm",
                               "滑移_左_cm", "滑移_右_cm"])
            for r in rows:
                w.writerow([r.get(c) for c in cols] +
                           [r["chain_delay_ms"][k] for k in ("髋", "肩", "上臂", "前臂")] +
                           [r["contact"]["左"]["duty"], r["contact"]["右"]["duty"],
                            r["contact"]["左"]["height_cm"], r["contact"]["右"]["height_cm"],
                            r["contact"]["左"]["slip_cm"], r["contact"]["右"]["slip_cm"]])
        print("写出 %s" % a.csv)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=1)
        print("写出 %s" % a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
