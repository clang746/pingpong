# -*- coding: utf-8 -*-
"""T3Set 有真值考试：手部整手朝向 vs 拍柄 IMU（不需要外参的两个量）。

  1. 角速度大小 |ω|（°/s）：手 R(t) 相邻帧差分 vs IMU 陀螺（同刻插值）
  2. 0.5 s 相对转角：angle(R(t+0.5s), R(t))，常量坐标系偏移自动抵消

比较三个版本：原始 HaMeR 逐帧 / 只平滑（对 raw_R0 做滑动平均）/ hand43（Viterbi 跟踪）。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def sec(s):
    if " " in s:
        s = s.split(" ")[-1]
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def read_imu(round_dir):
    t, g = [], []
    with open(os.path.join(round_dir, "sensor", "raw_sensor.txt"), encoding="utf-8", errors="replace") as f:
        f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 20:
                continue
            try:
                t.append(sec(p[0])); g.append([float(p[6]), float(p[7]), float(p[8])])
            except ValueError:
                continue
    t = np.asarray(t); g = np.asarray(g)
    d = np.diff(t)
    for i in np.where(d < -1)[0]:
        t[i + 1:] += 86400.0
    return t, g


def ang(A, B):
    c = np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def smooth_R(R, k=5):
    """对旋转序列做简单滑动平均（用矩阵平均后正交化），当"只平滑"基线。"""
    out = R.copy()
    T = len(R)
    for i in range(T):
        lo, hi = max(0, i - k // 2), min(T, i + k // 2 + 1)
        blk = R[lo:hi]
        if not np.isfinite(blk).all():
            continue
        M = blk.mean(0)
        u, _, vt = np.linalg.svd(M)
        out[i] = u @ vt
    return out


def metrics(frames, R, fps, imu_t, imu_w):
    """返回 |ω| 序列、相关、0.5s 转角中位。frames 升序、R 对应。"""
    good = np.isfinite(R).all(axis=(1, 2))
    f = frames[good]; Rn = R[good]
    # |ω|：只在相邻帧之间算
    w_t, w_v = [], []
    for i in range(len(f) - 1):
        if f[i + 1] == f[i] + 1:
            w_t.append(f[i] / fps)
            w_v.append(ang(Rn[i], Rn[i + 1]) * fps)
    w_t = np.asarray(w_t); w_v = np.asarray(w_v)
    if len(w_t) < 5:
        return None
    # IMU 同刻插值
    tv = imu_t
    iw = np.interp(w_t, tv, imu_w)
    corr = float(np.corrcoef(w_v, iw)[0, 1])
    # 0.5s 相对转角
    need = int(round(0.5 * fps))
    idx = {int(x): i for i, x in enumerate(f)}
    rel_h, rel_i = [], []
    for i, fr in enumerate(f):
        j = idx.get(int(fr) + need)
        if j is None:
            continue
        rel_h.append(ang(Rn[i], Rn[j]))
        t_anchor = fr / fps
        k = np.searchsorted(tv, t_anchor)
        m = np.searchsorted(tv, t_anchor + 0.5)
        if m - k > 2:
            rel_i.append(float(np.trapezoid(imu_w[k:m], tv[k:m])))
    return dict(peak_h=float(np.max(w_v)), peak_i=float(np.max(iw)), corr=corr,
                rel_h=float(np.median(rel_h)) if rel_h else np.nan,
                rel_i=float(np.median(rel_i)) if rel_i else np.nan,
                n=len(w_v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t3s", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache = {}
    rows = []
    for p in sorted(glob.glob(os.path.join(a.pred, "*.npz"))):
        seg = os.path.basename(p)[:-4]
        if seg.endswith("_s03"):
            continue                                # 手别搞错的那拍（已用 s03r 替代）
        rnd = seg.rsplit("_s", 1)[0]
        si = int(seg.rsplit("_s", 1)[1].rstrip("r"))
        if rnd not in cache:
            rdir = os.path.join(a.t3s, "rounds", rnd)
            aj = json.load(open(os.path.join(rdir, "sensor", "aligned.json"), encoding="utf-8"))
            t0v = sec(aj[0]["start_time_video"])
            ti, gi = read_imu(rdir)
            cache[rnd] = (ti - t0v, np.linalg.norm(gi, axis=1))
        tv, iw = cache[rnd]
        d = np.load(p, allow_pickle=True)
        fps = float(d["fps"]) if "fps" in d.files else 60.0
        frames = np.asarray(d["frames"], int)
        st = np.asarray(d["state"])
        for tag, R in (("hand43", np.asarray(d["R0"], float)),
                       ("原始HaMeR", np.asarray(d["raw_R0"], float)),
                       ("只平滑", smooth_R(np.asarray(d["raw_R0"], float)))):
            m = metrics(frames, R, fps, tv, iw)
            if m is None:
                continue
            rows.append((seg, tag, m, st))
    hdr = ("| 段/击球 | 版本 | 峰值\\|ω\\| 手/IMU (°/s) | 峰值保留 | \\|ω\\| 相关 | "
           "0.5s 转角 手/IMU (°) | 有效帧 |")
    lines = [hdr, "|---|---|---|---|---|---|---|"]
    for seg, tag, m, st in rows:
        lines.append("| %s | %s | %.0f / %.0f | %.2f | %.2f | %.1f / %.1f | %d |" % (
            seg, tag, m["peak_h"], m["peak_i"], m["peak_h"] / max(m["peak_i"], 1e-6),
            m["corr"], m["rel_h"], m["rel_i"], m["n"]))
    # 汇总
    lines.append("")
    lines.append("**汇总（%d 拍）**" % len({r[0] for r in rows}))
    for tag in ("hand43", "原始HaMeR", "只平滑"):
        v = [r[2] for r in rows if r[1] == tag]
        if not v:
            continue
        lines.append("- %-8s 峰值|ω| 保留 中位 %.2f；相关 中位 %.2f；0.5s 转角 手/IMU 中位 %.2f" % (
            tag,
            np.median([x["peak_h"] / max(x["peak_i"], 1e-6) for x in v]),
            np.median([x["corr"] for x in v]),
            np.median([x["rel_h"] / max(x["rel_i"], 1e-6) for x in v])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[-6:]))


if __name__ == "__main__":
    main()
