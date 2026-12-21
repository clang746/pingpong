#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 腕角与发力链指标 v2（用户 11-10 07:10：audio_hits 不可用、球拍不碰、其余都做）。

重要口径（对齐数据管线的事实）：
- 朝向扶正把 3D 掌方向对齐到了前臂延伸——**3D 腕角被正则化，不再是发力信号**；
- 但扶正**刻意保留了 2D 投影方向**（那是真观测：前臂轴来自 H 拟合、掌方向与
  MediaPipe/HaMeR 的 2D 观测一致差 3-5°）。所以腕角的真观测量是
  **图像面内腕角 θ_2D(t)**：掌方向与前臂轴在相机像平面 (x,y) 上的夹角；
- 3D 前臂轴自身的转动是真观测（H 拟合），发力链用它；
- 手掌环节的可观测量是掌轴的 2D 角速度；
- 局限：前臂指向相机时（透视缩短）2D 腕角噪声大——CSV 如实标注。

audio_hits 不可用（用户明示），不做击球对齐；球拍是组员任务，不碰。

输出：H npz settings["W"]（页面画曲线）+ 腕角指标.csv。
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

import hum40_contact as C
from paths import DATA_ROOT

HANDS = DATA_ROOT + "/_wb_040/hands"
NPZ_DIR = DATA_ROOT + "/_wb_040/npz"
CSV_OUT = DATA_ROOT + "/_wb_040/腕角指标.csv"
FPS = 30.0
SMOOTH_AX = 5    # 轴线平滑（抗 H 高频抖动）
SMOOTH_V = 9     # 角速度平滑（峰值取前再平滑，防噪声尖峰）


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def axis_smooth(ax, win=SMOOTH_AX):
    N = len(ax)
    half = win // 2
    out = ax.copy()
    for t in range(N):
        lo, hi = max(0, t - half), min(N, t + half + 1)
        out[t] = unit(ax[lo:hi].mean(axis=0))
    return out


def axis_angvel(ax, fps=FPS):
    N = len(ax)
    w = np.zeros(N)
    for t in range(1, N):
        c = np.clip(np.dot(ax[t], ax[t - 1]), -1, 1)
        w[t] = np.degrees(np.arccos(c)) * fps
    if N > 1:
        w[0] = w[1]
    return w


def moving_avg(x, win=SMOOTH_V):
    N = len(x)
    half = win // 2
    out = x.copy()
    for t in range(N):
        lo, hi = max(0, t - half), min(N, t + half + 1)
        out[t] = x[lo:hi].mean()
    return out


def mid(a, b):
    return (a + b) * 0.5


def compute_segment(npz_path, hand_path):
    d = np.load(npz_path, allow_pickle=True)
    Xc = np.asarray(d["joints_cam"], np.float64)
    N = len(Xc)
    hd = np.load(hand_path, allow_pickle=True)
    hc = np.asarray(hd["hand3d_cam"], np.float64)

    # 图像面内腕角 θ_2D：掌方向 (x,y) 与 前臂外向轴 (x,y) 的夹角；两束都算
    bL = np.full(N, np.nan)
    bR = np.full(N, np.nan)
    for k in range(2):
        b = np.full(N, np.nan)
        for t in range(N):
            palm = hc[t, k, 9] - hc[t, k, 0]
            if not np.isfinite(palm).all():
                continue
            f = Xc[t, (C.L_WR, C.R_WR)[k]] - Xc[t, (C.L_EL, C.R_EL)[k]]  # 外向
            a, bv = palm[:2], f[:2]
            na, nb = np.linalg.norm(a), np.linalg.norm(bv)
            if na < 1e-6 or nb < 1e-6:
                continue
            b[t] = np.degrees(np.arccos(np.clip(np.dot(a, bv) / (na * nb), -1, 1)))
        m = np.isfinite(b)
        if m.sum() > 5:
            b = moving_avg(np.where(m, b, np.nanmean(b)))
        if k == 0:
            bL = b
        else:
            bR = b
    oL = np.abs(np.diff(bL, prepend=bL[0])) * FPS
    oR = np.abs(np.diff(bR, prepend=bR[0])) * FPS

    # 主导臂：2D 腕角速度峰更高者
    dom = 0 if np.nanmax(oL) >= np.nanmax(oR) else 1
    bend = bL if dom == 0 else bR
    om2d = oL if dom == 0 else oR
    om2d_s = moving_avg(np.where(np.isfinite(om2d), om2d, 0))

    # 3D 腕角（扶正后，供对照——如实标注已被正则化）
    b3 = np.full(N, np.nan)
    for t in range(N):
        palm = hc[t, dom, 9] - hc[t, dom, 0]
        if not np.isfinite(palm).all():
            continue
        f = Xc[t, (C.L_WR, C.R_WR)[dom]] - Xc[t, (C.L_EL, C.R_EL)[dom]]
        c = np.dot(unit(palm), unit(f))
        b3[t] = np.degrees(np.arccos(np.clip(c, -1, 1)))

    # 发力链：躯干/上臂/前臂 3D 轴角速度（真观测）+ 手掌 2D 角速度
    midhip = mid(Xc[:, C.L_HIP], Xc[:, C.R_HIP])
    midsh = mid(Xc[:, C.L_SH], Xc[:, C.R_SH])
    trunk = axis_smooth(np.stack([unit(midsh[t] - midhip[t]) for t in range(N)]))
    S, E, W_ = ((C.L_SH, C.L_EL, C.L_WR) if dom == 0 else (C.R_SH, C.R_EL, C.R_WR))
    up = axis_smooth(np.stack([unit(Xc[t, E] - Xc[t, S]) for t in range(N)]))
    fo = axis_smooth(np.stack([unit(Xc[t, W_] - Xc[t, E]) for t in range(N)]))
    chain_raw = {"躯干": axis_angvel(trunk), "上臂": axis_angvel(up),
                 "前臂": axis_angvel(fo), "手": om2d_s}
    chain = {}
    for name, series in chain_raw.items():
        sm = moving_avg(series)
        t_peak = int(np.argmax(sm))
        chain[name] = {"t": round(t_peak / FPS, 2), "frame": t_peak,
                       "peak": round(float(sm.max()), 1)}

    m = np.isfinite(bend)
    W = {
        "fps": FPS,
        "dom_arm": "左" if dom == 0 else "右",
        "bend2d": [round(float(v), 1) if np.isfinite(v) else None for v in bend],
        "omega2d": [round(float(v), 1) for v in om2d_s],
        "bend3d": [round(float(v), 1) if np.isfinite(v) else None for v in b3],
        "bend2d_peak": round(float(np.nanmax(bend)), 1),
        "bend2d_med": round(float(np.nanmedian(bend)), 1),
        "omega2d_peak": round(float(np.nanmax(om2d_s)), 1),
        "omega2d_t": round(float(np.argmax(om2d_s)) / FPS, 2),
        "bend3d_med": round(float(np.nanmedian(b3)), 1),
        "chain": chain,
        "note": ("θ_2D=图像面内腕角（真观测；前臂指向相机时透视缩短、噪声大）；"
                 "3D 朝向来自 ks2 自监督时序模型（6D 连续旋转 + 2D 重投影/时序平滑/"
                 "前臂与滚转几何约束，俯仰/滚转都保留，不再用前臂先验顶替深度）；"
                 "链峰值取平滑角速度最大帧；"
                 "audio_hits 不可用，无击球对齐。"),
    }
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只处理名字含这些串的段（逗号分隔）；给了就不重写全量 CSV")
    a = ap.parse_args()
    rows = []
    pats = sorted(glob.glob(os.path.join(NPZ_DIR, "H_hum40_*.npz")))
    if a.only:
        keys = [k.strip() for k in a.only.split(",") if k.strip()]
        pats = [p for p in pats if any(k in os.path.basename(p) for k in keys)]
    for npz_path in pats:
        name = os.path.basename(npz_path).replace(".npz", "")
        hand_path = os.path.join(HANDS, "hand_" + name + ".npz")
        if not os.path.exists(hand_path):
            print("  %-28s 无手部，跳过" % name)
            continue
        W = compute_segment(npz_path, hand_path)
        d = np.load(npz_path, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        st["W"] = W
        data = {k2: d[k2] for k2 in d.files}
        data["settings"] = np.str_(json.dumps(st, ensure_ascii=False))
        np.savez_compressed(npz_path, **data)
        ch = W["chain"]
        print("  %-28s 主导臂 %s  θ2D峰 %.0f°(中位 %.0f°)  ω2D峰 %.0f°/s @%.2fs  "
              "θ3D中位(正则化) %.0f°  链 %s"
              % (name, W["dom_arm"], W["bend2d_peak"], W["bend2d_med"], W["omega2d_peak"],
                 W["omega2d_t"], W["bend3d_med"],
                 " → ".join("%s %.2fs" % (n2, ch[n2]["t"]) for n2 in ("躯干", "上臂", "前臂", "手"))))
        rows.append([name, W["dom_arm"], W["bend2d_peak"], W["bend2d_med"],
                     W["omega2d_peak"], W["omega2d_t"], W["bend3d_med"],
                     ch["躯干"]["t"], ch["上臂"]["t"], ch["前臂"]["t"], ch["手"]["t"]])
    if not a.only:
        with open(CSV_OUT, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["段", "主导臂", "腕角2D峰值(deg)", "腕角2D中位(deg)", "腕角速度峰值(deg/s)",
                        "ω峰值时刻(s)", "θ3D中位(正则化,deg)", "躯干峰(s)", "上臂峰(s)", "前臂峰(s)", "手峰(s)"])
            w.writerows(rows)
        print("CSV → %s（%d 段）" % (CSV_OUT, len(rows)))
    else:
        print("--only 已处理 %d 段（不重写全量 %s）" % (len(rows), CSV_OUT))


if __name__ == "__main__":
    main()
