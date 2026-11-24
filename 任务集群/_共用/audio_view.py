#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-015 第 3 步：用眼睛看声音里到底有没有清楚的击球声。

为什么：最简单的自动找峰几乎等于瞎猜（任务单第 6 条）。调参数之前先确认声音里
到底有没有「哒」——可能被背景音乐、解说、隔壁台、手机降噪盖住了。频谱图上真有
击球声时，能看到一条条竖直的细亮线，从 2 kHz 一直贯通到 10 kHz 以上。

怎么做：每个视频挑 2 处组员标注，各画 10 秒三层图：
  ① 2–8 kHz 带通后的波形；② 频谱图（0–12 kHz）；③ 腕速曲线（横轴用 time_s，
  不用帧号 ÷ fps，有的视频帧率不是整数）。
竖线：腕速峰蓝、组员标注绿、声峰红。另存一段 2 秒 wav 供试听。

产物：_wb_015\\看图\\<id>_<t>s.png、_wb_015\\试听\\<id>_<t>s.wav、看图\\指标.csv
只读，不写库。
"""

import argparse
import csv
import os
import sqlite3
import sys

import numpy as np
import matplotlib
from paths import DATA_ROOT
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_hits as AH
from compare_to_reference import read_angle_csv, find_contacts, infer_fps

DB = DATA_ROOT + "/platform/pingpong.db"
ROOT = DATA_ROOT + "/_wb_015"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

TARGETS = [19, 22, 73, 90]


def labels_of(vid):
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    rows = con.execute("SELECT t_sec, technique FROM labels WHERE video_id=? "
                       "AND deleted_at IS NULL ORDER BY t_sec", (vid,)).fetchall()
    con.close()
    return rows


def vinfo(vid):
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    r = con.execute("SELECT id, orig_name, stored_path, work_dir, fps, duration "
                    "FROM videos WHERE id=?", (vid,)).fetchone()
    con.close()
    return r


def angles_of(work_dir):
    if not work_dir or not os.path.isdir(work_dir):
        return None
    for f in os.listdir(work_dir):
        if f.endswith("_angles.csv"):
            return os.path.join(work_dir, f)
    return None


def pick_labels(rows, dur):
    """挑 2 处：优先挑离视频两端不近、且彼此隔开的整秒标注。"""
    cand = [r for r in rows if 5.0 <= r[0] <= dur - 5.0]
    if len(cand) < 2:
        cand = list(rows)
    if not cand:
        return []
    # 取第一个和最后一个，保证两处离得远
    return [cand[0], cand[-1]] if len(cand) >= 2 else [cand[0]]


def draw(vid, t_center, win=10.0, k=6, root=ROOT):
    info = vinfo(vid)
    _, name, path, work_dir, fps_db, dur = info
    env = AH.load_env(vid, root)
    av = 0.0
    inv = {int(r["id"]): r for r in AH.read_inventory(root)}
    if vid in inv:
        av = float(inv[vid]["起点的差_s"] or 0.0)
    t0 = max(0.0, t_center - win / 2.0)
    t1 = t0 + win

    wav = AH.decode(path)
    fs = AH.FS
    a = int(max(0, (t0 - av) * fs))
    b = int(min(len(wav), (t1 - av) * fs))
    seg = wav[a:b]
    xf = AH.bandpass(seg)

    acsv = angles_of(work_dir)
    cols = read_angle_csv(acsv) if acsv else None
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.6), sharex=True,
                             gridspec_kw={"height_ratios": [0.8, 1.5, 0.9]})
    tt = t0 + np.arange(len(seg)) / fs

    # ① 波形
    axes[0].plot(tt, xf, lw=0.35, color="#1f77b4")
    axes[0].set_ylabel("2–8 kHz 波形")
    axes[0].set_title("%s  (id %d)  %.1f–%.1f s   k=%d" % (name, vid, t0, t1, k),
                      fontsize=11)

    # ② 频谱
    f, ts, S = spectrogram(seg, fs=fs, nperseg=512, noverlap=416,
                           mode="magnitude")
    m = f <= 12000
    Sdb = 20 * np.log10(S[m] + 1e-7)
    axes[1].pcolormesh(ts + t0, f[m], Sdb, shading="nearest", cmap="magma",
                       vmin=np.percentile(Sdb, 40), vmax=np.percentile(Sdb, 99.7))
    axes[1].set_ylabel("频率 Hz")
    axes[1].set_ylim(0, 12000)
    axes[1].axhline(2000, color="w", lw=0.5, ls=":")

    # ③ 腕速
    if cols is not None:
        t_s = cols["time_s"]
        sp = np.nan_to_num(cols["wrist_speed_px_s"])
        m2 = (t_s >= t0) & (t_s <= t1)
        axes[2].plot(t_s[m2], sp[m2], lw=0.9, color="#444")
        f2 = infer_fps(cols)
        pk = find_contacts(cols["wrist_speed_px_s"], f2)
        for c in pk:
            axes[2].axvline(c / f2, color="blue", lw=1.0, alpha=0.85)
        axes[2].set_ylabel("腕速 px/s")
    else:
        axes[2].text(0.5, 0.5, "没有 angles.csv", transform=axes[2].transAxes,
                     ha="center")
    axes[2].set_xlabel("时间 s")

    # 组员标注（绿）、声峰（红）
    labs = [r[0] for r in labels_of(vid) if t0 - 0.05 <= r[0] <= t1 + 0.05]
    for L in labs:
        for ax in axes:
            ax.axvline(L, color="green", lw=1.0, ls="--", alpha=0.9)

    peaks = np.zeros(0, int)
    if env is not None:
        peaks, _ = AH.find_hits(env["d"], k)
        peakt = env["t"][peaks] + av
        for p in peakt:
            if t0 - 0.02 <= p <= t1 + 0.02:
                for ax in axes:
                    ax.axvline(p, color="red", lw=0.6, alpha=0.55)
    axes[2].set_xlim(t0, t1)

    from matplotlib.lines import Line2D
    axes[0].legend(handles=[
        Line2D([], [], color="blue", lw=1.2, label="腕速峰"),
        Line2D([], [], color="green", lw=1.2, ls="--", label="组员标注"),
        Line2D([], [], color="red", lw=0.8, label="声峰 k=%d" % k),
    ], loc="upper right", fontsize=8, ncol=3)

    os.makedirs(os.path.join(root, "看图"), exist_ok=True)
    png = os.path.join(root, "看图", "%d_%.0fs.png" % (vid, t_center))
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)

    # 2 秒试听（原始声音，不从带通后的取）
    os.makedirs(os.path.join(root, "试听"), exist_ok=True)
    s0 = int(max(0, (t_center - 0.5 - av) * fs))
    s1 = int(min(len(wav), s0 + 2 * fs))
    w = wav[s0:s1]
    w = np.clip(w, -1, 1)
    wavp = os.path.join(root, "试听", "%d_%.0fs.wav" % (vid, t_center))
    wavfile.write(wavp, fs, (w * 32767).astype(np.int16))

    # 指标：这一窗里 2–8 kHz 的「竖直亮线」强度
    n_peak = 0
    wide = 0
    if env is not None:
        p3, _ = AH.find_hits(env["d"], 3)
        tt3 = env["t"][p3] + av
        wide = int(np.sum((tt3 >= t0) & (tt3 <= t1)))
    return {"id": vid, "t_center": t_center, "png": os.path.basename(png),
            "wav": os.path.basename(wavp), "标注数": len(labs),
            "声峰数_k%d" % k: int(np.sum((env["t"][peaks] + av >= t0) &
                                        (env["t"][peaks] + av <= t1))) if env else 0,
            "宽松峰数_k3": wide}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=",".join(str(x) for x in TARGETS))
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    rows = []
    for vid in [int(x) for x in a.ids.split(",") if x.strip()]:
        info = vinfo(vid)
        labs = labels_of(vid)
        dur = info[5] or 1e9
        picks = pick_labels(labs, dur)
        print("id=%d 标注 %d 条，选 %s" % (vid, len(labs), [p[0] for p in picks]))
        for r in picks:
            rows.append(draw(vid, r[0], k=a.k, root=a.root))
    p = os.path.join(a.root, "看图", "指标.csv")
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("→", p)


if __name__ == "__main__":
    sys.exit(main())
