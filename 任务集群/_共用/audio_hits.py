#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-015 第 2/4 步：击球声包络 + 找峰。

为什么：乒乓球的击球声（球拍击球、球砸台面）都是一下几毫秒的「哒」，能量主要
在 2–8 kHz；说话、脚步、空调声大多在 2 kHz 以下。所以先带通，再看能量突然跳
起来的地方。固定门槛在安静的视频里到处报峰、在吵的视频里一个都不报，所以门槛
跟着每个视频自己的噪声水平走：thr = median(d) + k × MAD(d)。

怎么做（第 2 步 env）：ffmpeg 管道解码成 48 kHz 单声道 s16 → 2–8 kHz 4 阶带通
（sosfiltfilt）→ 每 2 ms 一格算 log RMS → 减 0.5 s 中值背景得突跳量 d；
另算 2–8 kHz 的谱通量 flux。存 npz（只存包络，不存波形、不落 wav）。

怎么做（第 4 步 peaks）：自适应门槛，find_peaks(distance=40)（80 ms，两声之间不
可能更短），每峰记时刻（加上第 1 步的音视频起点差）、突跳量、谱通量、半高宽。

产物：<DATA_ROOT>/_wb_015\\env\\<id>.npz、hits\\<id>_k<k>.csv、env_meta.csv
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, peak_widths
from scipy.ndimage import median_filter
from paths import DATA_ROOT

FS = 48000
HOP = 96          # 2 ms
NPERSEG = 512
FRAME_RATE = FS / HOP   # 500 帧/秒

OUT_DIR = DATA_ROOT + "/_wb_015"


def tool(name):
    p = shutil.which(name)
    if p:
        return p
    cand = os.path.join(r"C:\ProgramData\chocolatey\bin", name + ".exe")
    return cand if os.path.exists(cand) else name


FFMPEG = tool("ffmpeg")


# ---------------------------------------------------------------- 解码 / 滤波
def decode(path):
    """ffmpeg 管道解码成 48 kHz 单声道 float32。不落盘。"""
    r = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vn",
                        "-ac", "1", "-ar", str(FS), "-f", "s16le", "-"],
                       capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError("ffmpeg 解码失败: %s" %
                           r.stderr.decode("utf-8", "replace")[:300])
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


_SOS = butter(4, [2000, 8000], btype="band", fs=FS, output="sos")


def bandpass(x, block_s=60.0, overlap_s=2.0):
    """2–8 kHz 带通。长音频分块做，避免同时有别的任务吃内存时分配失败。

    块与块之间留 2 秒重叠，只取每块的中间段，边缘效应落在丢掉的部分里。
    """
    n = len(x)
    step = int(block_s * FS)
    if n <= step * 2:
        return sosfiltfilt(_SOS, x).astype(np.float32)
    ov = int(overlap_s * FS)
    out = np.empty(n, np.float32)
    for s in range(0, n, step):
        e = min(n, s + step)
        a = max(0, s - ov)
        b = min(n, e + ov)
        seg = sosfiltfilt(_SOS, x[a:b]).astype(np.float32)
        out[s:e] = seg[s - a: s - a + (e - s)]
    return out


# ---------------------------------------------------------------- 包络 / 谱通量
def frame_rms(x):
    """每 2 ms 一格的 RMS（不重叠帧，帧长 = hop）。"""
    n = len(x) // HOP
    if n < 2:
        return np.zeros(0, np.float32)
    seg = x[:n * HOP].reshape(n, HOP)
    return np.sqrt(np.mean(np.square(seg, dtype=np.float64), axis=1)).astype(np.float32)


def band_flux(x, block=2000, lo=2000, hi=8000):
    """2–8 kHz 谱通量：相邻两格幅度正向差之和（每 2 ms 一格）。"""
    win = np.hanning(NPERSEG).astype(np.float32)
    n = 1 + max(0, (len(x) - NPERSEG)) // HOP
    if n < 2:
        return np.zeros(max(n, 0), np.float32)
    freqs = np.fft.rfftfreq(NPERSEG, 1.0 / FS)
    sel = (freqs >= lo) & (freqs <= hi)
    out = np.zeros(n, np.float32)
    prev = None
    base = np.arange(NPERSEG)[None, :]
    for s in range(0, n, block):
        e = min(n, s + block)
        idx = base + HOP * np.arange(s, e)[:, None]
        mag = np.abs(np.fft.rfft(x[idx] * win, axis=1))[:, sel]
        if prev is not None:
            out[s] = float(np.maximum(mag[0] - prev, 0).sum())
            out[s + 1:e] = np.maximum(np.diff(mag, axis=0), 0).sum(axis=1)
        elif e - s > 1:
            out[s + 1:e] = np.maximum(np.diff(mag, axis=0), 0).sum(axis=1)
        prev = mag[-1]
    return out


def envelope(path, bg_frames=250):
    """→ dict(t, d, flux)。d = log RMS − 0.5 s 中值背景。"""
    wav = decode(path)
    xf = bandpass(wav)
    rms = frame_rms(xf)
    logr = np.log10(rms + 1e-6)
    bg = median_filter(logr, size=bg_frames, mode="nearest")
    d = (logr - bg).astype(np.float32)
    flux = band_flux(xf)
    n = min(len(d), len(flux))
    t = (np.arange(n, dtype=np.float32) * HOP + HOP / 2.0) / FS
    return {"t": t, "d": d[:n], "flux": flux[:n], "n_samples": len(wav)}


# ---------------------------------------------------------------- 找峰
def thresholds(d, k):
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) or 1e-6
    return med + k * mad, med, mad


def find_hits(d, k, min_gap_frames=40):
    """→ (peaks, thr)。"""
    thr, med, mad = thresholds(d, k)
    peaks, _ = find_peaks(d, height=thr, distance=min_gap_frames)
    return peaks, thr


def peak_width_ms(d, peaks):
    if not len(peaks):
        return np.zeros(0, np.float32)
    w = peak_widths(d, peaks, rel_height=0.5)[0]
    return (w * HOP / FS * 1000.0).astype(np.float32)


def load_env(vid, root=OUT_DIR):
    p = os.path.join(root, "env", "%s.npz" % vid)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {"t": z["t"], "d": z["d"], "flux": z["flux"], "fs": float(z["fs"])}


# ---------------------------------------------------------------- 编排
def read_inventory(root=OUT_DIR):
    p = os.path.join(root, "inventory.csv")
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def stage_env(root=OUT_DIR, only=None, force=False):
    rows = [r for r in read_inventory(root) if r["状态"] == "有声音"]
    if only:
        rows = [r for r in rows if int(r["id"]) in only]
    os.makedirs(os.path.join(root, "env"), exist_ok=True)
    meta = []
    for i, r in enumerate(rows, 1):
        vid = int(r["id"])
        outp = os.path.join(root, "env", "%d.npz" % vid)
        if os.path.exists(outp) and not force:
            meta.append({"id": vid, "秒": "", "样本": "", "状态": "已存在"})
            continue
        try:
            env = envelope(r["stored_path"])
            np.savez_compressed(outp, t=env["t"], d=env["d"], flux=env["flux"],
                                fs=np.float32(FS))
            meta.append({"id": vid, "秒": round(env["n_samples"] / FS, 2),
                         "样本": env["n_samples"], "状态": "ok"})
            print("[%d/%d] id=%s %.1fs 帧数=%d" % (i, len(rows), vid,
                                                   env["n_samples"] / FS, len(env["d"])))
        except Exception as e:  # 兜底：记下来接着做别的
            meta.append({"id": vid, "秒": "", "样本": "", "状态": "失败: %s" % e})
            print("[%d/%d] id=%s 失败 %s" % (i, len(rows), vid, e))
    # 合并已有 meta
    mp = os.path.join(root, "env_meta.csv")
    old = {}
    if os.path.exists(mp):
        with open(mp, encoding="utf-8-sig") as f:
            for x in csv.DictReader(f):
                old[int(x["id"])] = x
    for m in meta:
        old[m["id"]] = m
    with open(mp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "秒", "样本", "状态"])
        w.writeheader()
        for k in sorted(old):
            w.writerow({kk: old[k].get(kk, "") for kk in ["id", "秒", "样本", "状态"]})
    failed = [m for m in meta if str(m["状态"]).startswith("失败")]
    print("env 完成 %d 条，失败 %d 条" % (len(meta) - len(failed), len(failed)))


def stage_peaks(root=OUT_DIR, ks=(4, 6, 8), only=None):
    rows = [r for r in read_inventory(root) if r["状态"] == "有声音"]
    if only:
        rows = [r for r in rows if int(r["id"]) in only]
    os.makedirs(os.path.join(root, "hits"), exist_ok=True)
    summary = []
    for r in rows:
        vid = int(r["id"])
        env = load_env(vid, root)
        if env is None:
            summary.append({"id": vid, "k": "", "峰数": "", "备注": "没有 env"})
            continue
        av = float(r["起点的差_s"] or 0.0)
        t = env["t"]
        dur = float(t[-1]) if len(t) else 0.0
        for feat in ("d", "flux"):
            tr = env["d"] if feat == "d" else env["flux"]
            for k in ks:
                peaks, thr = find_hits(tr, k)
                wid = peak_width_ms(tr, peaks)
                fn = "%d_k%d%s.csv" % (vid, k, "" if feat == "d" else "flux")
                with open(os.path.join(root, "hits", fn), "w",
                          encoding="utf-8-sig", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["时刻_s", "突跳量", "谱通量", "半高宽_ms", "帧号", "门槛"])
                    for j, p in enumerate(peaks):
                        w.writerow(["%.4f" % (float(t[p]) + av),
                                    "%.4f" % float(env["d"][p]),
                                    "%.4f" % float(env["flux"][p]),
                                    "%.1f" % float(wid[j]), int(p), "%.4f" % thr])
                summary.append({"id": vid, "k": k, "特征": feat, "峰数": len(peaks),
                                "每秒": round(len(peaks) / max(dur, 1e-6), 2),
                                "门槛": round(thr, 3), "备注": ""})
        print("id=%s 峰数 d k4/6/8 = %s" % (vid, [s["峰数"] for s in summary
                                                  if s["id"] == vid and s["特征"] == "d"]))
    sp = os.path.join(root, "hits_汇总.csv")
    with open(sp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "k", "特征", "峰数", "每秒", "门槛", "备注"])
        w.writeheader()
        w.writerows(summary)
    print("→", sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["env", "peaks"], required=True)
    ap.add_argument("--root", default=OUT_DIR)
    ap.add_argument("--ids", default="", help="只跑这些 id，逗号分隔")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ks", default="4,6,8")
    a = ap.parse_args()
    only = set(int(x) for x in a.ids.split(",") if x.strip()) if a.ids else None
    if a.stage == "env":
        stage_env(a.root, only, a.force)
    else:
        stage_peaks(a.root, tuple(int(x) for x in a.ks.split(",")), only)


if __name__ == "__main__":
    sys.exit(main())
