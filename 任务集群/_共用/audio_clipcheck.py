#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-015 第 9 步：击球声能不能当「是不是真在打」的剪辑判据。

为什么：真对打的声音是一串规律的「哒、哒」（0.3–0.6 s 一声），示范、讲解、捡球
时没有。但项目里踩过两次「整片级指标完全重叠、窗口级才分得开」和「24 个样本时
看到干净缺口、样本一多就重叠」的坑，所以这里**只出数字**，不改任何判据。

怎么做：对 clip_regression.json 的 24 个样本（13 好 + 11 坏）用第 2、4 步的推荐
参数算声峰，每 10 秒一个窗口，算峰数、间隔落在 0.25–1.5 s 的比例、间隔变异系数；
再扫阈值找「好」「坏」两组在窗口级分得最开的那一刀。

产物：_wb_015\\剪辑窗口.csv、剪辑样本.csv、剪辑分开度.csv、剪辑窗口分布.png
只出数字，不跑 clip_regression.py，不改任何判据文件。
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio_hits as AH

ROOT = DATA_ROOT + "/_wb_015"
CFG = r"E:/乒乓球动作识别-WB-015/analysis/clip_regression.json"
WIN = 10.0
K = 6


def envelope_cached(path, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    key = os.path.splitext(os.path.basename(path))[0]
    p = os.path.join(cache_dir, key + ".npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["t"], z["d"]
    env = AH.envelope(path)
    np.savez_compressed(p, t=env["t"], d=env["d"], flux=env["flux"], fs=np.float32(AH.FS))
    return env["t"], env["d"]


def window_stats(t, d, peaks):
    """→ list[dict] 每个 10 秒窗口一行。"""
    out = []
    dur = float(t[-1]) if len(t) else 0.0
    n = int(dur // WIN)
    pt = t[peaks]
    pw = AH.peak_width_ms(d, peaks)
    for i in range(n):
        a, b = i * WIN, (i + 1) * WIN
        m = (pt >= a) & (pt < b)
        tt = np.sort(pt[m])
        gaps = np.diff(tt)
        frac = float(np.mean((gaps >= 0.25) & (gaps <= 1.5))) if len(gaps) else 0.0
        cv = float(np.std(gaps) / np.mean(gaps)) if len(gaps) > 1 and np.mean(gaps) > 0 else np.nan
        out.append({"窗口起点": a, "峰数": int(m.sum()), "间隔数": len(gaps),
                    "规律间隔比例": round(frac, 3),
                    "间隔CV": round(cv, 3) if cv == cv else "",
                    "峰宽中位_ms": round(float(np.median(pw[m])), 1) if m.sum() else ""})
    return out


def is_regular(w, min_peaks=3, min_frac=0.6, max_cv=0.6):
    if w["峰数"] < min_peaks:
        return False
    cv = w["间隔CV"]
    if w["间隔CV"] == "" or (isinstance(cv, float) and cv != cv):
        return False
    return w["规律间隔比例"] >= min_frac and cv <= max_cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    root = a.root
    cache = os.path.join(root, "clip_env")

    clips = json.load(open(CFG, encoding="utf-8"))
    wins = []
    samples = []
    for i, c in enumerate(clips, 1):
        path, verdict = c["path"], c["verdict"]
        if not os.path.exists(path):
            print("缺文件:", path)
            continue
        t, d = envelope_cached(path, cache)
        peaks, thr = AH.find_hits(d, a.k)
        ws = window_stats(t, d, peaks)
        for w in ws:
            w["文件"] = os.path.basename(path)
            w["verdict"] = verdict
            w["note"] = c.get("note", "")
        wins.extend(ws)
        reg = [w for w in ws if is_regular(w)]
        samples.append({"文件": os.path.basename(path), "verdict": verdict,
                        "note": c.get("note", ""),
                        "时长_s": round(float(t[-1]), 1) if len(t) else 0,
                        "窗口数": len(ws),
                        "总峰数": len(peaks),
                        "峰每秒": round(len(peaks) / max(float(t[-1]), 1e-6), 2),
                        "峰宽中位_ms": round(float(np.median(AH.peak_width_ms(d, peaks))), 1) if len(peaks) else "",
                        "规律窗口数": len(reg),
                        "规律窗口比例": round(len(reg) / max(len(ws), 1), 3),
                        "中位峰数每窗口": round(float(np.median([w["峰数"] for w in ws])), 1) if ws else 0})
        print("[%d/%d] %-22s %s 窗口 %3d 峰/秒 %4.2f 规律窗口 %3d (%.0f%%)"
              % (i, len(clips), os.path.basename(path)[:22], verdict, len(ws),
                 len(peaks) / max(float(t[-1]), 1e-6), len(reg),
                 100.0 * len(reg) / max(len(ws), 1)))

    def dump(name, rows, keys):
        p = os.path.join(root, name)
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("→", p)

    dump("剪辑窗口.csv", wins, ["文件", "verdict", "窗口起点", "峰数", "间隔数",
                                "规律间隔比例", "间隔CV", "峰宽中位_ms", "note"])
    dump("剪辑样本.csv", samples, ["文件", "verdict", "note", "时长_s", "窗口数",
                                   "总峰数", "峰每秒", "峰宽中位_ms", "规律窗口数",
                                   "规律窗口比例", "中位峰数每窗口"])

    # ---- 分开度扫描：按「峰数/窗口」和「规律间隔比例」两把尺子 ----
    sep = []
    good = [w for w in wins if w["verdict"] == "好"]
    bad = [w for w in wins if w["verdict"] == "坏"]
    for metric in ("峰数", "规律间隔比例"):
        vals = sorted({w[metric] for w in wins if w[metric] != ""})
        best = None
        for th in vals:
            g = np.mean([w[metric] >= th for w in good]) if good else np.nan
            b = np.mean([w[metric] >= th for w in bad]) if bad else np.nan
            dlt = g - b
            if best is None or dlt > best["差"]:
                best = {"指标": metric, "阈值": th, "好_占比": round(float(g), 3),
                        "坏_占比": round(float(b), 3), "差": round(float(dlt), 3)}
        if best:
            sep.append(best)
    dump("剪辑分开度.csv", sep, ["指标", "阈值", "好_占比", "坏_占比", "差"])
    print("\n最大分开：")
    for s in sep:
        print("  按%s ≥ %s：好 %.0f%% / 坏 %.0f%%（差 %.0f 个百分点）"
              % (s["指标"], s["阈值"], s["好_占比"] * 100, s["坏_占比"] * 100,
                 s["差"] * 100))

    # ---- 每个样本里规律窗口的比例 ----
    print("\n样本规律窗口比例：")
    for s in samples:
        print("  %-22s %s  %3d/%3d = %.0f%%" % (s["文件"][:22], s["verdict"],
                                               s["规律窗口数"], s["窗口数"],
                                               s["规律窗口比例"] * 100))
    g = [s["规律窗口比例"] for s in samples if s["verdict"] == "好"]
    b = [s["规律窗口比例"] for s in samples if s["verdict"] == "坏"]
    print("  好组中位 %.2f  坏组中位 %.2f" % (np.median(g) if g else np.nan,
                                            np.median(b) if b else np.nan))

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for grp, color in (("好", "#c0392b"), ("坏", "#2c3e50")):
            d2 = [w["峰数"] for w in wins if w["verdict"] == grp]
            ax[0].hist(d2, bins=np.arange(0, max(30, max(d2) + 1), 1), alpha=0.6,
                       label=grp, color=color, density=True)
            d3 = [w["规律间隔比例"] for w in wins if w["verdict"] == grp]
            ax[1].hist(d3, bins=np.arange(0, 1.05, 0.05), alpha=0.6, label=grp,
                       color=color, density=True)
        ax[0].set_xlabel("每 10 秒窗口的声峰数")
        ax[1].set_xlabel("相邻峰间隔落在 0.25–1.5 s 的比例")
        ax[0].legend()
        ax[1].legend()
        fig.suptitle("窗口级：好 / 坏 两组分布")
        fig.tight_layout()
        fig.savefig(os.path.join(root, "剪辑窗口分布.png"), dpi=110)
        plt.close(fig)
        print("→ 剪辑窗口分布.png")
    except Exception as e:
        print("画图失败:", e)


if __name__ == "__main__":
    sys.exit(main())
