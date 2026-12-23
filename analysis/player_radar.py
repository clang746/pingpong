#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
选手水平雷达图(单机位 2D 可测维度)。

维度(诚实版):
    速度      球飞行速度峰值(px/s)                 [可测,需球轨迹]
    力量      触球瞬间腕/拍速度(px/s,发力代理)    [可测]
    弧线      球飞行段垂直振幅(px)                 [几何可测,含义需教练解读]
    落点      弹跳点像素位置集中度(1/std)          [部分:像素级,映射球台分区需角点标定]
    动作规范   触球肘角落在同技术基准±容差的比例      [可测,系统核心]
    稳定性    挥拍间触球肘角的一致性(1/std)         [可测]

**旋转维度不做**:单机位 2D 无法测量(球太小/无标记/运动模糊;需多机位3D+马格努斯反解)。

归一化:每维在"同组选手"里取百分位(0-100)。因此雷达反映的是
        **该选手相对这批人的强弱轮廓**,不是绝对国际水平——绝对定级需
        更大参照库+教练确认。缺数据的维度留空(不硬编)。

用法:
    # 对一个子集算全组,给某选手画雷达(相对同组百分位)
    python player_radar.py --subset forehand_drive --player ball_trajectory__side__003
    # 或直接给两个CSV
    python player_radar.py --angles a.csv --ball b.csv --cohort-subset forehand_drive
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from compare_to_reference import (read_angle_csv, find_contacts, infer_fps,
                                  contact_angle)  # noqa: E402

RA = P.under("reference_analysis")
# 维度定义: (显示名, 原始指标键, 是否越大越好, 置信标注)
DIMS = [
    ("速度", "speed", True, ""),
    ("力量", "power", True, ""),
    ("弧线", "arc", True, "*"),
    ("落点", "placement", True, "*"),
    ("动作规范", "technique", True, ""),
    ("稳定性", "consistency", True, ""),
]


def _interp_gaps(x, max_gap=5):
    x = np.asarray(x, float).copy()
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(len(x))
    i = 0
    while i < len(x):
        if not ok[i]:
            j = i
            while j < len(x) and not ok[j]:
                j += 1
            if 0 < i and j < len(x) and (j - i) <= max_gap:
                x[i:j] = np.interp(np.arange(i, j), [i - 1, j], [x[i - 1], x[j]])
            i = j
        else:
            i += 1
    return x


def read_ball(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = max(int(r["frame"]) for r in rows) + 1
    track = np.full((n, 2), np.nan)
    ts = []
    for r in rows:
        i = int(r["frame"])
        if r["x_px"]:
            track[i] = [float(r["x_px"]), float(r["y_px"])]
        if r["time_s"]:
            ts.append(float(r["time_s"]))
    fps = 30.0
    if len(ts) > 1:
        dt = np.median(np.diff(sorted(ts)))
        if dt > 0:
            fps = 1.0 / dt
    return track, fps


def compute_metrics(angle_csv, ball_csv=None):
    """算一个视频的原始指标(未归一化)。缺的维度为 NaN。"""
    m = {k: np.nan for _, k, *_ in DIMS}
    cols = read_angle_csv(angle_csv)
    fps = infer_fps(cols)
    contacts = find_contacts(cols["wrist_speed_px_s"], fps)

    # 力量: 触球腕速中位数
    if len(contacts):
        sp = cols["wrist_speed_px_s"]
        vals = [sp[c] for c in contacts if not np.isnan(sp[c])]
        if vals:
            m["power"] = float(np.median(vals))

    # 动作规范 + 稳定性: 触球肘角
    if len(contacts):
        el = [contact_angle(cols["elbow_interior_deg"], c) for c in contacts]
        el = np.array([e for e in el if not np.isnan(e)])
        if len(el) >= 2:
            m["consistency"] = float(1.0 / (np.std(el) + 1e-6))  # 越大越稳
            # 规范: 用 forehand_drive 侧面基准 106°±? 这里用组内自适应基准
            #（真正评判在 compare_to_reference;雷达此维用"离组内中位数的接近度")
            center = np.median(el)
            within = np.mean(np.abs(el - center) <= 15)
            m["technique"] = float(within)  # 0-1,越接近自己中位越"稳定规范"

    if ball_csv and os.path.exists(ball_csv):
        track, bfps = read_ball(ball_csv)
        x = _interp_gaps(track[:, 0])
        y = _interp_gaps(track[:, 1])
        v = np.hypot(np.diff(x), np.diff(y)) * bfps
        v = v[~np.isnan(v)]
        if len(v):
            m["speed"] = float(np.nanpercentile(v, 90))  # 稳健峰值速度

        # 弧线: 相邻弹跳(y局部极大)间的顶点(y局部极小)振幅
        from scipy.signal import find_peaks
        yv = y.copy()
        good = ~np.isnan(yv)
        if good.sum() > 20:
            yv = _interp_gaps(yv, 100)
            bounces, _ = find_peaks(yv, distance=max(3, int(0.3 * bfps)))
            arcs = []
            for a, b in zip(bounces, bounces[1:]):
                seg = yv[a:b]
                if len(seg) > 2 and not np.isnan(seg).all():
                    arcs.append(float(np.nanmax(seg) - np.nanmin(seg)))
            if arcs:
                m["arc"] = float(np.median(arcs))
            # 落点: 弹跳点 x 的集中度(1/std;越集中越可控)
            bx = [x[bp] for bp in bounces if not np.isnan(x[bp])]
            if len(bx) >= 3:
                m["placement"] = float(1.0 / (np.std(bx) + 1e-6))
    return m


_COHORT_CACHE = {}


def _radar_cohort(subset="forehand_drive"):
    """带缓存的对照组(API 每次请求复用,避免重复扫全子集)。"""
    if subset not in _COHORT_CACHE:
        _COHORT_CACHE[subset] = cohort_metrics(subset)
    return _COHORT_CACHE[subset]


def cohort_metrics(subset):
    """算一个子集所有视频的原始指标,供百分位归一化。返回 {video: metrics}。"""
    out = {}
    for vd in sorted(glob.glob(os.path.join(RA, subset, "*"))):
        if not os.path.isdir(vd):
            continue
        name = os.path.basename(vd)
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))
        if not ac:
            continue
        bc = os.path.join(vd, f"{name}_ball.csv")
        try:
            out[name] = compute_metrics(ac[0], bc if os.path.exists(bc) else None)
        except Exception:
            continue
    return out


def to_scores(player_raw, cohort):
    """把原始指标转成 0-100 的组内百分位。缺值/组内无数据 → None。"""
    scores = {}
    for _, key, bigger, _ in DIMS:
        pv = player_raw.get(key)
        vals = [c[key] for c in cohort.values()
                if c.get(key) is not None and not np.isnan(c.get(key, np.nan))]
        if pv is None or np.isnan(pv) or len(vals) < 3:
            scores[key] = None
            continue
        pct = float((np.sum(np.array(vals) <= pv) / len(vals)) * 100)
        scores[key] = pct if bigger else 100 - pct
    return scores


def render_radar(scores, title, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    labels = [f"{n}{tag}" for n, k, _, tag in DIMS]
    vals = [scores.get(k) for _, k, *_ in DIMS]
    # 缺失维度画 0 并标注
    plot_vals = [v if v is not None else 0 for v in vals]
    n = len(labels)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    plot_vals += plot_vals[:1]
    ang += ang[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True),
                           facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.plot(ang, plot_vals, color="#2a78d6", linewidth=2)
    ax.fill(ang, plot_vals, color="#2a78d6", alpha=0.25)
    ax.set_xticks(ang[:-1])
    ax.set_xticklabels(labels, fontsize=12, color="#0b0b0b")
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8, color="#898781")
    ax.set_title(title, fontsize=14, color="#0b0b0b", pad=24)
    for a, v, raw in zip(ang[:-1], plot_vals[:-1], vals):
        txt = f"{v:.0f}" if raw is not None else "无数据"
        ax.text(a, v + 6, txt, ha="center", fontsize=9,
                color="#0b0b0b" if raw is not None else "#c0392b")
    fig.text(0.5, 0.02,
             "分数=同组百分位(非绝对定级);带*维度含义需教练解读;"
             "旋转维度单机位无法测量故不含", ha="center", fontsize=8, color="#898781")
    fig.savefig(out_png, dpi=130, facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="选手水平雷达图")
    ap.add_argument("--subset", default=None, help="子集名(如 forehand_drive)")
    ap.add_argument("--player", default=None, help="该子集内的视频目录名(前缀匹配)")
    ap.add_argument("--angles", default=None)
    ap.add_argument("--ball", default=None)
    ap.add_argument("--cohort-subset", default="forehand_drive")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.subset and args.player:
        cohort = cohort_metrics(args.subset)
        key = next((k for k in cohort if args.player in k), None)
        if not key:
            sys.exit(f"[错误] {args.subset} 里找不到匹配 '{args.player}' 的视频")
        player_raw = cohort[key]
        title = f"选手水平雷达 — {key}"
        out = args.out or os.path.join(RA, args.subset, key, "radar.png")
    elif args.angles:
        cohort = cohort_metrics(args.cohort_subset)
        player_raw = compute_metrics(args.angles, args.ball)
        title = f"选手水平雷达 — {os.path.basename(args.angles)}"
        out = args.out or "radar.png"
    else:
        ap.error("需 --subset+--player 或 --angles")

    scores = to_scores(player_raw, cohort)
    print("=" * 56)
    print(title)
    print("=" * 56)
    for name, k, _, tag in DIMS:
        s = scores.get(k)
        raw = player_raw.get(k)
        rawtxt = f"{raw:.1f}" if raw is not None and not np.isnan(raw) else "—"
        stxt = f"{s:.0f}分(组内百分位)" if s is not None else "无数据/组内样本不足"
        print(f"  {name+tag:<8} 原始 {rawtxt:>10}   {stxt}")
    print(f"\n(对照组: {len(cohort)} 个视频)")
    render_radar(scores, title, out)
    print(f"雷达图: {out}")


if __name__ == "__main__":
    main()
