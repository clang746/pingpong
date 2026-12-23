#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全链路会话分析编排器:一条命令,从 Pose2Sim 输出到人类可读报告。

流程:
    session 目录(已跑完 Pose2Sim 管线)
      → 读 kinematics/*.mot(关节角度) + pose-3d/*.trc(3D 坐标)
      → 挥拍分段(stroke_segmentation)
      → 按阶段规则检查(rule_engine + 阈值登记表)
      → 拍间一致性对比(dtw_compare;正式参考模板就位前,以第 1 拍为临时基准)
      → 输出 report/ 目录: report.md + 角度曲线图 + 一致性图

用法:
    python analyze_session.py E:\\pingpong_data\\sessions\\20260715_s01
        [--xlsx 阈值表.xlsx] [--racket-hand right]
"""

import argparse
import datetime
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rule_engine import parse_mot, evaluate  # noqa: E402
from stroke_segmentation import read_trc_marker, segment_strokes  # noqa: E402
from dtw_compare import compare_stroke  # noqa: E402

DEFAULT_XLSX = r"E:\乒乓球动作识别\数据采集表\动作标准阈值登记表.xlsx"

# —— 可视化 token(来自已验证的参考调色板,light 模式)——
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2ND = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300"]  # 分类色,固定顺序
CRITICAL = "#d03b3b"
PHASE_TINTS = {  # 阶段底色 = 分类色低透明度水洗
    "引拍": (SERIES[0], 0.10), "挥拍加速": (SERIES[1], 0.12),
    "触球瞬间": (CRITICAL, 0.18), "随挥": (SERIES[2], 0.10),
}


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.labelcolor"] = INK_2ND
    plt.rcParams["xtick.color"] = MUTED
    plt.rcParams["ytick.color"] = MUTED
    return plt


def _style_ax(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(BASELINE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def find_outputs(session_dir):
    mots = sorted(glob.glob(os.path.join(session_dir, "kinematics", "*.mot")),
                  key=os.path.getmtime)
    trcs = [p for p in sorted(glob.glob(os.path.join(session_dir, "pose-3d", "*.trc")),
                              key=os.path.getmtime) if "LSTM" in p or "filt" in p] \
        or sorted(glob.glob(os.path.join(session_dir, "pose-3d", "*.trc")),
                  key=os.path.getmtime)
    if not mots or not trcs:
        sys.exit(f"[错误] {session_dir} 缺少 kinematics/*.mot 或 pose-3d/*.trc。"
                 "请先跑完 Pose2Sim 管线。")
    return mots[-1], trcs[-1]


def plot_angles(plt, out_png, times, elbow_flex, speed, strokes, fps):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             facecolor=SURFACE)
    ax = axes[0]
    _style_ax(ax)
    # 阶段底色
    seen = set()
    for s in strokes:
        for ph, (c, a) in PHASE_TINTS.items():
            m = s["phase_masks"][ph]
            idx = np.flatnonzero(m)
            if idx.size:
                ax.axvspan(idx[0] / fps, (idx[-1] + 1) / fps, color=c, alpha=a,
                           label=ph if ph not in seen else None)
                seen.add(ph)
        ax.axvline(s["contact"] / fps, color=CRITICAL, linewidth=1.2,
                   linestyle="--")
    ax.plot(times, elbow_flex, color=SERIES[0], linewidth=2)
    ax.set_ylabel("肘屈曲角 (°)")
    ax.set_title("持拍臂肘角与挥拍阶段(红虚线=触球时刻)", color=INK, loc="left")
    if seen:
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    ax = axes[1]
    _style_ax(ax)
    ax.plot(np.arange(len(speed)) / fps, speed, color=SERIES[1], linewidth=2)
    ax.set_ylabel("手腕速度 (m/s)")
    ax.set_xlabel("时间 (s)")
    ax.set_title("手腕速度(分段依据)", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_consistency(plt, out_png, dists):
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    _style_ax(ax)
    labels = [f"第{i}拍" for i in range(2, len(dists) + 2)]
    ax.bar(labels, dists, color=SERIES[0], width=0.55)
    for i, d in enumerate(dists):
        ax.text(i, d, f" {d:.3f}", ha="center", va="bottom",
                fontsize=9, color=INK_2ND)
    ax.set_ylabel("与第 1 拍的 DTW 距离(越小越一致)")
    ax.set_title("拍间动作一致性(临时基准=第 1 拍)", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def analyze(session_dir, xlsx=DEFAULT_XLSX, racket_hand="right"):
    """核心分析流程(CLI 和 Streamlit 网页共用)。

    返回 dict: strokes, results(规则), dists(DTW), fps,
               report_path, png_angles, png_consistency(可能为 None)
    """
    session = os.path.abspath(session_dir)
    name = os.path.basename(session)
    out_dir = os.path.join(session, "report")
    os.makedirs(out_dir, exist_ok=True)

    mot_path, trc_path = find_outputs(session)
    print(f"[输入] mot: {os.path.basename(mot_path)}")
    print(f"[输入] trc: {os.path.basename(trc_path)}")

    # 角度与轨迹
    col_names, data, _ = parse_mot(mot_path)
    col_idx = {n: i for i, n in enumerate(col_names)}
    hand_sfx = "_r" if racket_hand == "right" else "_l"
    elbow_col = "elbow_flex" + hand_sfx
    if elbow_col not in col_idx:
        sys.exit(f"[错误] .mot 缺少列 {elbow_col}")
    elbow = data[:, col_idx[elbow_col]]
    times = data[:, col_idx.get("time", 0)]

    marker = "RWrist" if racket_hand == "right" else "LWrist"
    xyz, fps = read_trc_marker(trc_path, marker)
    strokes, labels, speed = segment_strokes(xyz, fps)
    print(f"[分段] {len(strokes)} 次挥拍")

    # 规则检查
    results = evaluate(mot_path, xlsx, racket_hand, trc_path=trc_path)

    # 拍间一致性(DTW)
    dists = []
    if len(strokes) >= 2:
        segs = [elbow[s["start"]:s["follow_end"] + 1] for s in strokes]
        segs = [s for s in segs if len(s) >= 5]
        for s in segs[1:]:
            dists.append(compare_stroke(s, segs[0], ["肘屈曲"])["overall_dist"])

    # 画图
    plt = _setup_mpl()
    png1 = os.path.join(out_dir, "angles_phases.png")
    plot_angles(plt, png1, times, elbow, speed, strokes, fps)
    png2 = None
    if dists:
        png2 = os.path.join(out_dir, "stroke_consistency.png")
        plot_consistency(plt, png2, dists)

    # 报告
    icon = {"超标": "❌", "合格": "✅", "跳过": "⏭️"}
    lines = [
        f"# 动作分析报告 — {name}",
        "",
        f"- 生成时间: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"- 角度文件: `{os.path.basename(mot_path)}`",
        f"- 轨迹文件: `{os.path.basename(trc_path)}`",
        f"- 持拍手: {racket_hand}   帧率: {fps:.0f}fps",
        "",
        "## 一、挥拍分段",
        "",
        "| 拍次 | 引拍开始 | 反转点 | 触球 | 随挥结束 | 峰值腕速 |",
        "|---|---|---|---|---|---|",
    ]
    for i, s in enumerate(strokes, 1):
        lines.append(
            f"| {i} | f{s['start']} ({s['start']/fps:.2f}s)"
            f" | f{s['reversal']} | **f{s['contact']} ({s['contact']/fps:.2f}s)**"
            f" | f{s['follow_end']} | {s['peak_speed']:.2f} m/s |")
    if not strokes:
        lines.append("| — | 未检出挥拍 | | | | |")
    lines += ["", "![角度曲线](angles_phases.png)", "",
              "## 二、规则检查", ""]
    lines += ["| 状态 | 动作/阶段 | 测量项 | 重要程度 | 详情 |",
              "|---|---|---|---|---|"]
    order = {"超标": 0, "合格": 1, "跳过": 2}
    for r in sorted(results, key=lambda r: order.get(r["状态"], 9)):
        lines.append(f"| {icon.get(r['状态'], '')} {r['状态']} "
                     f"| {r.get('动作', '')}/{r.get('阶段', '')} "
                     f"| {r.get('测量项', '')} | {r.get('重要', '')} "
                     f"| {r.get('详情', '')} |")
    n_bad = sum(1 for r in results if r["状态"] == "超标")
    lines += ["", f"**合计 {len(results)} 项检查,{n_bad} 项超标。**", ""]
    if dists:
        lines += ["## 三、拍间一致性(DTW)", "",
                  "以第 1 拍为临时基准(正式参考模板等参考库/教练示范就位后替换):",
                  "",
                  "![一致性](stroke_consistency.png)", ""]
    lines += [
        "## 诚实边界",
        "",
        "- 阈值来源见阈值登记表\"来源\"列;未经教练确认/文献支持的阈值仅供参考。",
        "- 角度数值的系统误差须以量角器静态验证为准(方案第 8 节),验证前不可用于正式结论。",
        "- 拍间一致性目前以第 1 拍为基准,只反映稳定性,不代表第 1 拍就是标准动作。",
    ]
    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[输出] {report_path}")
    print(f"[输出] {png1}")
    if png2:
        print(f"[输出] {png2}")
    return {
        "session_name": name, "strokes": strokes, "results": results,
        "dists": dists, "fps": fps, "report_path": report_path,
        "png_angles": png1, "png_consistency": png2,
        "mot": mot_path, "trc": trc_path,
    }


def main():
    ap = argparse.ArgumentParser(description="会话全链路分析")
    ap.add_argument("session_dir")
    ap.add_argument("--xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--racket-hand", choices=["right", "left"], default="right")
    args = ap.parse_args()
    analyze(args.session_dir, args.xlsx, args.racket_hand)


if __name__ == "__main__":
    main()
