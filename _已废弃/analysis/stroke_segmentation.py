#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
挥拍分段模块:从手腕轨迹自动切分每次挥拍的阶段。

原理:
    乒乓球挥拍的手腕速度有固定形态——
      引拍(向后加速再减速) → 反转点(瞬间近停) → 挥拍加速(速度陡升)
      → 触球(速度峰值附近) → 随挥(减速) → 还原(低速)
    因此:速度峰值 = 触球候选;峰值前最后一个速度谷 = 引拍结束的反转点;
    再往前的低速区边界 = 引拍开始;峰值后速度回落到低位 = 随挥结束。

输入通用性:
    wrist 轨迹既可以是 2D 像素坐标(单机位,analyze_reference_video 产出),
    也可以是 3D 米制坐标(多机位 .trc 产出)。算法只看速度形态,与量纲无关。

输出:
    strokes: list[dict],每次挥拍含 5 个帧号:
        start(引拍开始) reversal(反转点) contact(触球) follow_end(随挥结束)
        以及 phase_masks: 每阶段的布尔帧掩码(供规则引擎按阶段判断)
    labels: 整段的逐帧阶段标签数组(准备/引拍/挥拍加速/触球瞬间/随挥)

自检:
    python stroke_segmentation.py --selftest
    合成 3 次已知边界的挥拍轨迹,断言检出次数正确、触球帧误差 ≤3、反转点误差 ≤5。
冒烟测试(真实 .trc):
    python stroke_segmentation.py 文件.trc --marker RWrist
"""

import argparse
import sys

import numpy as np

PHASES = ["准备", "引拍", "挥拍加速", "触球瞬间", "随挥"]
CONTACT_HALF_WIN = 2  # 触球瞬间 = 峰值 ±2 帧


def moving_average(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) < w or w <= 1:
        return x
    pad = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def wrist_speed(wrist, fps, smooth_win=None):
    """wrist: (N,2) 或 (N,3)。返回平滑速度标量序列(单位/秒)。NaN 按邻近插值。"""
    wrist = np.asarray(wrist, dtype=float)
    # 线性插补 NaN(检测缺帧)
    for d in range(wrist.shape[1]):
        col = wrist[:, d]
        bad = np.isnan(col)
        if bad.any() and (~bad).sum() >= 2:
            col[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), col[~bad])
    v = np.zeros(len(wrist))
    v[1:] = np.linalg.norm(np.diff(wrist, axis=0), axis=1) * fps
    v[0] = v[1] if len(v) > 1 else 0.0
    if smooth_win is None:
        smooth_win = max(3, int(round(fps * 0.05)))  # ~50ms 窗
    return moving_average(v, smooth_win)


def segment_strokes(wrist, fps, min_gap_s=0.6, peak_pct=75.0, rest_ratio=0.20):
    """核心分段。返回 (strokes, labels, speed)。

    min_gap_s : 两次挥拍触球的最小间隔秒数
    peak_pct  : 触球峰值须高于速度分布的该百分位
    rest_ratio: 低于 峰值*该比例 视为"近停"(找引拍起点/随挥终点用)
    """
    from scipy.signal import find_peaks

    speed = wrist_speed(wrist, fps)
    n = len(speed)
    if n < int(fps * 0.5):
        return [], np.array(["准备"] * n), speed

    # 峰值门槛: 触球是全片最快事件。用 99 分位的 55% 兜底,
    # 防止引拍/还原移动这类"次快峰"被当成触球。
    floor = max(np.percentile(speed, peak_pct), 0.55 * np.percentile(speed, 99))
    peaks, _ = find_peaks(speed, height=floor, distance=max(1, int(min_gap_s * fps)))

    strokes = []
    labels = np.array(["准备"] * n, dtype=object)
    for pk in peaks:
        thresh = rest_ratio * speed[pk]
        # 反转点: 峰值前最后一个局部速度谷(引拍结束、前挥开始)
        j = pk
        while j > 0 and not (speed[j - 1] >= speed[j] and speed[j] < speed[pk] * 0.5):
            j -= 1
        reversal = j
        # 引拍开始: 从反转点往回,先跳过反转处的近停区(速度<thresh),
        # 再穿过引拍移动段(速度>thresh),直到速度再次低于阈值 = 引拍起点。
        # 若近停区太长(>0.4s)说明前面没有引拍动作,start = reversal。
        lookback = int(1.2 * fps)
        i = reversal
        pause_limit = int(0.4 * fps)
        steps = 0
        while i > 0 and steps < pause_limit and speed[i] <= thresh:
            i -= 1
            steps += 1
        if speed[i] > thresh:  # 找到了引拍移动段,继续往回穿过它
            while i > 0 and reversal - i < lookback and speed[i] > thresh:
                i -= 1
            start = i
        else:  # 没有可见引拍(如镜头切入较晚)
            start = reversal
        # 随挥结束: 峰值后速度回落到近停阈值
        k = pk
        lookahead = int(1.0 * fps)
        while k < n - 1 and k - pk < lookahead and speed[k] > thresh:
            k += 1
        follow_end = k

        # 防重叠: 与上一挥拍相接时截断
        if strokes and start <= strokes[-1]["follow_end"]:
            start = strokes[-1]["follow_end"] + 1
            if start >= reversal:
                reversal = min(pk, start + 1)

        c0 = max(start, pk - CONTACT_HALF_WIN)
        c1 = min(n - 1, pk + CONTACT_HALF_WIN)
        labels[start:reversal] = "引拍"
        labels[reversal:c0] = "挥拍加速"
        labels[c0:c1 + 1] = "触球瞬间"
        labels[c1 + 1:follow_end + 1] = "随挥"

        masks = {}
        for ph in PHASES[1:]:
            m = np.zeros(n, dtype=bool)
            if ph == "引拍":
                m[start:reversal] = True
            elif ph == "挥拍加速":
                m[reversal:c0] = True
            elif ph == "触球瞬间":
                m[c0:c1 + 1] = True
            elif ph == "随挥":
                m[c1 + 1:follow_end + 1] = True
            masks[ph] = m
        strokes.append({
            "start": int(start), "reversal": int(reversal), "contact": int(pk),
            "follow_end": int(follow_end), "peak_speed": float(speed[pk]),
            "phase_masks": masks,
        })
    return strokes, labels, speed


# ---------------- .trc 读取(多机位 3D 输出) ----------------

def read_trc_marker(path, marker="RWrist"):
    """从 .trc 读单个 marker 的 (N,3) 轨迹。返回 (xyz, fps)。"""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    rate = float(lines[2].split("\t")[0])
    names = lines[3].split("\t")
    # marker 名列表从第 3 列开始,每个占 3 列(名字后跟两个空格)
    try:
        mcol = names.index(marker)
    except ValueError:
        sys.exit(f"[错误] .trc 中没有 marker '{marker}'。可用: "
                 f"{[x for x in names if x.strip()][2:12]}...")
    data = []
    for ln in lines[5:]:
        if not ln.strip():
            continue
        parts = ln.split("\t")
        try:
            data.append([float(parts[mcol]), float(parts[mcol + 1]),
                         float(parts[mcol + 2])])
        except (ValueError, IndexError):
            data.append([np.nan, np.nan, np.nan])
    return np.array(data), rate


# ---------------- 自检 ----------------

def _synthetic_stroke_track(fps=60, n_strokes=3, seed=0):
    """合成手腕轨迹: 静止—引拍后移—近停—快速前挥—减速—静止,重复 n 次。
    返回 (track(N,2), 每次挥拍的真值 dict)。"""
    rng = np.random.default_rng(seed)
    pos = np.array([0.0, 0.0])
    pts, truth = [], []
    def hold(sec, jitter=2.0):
        for _ in range(int(sec * fps)):
            pts.append(pos + rng.normal(0, jitter, 2))
    hold(1.0)
    for _ in range(n_strokes):
        t_start = len(pts)
        # 引拍: 0.4s 向后(-x)移动 200 单位,先加速后减速(正弦速度形)
        nb = int(0.4 * fps)
        for i in range(nb):
            step = 200 / nb * np.sin(np.pi * (i + 0.5) / nb) * np.pi / 2
            pos = pos + [-step, step * 0.15]
            pts.append(pos + rng.normal(0, 1.5, 2))
        t_reversal = len(pts)
        hold(0.08, jitter=1.0)  # 反转点近停
        # 前挥: 0.18s 冲 320 单位(+x),速度递增到峰值
        nf = int(0.18 * fps)
        for i in range(nf):
            step = 320 / nf * (0.3 + 1.4 * i / nf)
            pos = pos + [step, -step * 0.1]
            pts.append(pos + rng.normal(0, 1.5, 2))
        t_contact = len(pts) - 1  # 峰值速度在前挥末端
        # 随挥: 0.3s 减速滑行 120 单位
        nr = int(0.3 * fps)
        for i in range(nr):
            step = 120 / nr * (1 - i / nr)
            pos = pos + [step * 0.7, step * 0.5]
            pts.append(pos + rng.normal(0, 1.5, 2))
        t_follow = len(pts) - 1
        truth.append({"reversal": t_reversal, "contact": t_contact,
                      "follow_end": t_follow, "start": t_start})
        # 平滑滑回准备位(0.8s,正弦速度形,速度峰远低于挥拍峰)——不能瞬移,
        # 否则制造假速度尖峰
        nret = int(0.8 * fps)
        target = np.array([0.0, 0.0])
        delta = target - pos
        for i in range(nret):
            frac_prev = 0.5 * (1 - np.cos(np.pi * i / nret))
            frac_now = 0.5 * (1 - np.cos(np.pi * (i + 1) / nret))
            pos = pos + delta * (frac_now - frac_prev)
            pts.append(pos + rng.normal(0, 1.5, 2))
        pos = target
        hold(1.0)
    return np.array(pts), truth


def selftest():
    print("=" * 62)
    print("挥拍分段自检(合成轨迹,已知真值)")
    print("=" * 62)
    fps = 60
    track, truth = _synthetic_stroke_track(fps=fps, n_strokes=3)
    strokes, labels, speed = segment_strokes(track, fps)
    fails = 0

    ok = len(strokes) == len(truth)
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 1. 挥拍次数: 检出 {len(strokes)} / 真值 {len(truth)}")
    if not ok:
        return 1

    errs_c, errs_r = [], []
    for s, t in zip(strokes, truth):
        errs_c.append(abs(s["contact"] - t["contact"]))
        errs_r.append(abs(s["reversal"] - t["reversal"]))
    ok = max(errs_c) <= 3
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 2. 触球帧误差: {errs_c} (要求全部≤3)")
    ok = max(errs_r) <= 5
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 3. 反转点误差: {errs_r} (要求全部≤5)")

    # 4. 阶段掩码互不重叠且覆盖 start..follow_end
    ok = True
    for s in strokes:
        total = np.zeros(len(track), dtype=int)
        for m in s["phase_masks"].values():
            total += m.astype(int)
        if total.max() > 1:
            ok = False
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 4. 各阶段帧掩码互不重叠")

    # 5. 标签顺序合法(引拍必在挥拍加速前,加速必在触球前)
    ok = True
    for s in strokes:
        if not (s["start"] < s["reversal"] <= s["contact"] < s["follow_end"]):
            ok = False
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 5. 阶段时间顺序合法")

    print("-" * 62)
    print("全部通过 ✅" if fails == 0 else f"{fails} 项失败 ❌")
    return fails


def main():
    ap = argparse.ArgumentParser(description="挥拍分段")
    ap.add_argument("trc", nargs="?", help=".trc 文件(多机位 3D 输出)")
    ap.add_argument("--marker", default="RWrist", help="手腕 marker 名(默认 RWrist)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(1 if selftest() else 0)
    if not args.trc:
        ap.error("需要 .trc 文件或 --selftest")

    xyz, fps = read_trc_marker(args.trc, args.marker)
    strokes, labels, speed = segment_strokes(xyz, fps)
    print(f"{args.trc}\n  帧数 {len(xyz)} @ {fps:.0f}fps, marker={args.marker}")
    print(f"  检出挥拍 {len(strokes)} 次:")
    for i, s in enumerate(strokes, 1):
        print(f"   #{i}: 引拍 f{s['start']} → 反转 f{s['reversal']} → "
              f"触球 f{s['contact']} → 随挥止 f{s['follow_end']} "
              f"(峰速 {s['peak_speed']:.2f}/s)")


if __name__ == "__main__":
    main()
