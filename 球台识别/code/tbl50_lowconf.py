# -*- coding: utf-8 -*-
"""任务-050 第十三轮：只读 tracks_all.json，给每段算「不看真值也能算」的把握度线索。

用户口径：没把握的标出来，不要硬给错的。真值只有 101 帧，所以把握度**不能用真值**算。

线索（全部只依赖跟踪结果本身）：
  · anchors / sampled  —— 合格帧通过率（低=大部分帧被拒，整段可能没有合格大台子）
  · max_gap / span     —— 最长无锚区间占比（大=靠覆盖撑起来）
  · jump               —— 相邻锚点四角位移 ÷ 台面长边（中位，%）。机位抖/切错实例都会抬高它
  · area               —— 锚点四边形面积（960 空间，按 960×540 归一，%）。远处小台子会很低

用法：
  python tbl50_lowconf.py --track /gemini/data-1/tbl50_human/tracks_all.json
"""
import argparse
import json

import numpy as np

FRAME_AREA = 960.0 * 540.0     # 960 宽对应的 16:9 面积，仅用于跨段可比的粗尺度


def quad_area(q):
    q = np.asarray(q, float)
    return abs(0.5 * ((q[:, 0] * np.roll(q[:, 1], -1)).sum()
                      - (np.roll(q[:, 0], -1) * q[:, 1]).sum()))


def long_side(q):
    q = np.asarray(q, float)
    return max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="/gemini/data-1/tbl50_human/tracks_all.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    T = json.load(open(a.track, encoding="utf-8"))
    rows = []
    for k in sorted(T, key=lambda x: int(x)):
        v = T[k]
        n = v.get("n") or 0
        frames = v.get("frames") or {}
        meta = dict(vid=int(k), n=n, ok=bool(v.get("ok")),
                    anchors=v.get("anchors"), sampled=v.get("sampled"),
                    max_gap=v.get("max_gap"), med_gap=v.get("med_gap"))
        # 锚点 = 无法从结果里反查，用「相邻帧四角不变的段首」近似：段边界就是被覆盖的起点
        # 这里不做反查，只用 meta + 全体帧的四边形统计。
        qs = [np.asarray(q, float) for q in frames.values()]
        areas = [quad_area(q) for q in qs]
        sides = [long_side(q) for q in qs]
        meta["area_pct_med"] = float(np.median(areas) / FRAME_AREA * 100) if areas else None
        meta["side_px_med"] = float(np.median(sides)) if sides else None
        # 面积离群：四边形面积超过本段中位 10 倍的帧占比。
        # 实测 v38 有 32%、v51 有 15% 的帧属于这种——四角飞到画面外，
        # 而 v37（另一个坏段）是 0%，说明它不是"坏段检测器"，只说明输出在漂。
        if areas:
            am = float(np.median(areas))
            meta["area_p90_over_p10"] = float(np.percentile(areas, 90) / max(np.percentile(areas, 10), 1e-6))
            meta["area_outlier_frac"] = float(np.mean([a > 10 * am for a in areas])) if am > 0 else 0.0
        else:
            meta["area_p90_over_p10"] = None
            meta["area_outlier_frac"] = None
        # 帧间四角抖动：只在「复制同一锚点」的相邻帧上应当是 0；
        # 有变化的地方说明在插值或换锚。按长边归一后可跨段比。
        jumps = []
        for i in range(1, len(qs)):
            if sides[i] > 1e-6:
                jumps.append(float(np.mean(np.linalg.norm(qs[i] - qs[i - 1], axis=1)) / sides[i] * 100))
        meta["jump_pct_med"] = float(np.median(jumps)) if jumps else None
        meta["jump_pct_p99"] = float(np.percentile(jumps, 99)) if jumps else None
        rows.append(meta)

    print("%-4s %7s %5s %7s %8s %8s %8s %9s %11s" % (
        "vid", "n", "ok", "anchor", "max/span", "area%", "side_px", "outlier%", "p90/p10"))
    for r in rows:
        span = r["n"] or 1
        print("%-4s %7d %5s %7s %8s %8.2f %8.0f %8s %11s" % (
            r["vid"], r["n"], "Y" if r["ok"] else "N", r["anchors"],
            "%.0f%%" % (100.0 * (r["max_gap"] or 0) / span) if r["ok"] else "-",
            r["area_pct_med"] or 0, r["side_px_med"] or 0,
            "%.0f%%" % (100.0 * (r["area_outlier_frac"] or 0)) if r["ok"] else "-",
            "%.1f" % (r["area_p90_over_p10"] or 0) if r["ok"] else "-"))

    # ---- 只报告，不改输出：把「明确能说不合格」的两类单独列出来 ----
    print("\n== 低把握候选（只按跟踪结果本身能判定的两类）")
    hard = [r for r in rows if not r["ok"]]
    if hard:
        print("  ① 整段没有合格锚点（产品必须进 /edge）：%s"
              % ", ".join("v%d" % r["vid"] for r in hard))
    warn = []
    for r in rows:
        if not r["ok"]:
            continue
        span = r["n"] or 1
        reasons = []
        if (r["anchors"] or 0) <= 6:
            reasons.append("锚≤6")
        if (r["max_gap"] or 0) > 0.15 * span:
            reasons.append("最大缺口>15%时长")
        if (r["area_outlier_frac"] or 0) > 0.05:
            reasons.append("面积离群帧>5%")
        if reasons:
            warn.append((r, reasons))
    for r, rs in warn:
        print("  ② v%-4d %s" % (r["vid"], "、".join(rs)))
    print("  共 %d 段候选（%d 段无锚点 + %d 段覆盖/稳定性可疑）"
          % (len(hard) + len(warn), len(hard), len(warn)))
    if a.out:
        json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("LOWCONF_OK → %s" % a.out)


if __name__ == "__main__":
    main()
