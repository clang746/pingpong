#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关节角度规则引擎(原型)。

输入:
    1. OpenSim 逆向运动学输出的 .mot 关节角度文件(Pose2Sim 产出)
    2. 动作标准阈值登记表.xlsx(阈值表 sheet)
输出:
    每条阈值的检查结果:该关节在整段动作里的最小/均值/最大值,是否超出区间,
    以及超标的方向和幅度。打印 + 可存 CSV。

对应方案: Tier 1 规则判断。

阶段分段(v2 已接入):
    传入 --trc 文件时,自动用 stroke_segmentation 从手腕轨迹切分挥拍阶段,
    阈值表"阶段"列真正生效:
      引拍 / 挥拍加速 / 触球瞬间 / 随挥  → 只统计每次挥拍对应阶段的帧,逐拍判断
      准备姿势 / 还原 / 其他值           → 退回整段统计(并在详情里注明)
    不传 --trc 时与 v1 相同:整段统计。

仍未实现:
    - "两脚间距"这类非角度项需要 .trc 坐标计算,暂跳过。

用法:
    python rule_engine.py 角度文件.mot 阈值表.xlsx [--trc 文件.trc]
        [--racket-hand right] [--csv 输出.csv]
"""

import argparse
import sys

import numpy as np


# 中文测量项 -> (.mot 列基名, 是否分左右, 说明)
# 分左右的项会拼接 racket-hand 后缀 _r / _l
MEASUREMENT_MAP = {
    "肘关节角度": ("elbow_flex", True, "肘屈曲角"),
    "肩前屈角": ("arm_flex", True, "肩前屈"),
    "肩外展角": ("arm_add", True, "肩内收(负值=外展)"),
    "腕关节角度": ("wrist_flex", True, "腕屈曲"),
    "膝关节角度": ("knee_angle", True, "膝屈曲"),
    "髋关节角度": ("hip_flexion", True, "髋屈曲"),
    "躯干旋转角": ("pelvis_rotation", False, "骨盆/躯干轴向旋转"),
    "躯干前倾角": ("pelvis_tilt", False, "骨盆前后倾"),
}
# 需要 .trc 坐标、暂未实现的项
NOT_IMPLEMENTED = {"两脚间距"}


def parse_mot(path):
    """解析 OpenSim .mot 文件。返回 (列名 list, 数据 ndarray[帧, 列], 是否角度制)。"""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    in_degrees = True
    header_end = None
    for i, ln in enumerate(lines):
        low = ln.strip().lower()
        if low.startswith("indegrees"):
            in_degrees = low.endswith("yes")
        if low == "endheader":
            header_end = i
            break
    if header_end is None:
        sys.exit(f"[错误] 不是合法的 .mot 文件(找不到 endheader): {path}")

    col_names = lines[header_end + 1].split("\t")
    data = []
    for ln in lines[header_end + 2:]:
        if not ln.strip():
            continue
        data.append([float(x) for x in ln.split("\t")])
    return col_names, np.array(data), in_degrees


def load_thresholds(xlsx_path):
    """读阈值登记表的'阈值表' sheet。返回阈值行 list[dict]。跳过示例行(备注含'示例')。"""
    from openpyxl import load_workbook
    wb = load_workbook(xlsx_path, data_only=True)
    ws = wb["阈值表"] if "阈值表" in wb.sheetnames else wb[wb.sheetnames[-1]]
    rows = list(ws.iter_rows(values_only=True))
    header = rows[0]
    idx = {name: i for i, name in enumerate(header)}
    need = ["动作名称", "阶段", "关节/测量项", "最小值(°)", "最大值(°)", "重要程度"]
    for n in need:
        if n not in idx:
            sys.exit(f"[错误] 阈值表缺少列: {n}")

    out = []
    for r in rows[1:]:
        item = r[idx["关节/测量项"]]
        if item is None:
            continue
        note = str(r[idx["备注/原话"]]) if "备注/原话" in idx and r[idx["备注/原话"]] else ""
        if "示例" in note:
            continue
        vmin, vmax = r[idx["最小值(°)"]], r[idx["最大值(°)"]]
        if vmin is None or vmax is None:
            continue
        out.append({
            "动作": r[idx["动作名称"]], "阶段": r[idx["阶段"]],
            "测量项": item, "min": float(vmin), "max": float(vmax),
            "重要": r[idx["重要程度"]] or "参考",
        })
    return out


def resolve_column(item, racket_hand, col_names):
    """把中文测量项解析成 .mot 里的实际列名。返回 (列名 or None, 提示)。"""
    if item in NOT_IMPLEMENTED:
        return None, "需要 .trc 坐标,暂未实现"
    if item not in MEASUREMENT_MAP:
        return None, f"未知测量项(未在映射表中): {item}"
    base, sided, _ = MEASUREMENT_MAP[item]
    col = f"{base}_{'r' if racket_hand == 'right' else 'l'}" if sided else base
    if col not in col_names:
        return None, f"该 .mot 文件里没有列 '{col}'"
    return col, ""


PHASE_NAMES = {"引拍", "挥拍加速", "触球瞬间", "随挥"}


def _check_series(series, t):
    """对一段角度序列做区间判定。返回 (超标?, lo, hi, 说明片段)。"""
    lo, hi = float(np.nanmin(series)), float(np.nanmax(series))
    below, above = lo < t["min"], hi > t["max"]
    parts = []
    if below:
        parts.append(f"最低 {lo:.1f}° < 下限 {t['min']:.0f}°")
    if above:
        parts.append(f"最高 {hi:.1f}° > 上限 {t['max']:.0f}°")
    return (below or above), lo, hi, "; ".join(parts)


def evaluate(mot_path, xlsx_path, racket_hand="right", trc_path=None):
    col_names, data, in_deg = parse_mot(mot_path)
    if not in_deg:
        print("[警告] .mot 为弧度制,结果将按弧度显示(通常应为角度制)。")
    thresholds = load_thresholds(xlsx_path)
    if not thresholds:
        print("[提示] 阈值表里没有有效阈值行(只有示例/空行)。")
        print("       这是正常的——阈值需要从文献/参考库/教练确认逐步填入。")
        print("       现在用内置演示阈值证明引擎逻辑可用。\n")
        thresholds = _demo_thresholds()

    # 有 .trc 时做挥拍分段,阈值的"阶段"列才能生效
    strokes = None
    if trc_path:
        from stroke_segmentation import read_trc_marker, segment_strokes
        marker = "RWrist" if racket_hand == "right" else "LWrist"
        xyz, fps = read_trc_marker(trc_path, marker)
        strokes, _, _ = segment_strokes(xyz, fps)
        print(f"[分段] 从 {marker} 轨迹检出 {len(strokes)} 次挥拍\n")

    col_idx = {n: i for i, n in enumerate(col_names)}
    n_frames = data.shape[0]
    results = []
    for t in thresholds:
        col, hint = resolve_column(t["测量项"], racket_hand, col_names)
        if col is None:
            results.append({**t, "状态": "跳过", "详情": hint})
            continue
        series_full = data[:, col_idx[col]]

        phase = t.get("阶段")
        if strokes and phase in PHASE_NAMES:
            # 逐拍取该阶段的帧窗判断
            bad_strokes, worst = [], None
            for si, s in enumerate(strokes, 1):
                mask = s["phase_masks"][phase][:n_frames]
                if len(mask) < n_frames:
                    mask = np.pad(mask, (0, n_frames - len(mask)))
                seg = series_full[mask]
                if seg.size == 0:
                    continue
                bad, lo, hi, txt = _check_series(seg, t)
                if bad:
                    bad_strokes.append(si)
                    if worst is None or len(txt) > 0:
                        worst = f"第{si}拍 {txt}"
            n_str = len(strokes)
            if not bad_strokes:
                status = "合格"
                detail = f"{n_str} 拍的[{phase}]阶段全部在标准内"
            else:
                status = "超标"
                detail = (f"{len(bad_strokes)}/{n_str} 拍在[{phase}]阶段超标"
                          f"(第{','.join(map(str, bad_strokes))}拍); 最严重: {worst}")
            results.append({**t, "列": col, "状态": status, "详情": detail,
                            "超标拍数": len(bad_strokes), "总拍数": n_str})
        else:
            bad, lo, hi, txt = _check_series(series_full, t)
            note = "(整段统计)" if not (strokes and phase in PHASE_NAMES) else ""
            if strokes is None and phase in PHASE_NAMES:
                note = "(整段统计——未提供 .trc,无法按阶段判断)"
            status = "超标" if bad else "合格"
            detail = (txt if bad else f"范围[{lo:.1f}, {hi:.1f}]° 在标准内") + note
            results.append({**t, "列": col, "min值": lo, "max值": hi,
                            "均值": float(np.nanmean(series_full)),
                            "状态": status, "详情": detail})
    return results


def _demo_thresholds():
    """内置演示阈值(当真实阈值表还没填时,用来证明引擎逻辑)。
    混合"分阶段"和"整段"两类,覆盖两条代码路径。"""
    return [
        {"动作": "演示", "阶段": "触球瞬间", "测量项": "肘关节角度", "min": 20, "max": 90, "重要": "核心"},
        {"动作": "演示", "阶段": "引拍", "测量项": "肩前屈角", "min": 0, "max": 60, "重要": "重要"},
        {"动作": "演示", "阶段": "随挥", "测量项": "膝关节角度", "min": 5, "max": 45, "重要": "参考"},
        {"动作": "演示", "阶段": "整段", "测量项": "躯干旋转角", "min": -60, "max": 60, "重要": "核心"},
        {"动作": "演示", "阶段": "触球瞬间", "测量项": "两脚间距", "min": 30, "max": 60, "重要": "参考"},
    ]


def print_report(results, racket_hand):
    order = {"超标": 0, "合格": 1, "跳过": 2}
    imp = {"核心": 0, "重要": 1, "参考": 2}
    results = sorted(results, key=lambda r: (order.get(r["状态"], 9),
                                             imp.get(r.get("重要"), 9)))
    print("=" * 70)
    print(f"关节角度规则检查报告  (持拍手: {racket_hand})")
    print("=" * 70)
    icon = {"超标": "❌", "合格": "✅", "跳过": "⏭️"}
    for r in results:
        mark = icon.get(r["状态"], "  ")
        phase = f"/{r['阶段']}" if r.get("阶段") else ""
        print(f"{mark} [{r['状态']}] {r['动作']}{phase} · {r['测量项']} ({r.get('重要')})")
        print(f"     {r['详情']}")
    n_bad = sum(1 for r in results if r["状态"] == "超标")
    n_core_bad = sum(1 for r in results if r["状态"] == "超标" and r.get("重要") == "核心")
    print("-" * 70)
    print(f"合计: {len(results)} 项检查, {n_bad} 项超标(其中核心 {n_core_bad} 项)")


def main():
    ap = argparse.ArgumentParser(description="关节角度规则引擎")
    ap.add_argument("mot", help="OpenSim .mot 关节角度文件")
    ap.add_argument("xlsx", help="动作标准阈值登记表.xlsx")
    ap.add_argument("--trc", default=None,
                    help=".trc 3D 坐标文件(提供后按挥拍阶段判断)")
    ap.add_argument("--racket-hand", choices=["right", "left"], default="right",
                    help="持拍手(默认 right)")
    ap.add_argument("--csv", default=None, help="把结果另存为 CSV")
    args = ap.parse_args()

    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    results = evaluate(args.mot, args.xlsx, args.racket_hand, trc_path=args.trc)
    print_report(results, args.racket_hand)

    if args.csv:
        import csv
        keys = ["动作", "阶段", "测量项", "重要", "列", "min", "max",
                "min值", "max值", "均值", "状态", "详情"]
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
        print(f"\n结果已存: {args.csv}")


if __name__ == "__main__":
    main()
