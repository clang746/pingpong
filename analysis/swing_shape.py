#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
挥拍"整段形状"判断(连续性,不是单帧)。

动机(用户2026-07-13指出): 规范性只看触球一瞬的肘角,会漏掉"触球角度对、
但引拍/随挥不对"的错误。判断标准性必须看**整个挥拍过程的曲线形状**。

做法: 取触球前后 ±0.5s 的多关节角度曲线(肘/肩/膝/躯干),z标准化后用 DTW
      和"标准模板"整条对齐比较,得到一个形状距离——距离小=整段像标准动作。
      DTW 天然处理挥拍快慢不同(先对齐再比形状)。

与单帧判断的关系: 两者互补——
    触球肘角     = 关键瞬间对不对(单点,快)
    整段DTW距离  = 整个过程像不像(连续,抓单点漏掉的)
    只有两者都过,才算真"标准"。

演示: python swing_shape.py --demo forehand_drive
      拿组内一条挥拍当模板,扫描其余挥拍,找出"触球角度达标、但整段形状明显跑偏"
      的挥拍——正是单帧判断会漏、连续性判断能抓的那些。
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from compare_to_reference import (read_angle_csv, find_contacts, infer_fps,
                                  contact_angle)  # noqa: E402
from dtw_compare import compare_stroke  # noqa: E402

CHANNELS = ["elbow_interior_deg", "shoulder_deg", "knee_interior_deg",
            "trunk_lean_deg"]


def _clean(x):
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if ok.sum() < 3:
        return None
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def swing_curve(cols, contact, fps, half_win_s=0.5):
    """取一次挥拍触球前后 ±half_win 的多关节曲线 (T, C)。任一通道缺失过多→None。"""
    hw = int(half_win_s * fps)
    a, b = max(0, contact - hw), contact + hw + 1
    chans = []
    for c in CHANNELS:
        seg = _clean(cols[c][a:b])
        if seg is None or len(seg) < 8:
            return None
        chans.append(seg)
    L = min(len(s) for s in chans)
    return np.column_stack([s[:L] for s in chans])


def swing_distance(curve, template):
    """整段挥拍曲线 vs 模板 的 DTW 距离(越小越像)。"""
    res = compare_stroke(curve, template, CHANNELS)
    return res["overall_dist"], res["worst_feature"]


_TEMPLATES = None


def load_templates():
    """加载标准挥拍模板库(build_swing_templates.py 产出)。缺失返回 {}。"""
    global _TEMPLATES
    if _TEMPLATES is None:
        import pickle
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "models", "swing_templates.pkl")
        _TEMPLATES = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    return _TEMPLATES


def judge_shape(cols, contact, fps, technique):
    """整段挥拍形状判定。返回 dict 或 None(无模板/曲线不可用)。
        {shape_ok, dist, thresh, worst_joint(中文), source}
    """
    templates = load_templates()
    t = templates.get(technique)
    if t is None:
        return None
    cur = swing_curve(cols, contact, fps)
    if cur is None:
        return None
    d, worst = swing_distance(cur, t["curve"])
    if not np.isfinite(d):
        return None
    wcn = {"elbow_interior_deg": "肘", "shoulder_deg": "肩",
           "knee_interior_deg": "膝", "trunk_lean_deg": "躯干"}.get(worst, worst)
    return {"shape_ok": bool(d <= t["thresh"]), "dist": round(d, 3),
            "thresh": round(t["thresh"], 3), "worst_joint": wcn,
            "source": t.get("source", "")}


def all_strokes(angle_csv):
    """返回该视频每次挥拍的 (触球帧, 触球肘角, 整段曲线)。"""
    cols = read_angle_csv(angle_csv)
    fps = infer_fps(cols)
    out = []
    for c in find_contacts(cols["wrist_speed_px_s"], fps):
        el = contact_angle(cols["elbow_interior_deg"], c)
        cur = swing_curve(cols, c, fps)
        if cur is not None and not np.isnan(el):
            out.append((c / fps, float(el), cur))
    return out


def demo(subset):
    RA = P.under("reference_analysis")
    vids = sorted(glob.glob(os.path.join(RA, subset, "*")))
    strokes = []
    for vd in vids:
        if not os.path.isdir(vd):
            continue
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))
        if ac:
            for t, el, cur in all_strokes(ac[0]):
                strokes.append((os.path.basename(vd), t, el, cur))
    if len(strokes) < 10:
        sys.exit("样本太少")

    # 用"触球肘角最接近组内中位"的挥拍当"标准模板"
    els = np.array([s[2] for s in strokes])
    center = float(np.median(els))
    tmpl_i = int(np.argmin(np.abs(els - center)))
    template = strokes[tmpl_i][3]
    print("=" * 68)
    print(f"连续性判断演示 — {subset}  (共 {len(strokes)} 拍)")
    print(f"标准模板: 触球肘角={strokes[tmpl_i][2]:.0f}°(取组内中位)")
    print("=" * 68)

    # 每拍算: 触球角度偏差(单帧) + 整段DTW距离(连续)
    rows = []
    for name, t, el, cur in strokes:
        d, worst = swing_distance(cur, template)
        rows.append((name, t, el, abs(el - center), d, worst))

    dvals = np.array([r[4] for r in rows if np.isfinite(r[4])])
    dhi = np.percentile(dvals, 75)  # 形状距离偏大的门槛

    # 关键: 找"触球角度达标(≤12°) 但 整段形状明显跑偏(距离>75分位)"的拍
    caught = [r for r in rows if r[3] <= 12 and np.isfinite(r[4]) and r[4] > dhi]
    caught.sort(key=lambda r: -r[4])
    print(f"\n【单帧会放过、连续性能抓住】的挥拍(触球角度达标但整段形状跑偏):")
    print(f"共 {len(caught)} 拍。前 8 例:")
    print(f"{'视频':<24}{'时间':>6}{'触球肘角':>8}{'角度偏差':>8}{'整段形状距离':>12}{'最不像':>10}")
    for name, t, el, adev, d, worst in caught[:8]:
        wcn = {"elbow_interior_deg": "肘", "shoulder_deg": "肩",
               "knee_interior_deg": "膝", "trunk_lean_deg": "躯干"}.get(worst, worst)
        print(f"{name[:22]:<24}{t:>5.1f}s{el:>7.0f}°{adev:>7.0f}°{d:>12.3f}{wcn:>10}")
    print("-" * 68)
    print("解读: 这些拍若只看触球肘角都会判'合格',但整段挥拍曲线和标准差得远")
    print("      (最不像的关节已列出)。这正是你说的——单帧会犯错,连续性才可靠。")
    print(f"\n形状距离分布: 中位 {np.median(dvals):.3f}, 75分位 {dhi:.3f}, "
          f"最大 {dvals.max():.3f}")


def main():
    ap = argparse.ArgumentParser(description="挥拍整段形状(连续性)判断")
    ap.add_argument("--demo", default=None, help="子集名,演示连续性抓到单帧漏掉的错误")
    args = ap.parse_args()
    if args.demo:
        demo(args.demo)
    else:
        ap.error("目前提供 --demo <子集>;正式接入诊断见后续")


if __name__ == "__main__":
    main()
