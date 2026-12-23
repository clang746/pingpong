#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
建"标准挥拍模板库":每个识别类一条标准整段挥拍曲线 + 形状距离阈值。

模板来源(用户2026-07-13定:先王老师,后续并入你标"规范"的):
    1. 优先王老师该技术的单示范(wang_all 里,按定义是标准动作)
    2. 王老师没有该技术示范时(如反手推挡)→ 退用该技术参考库的"触球角度居中"拍,
       并诚实标注来源
    (将来: 把用户/教练标为"规范"的挥拍并入,取多条求代表模板)

阈值: 该技术参考库全部挥拍到模板的 DTW 形状距离,取 75 分位为"形状合格线"
      (超过=整段形状明显跑偏)。**待校准级**,教练确认后可收紧。

产出: analysis/models/swing_templates.pkl
    {technique: {"curve": (T,4)ndarray, "thresh": float, "source": str,
                 "view": str, "n_cohort": int}}

用法: python build_swing_templates.py
"""

import glob
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from swing_shape import all_strokes, swing_distance, CHANNELS  # noqa: E402
from build_dataset import TECH_RULES  # noqa: E402

RA = P.under("reference_analysis")
WANG = os.path.join(RA, "wang_all")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "models", "swing_templates.pkl")


def wang_tech(name):
    """王老师某视频原文件名 → 技术英文名(与 build_dataset 同规则)。"""
    for keys, slug, cn in TECH_RULES:
        if all(k in name for k in keys):
            return slug
    return None


def find_wang_template(technique):
    """在 wang_all 里找该技术的示范,返回其整段挥拍曲线(取最强那拍)。无则 None。"""
    import csv
    idx = os.path.join(WANG, "_index.csv")
    if not os.path.exists(idx):
        return None
    for r in csv.DictReader(open(idx, encoding="utf-8-sig")):
        if r.get("错误") or wang_tech(r.get("原文件名", "")) != technique:
            continue
        vd = os.path.join(WANG, r.get("安全名", ""))
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))
        if not ac:
            continue
        strokes = all_strokes(ac[0])
        if strokes:
            # 取触球肘角最接近该示范自身中位的一拍(代表性)
            els = np.array([s[1] for s in strokes])
            i = int(np.argmin(np.abs(els - np.median(els))))
            return strokes[i][2]  # 曲线
    return None


def cohort_median_template(technique):
    """退路: 该技术参考库里"触球角度居中"的一拍当模板。"""
    strokes = []
    for vd in sorted(glob.glob(os.path.join(RA, technique, "*"))):
        if not os.path.isdir(vd):
            continue
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))
        if ac:
            strokes += [(s[1], s[2]) for s in all_strokes(ac[0])]
    if not strokes:
        return None
    els = np.array([s[0] for s in strokes])
    i = int(np.argmin(np.abs(els - np.median(els))))
    return strokes[i][1]


def cohort_distances(technique, template):
    """该技术参考库全部挥拍到模板的形状距离(算阈值用)。"""
    ds = []
    for vd in sorted(glob.glob(os.path.join(RA, technique, "*"))):
        if not os.path.isdir(vd):
            continue
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))
        if not ac:
            continue
        for _, _, cur in all_strokes(ac[0]):
            d, _ = swing_distance(cur, template)
            if np.isfinite(d):
                ds.append(d)
    return np.array(ds)


def main():
    import joblib
    clf = joblib.load(os.path.join(os.path.dirname(OUT), "technique_clf.joblib"))
    classes = clf["classes"]

    templates = {}
    for tech in classes:
        cur = find_wang_template(tech)
        source = "王老师示范"
        if cur is None:
            cur = cohort_median_template(tech)
            source = "参考库中位(王老师无此示范)"
        if cur is None:
            print(f"[跳过] {tech}: 无可用模板")
            continue
        ds = cohort_distances(tech, cur)
        thresh = float(np.percentile(ds, 75)) if len(ds) else 3.0
        templates[tech] = {"curve": cur, "thresh": thresh, "source": source,
                           "n_cohort": len(ds)}
        print(f"{tech:<22} 模板={source:<26} 阈值={thresh:.3f} "
              f"(基于{len(ds)}拍)")

    with open(OUT, "wb") as f:
        pickle.dump(templates, f)
    print(f"\n模板库已存: {OUT}")
    print("⚠️ 阈值为待校准级(参考库75分位);教练确认标准动作后可收紧。"
          "用户标'规范'的挥拍将来并入以提升模板代表性。")


if __name__ == "__main__":
    main()
