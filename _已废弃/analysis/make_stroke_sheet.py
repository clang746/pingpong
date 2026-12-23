#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把某子集的 _label_queue.csv 升级为"全量逐拍标注表":
    - **每一拍都进表**(含模型已识别的,不只"不确定"的)——你可复核纠错
    - 保留你已填的标注(按 视频+秒数 匹配,兼容 Excel 改过的时间格式/GBK编码)
    - 每行带 关键帧图路径,和 stroke_keyframes/ 里的图一一对应

只读角度CSV做识别(不跑姿态,秒级);写 utf-8-sig(Excel 中文正常打开)。

用法:
    python make_stroke_sheet.py matches
    python make_stroke_sheet.py students
"""

import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stroke_features import extract_strokes, impute  # noqa: E402
from classify_strokes import load_baseline  # noqa: E402

ROOT = r"E:\pingpong_data\reference_analysis"
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "models", "technique_clf.joblib")
CONF = 0.65
TOL = 15.0

# 输出列(参考列在前给你看,标注列在后给你填)
# "关键帧#" = 该视频 stroke_keyframes 文件夹里 stroke_XXX_*.jpg 的序号(如 043),
# 配合"视频文件名"列即可定位图,不再塞整条长路径
COLS = ["视频文件名", "时间点(分:秒)", "关键帧#", "模型识别", "置信度",
        "系统评判", "动作类型", "动作是否规范", "缺陷类型", "备注"]
# 从旧表继承的用户标注列
USER_COLS = ["动作类型", "动作是否规范", "缺陷类型", "备注"]


def read_any(path):
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            with open(path, encoding=enc) as f:
                return list(csv.DictReader(f))
        except (UnicodeDecodeError, LookupError):
            continue
    return []


def parse_sec(s):
    """'0:02' / '00:38' / '38' → 秒(int)。解析失败返回 None。"""
    s = str(s).strip()
    if not s:
        return None
    m = re.match(r"(\d+):(\d+)", s)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def fmt_time(t):
    return f"{int(t//60):02d}:{int(t%60):02d}"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("subset")
    ap.add_argument("--prior", default=None,
                    help="从哪个文件读已填标注(默认 _label_queue.csv;可指向干净备份)")
    ap.add_argument("--out", default=None,
                    help="输出文件名(默认覆盖 _label_queue.csv,占用则退到 _stroke_sheet.csv)")
    a = ap.parse_args()
    subset = a.subset
    sub_dir = os.path.join(ROOT, subset)

    # 1) 载入已有标注 → {(video, sec): {用户列}}
    old_path = a.prior or os.path.join(sub_dir, "_label_queue.csv")
    prior = {}
    n_prior = 0
    for r in read_any(old_path):
        v = r.get("视频文件名", "").strip()
        sec = parse_sec(r.get("时间点(分:秒)", ""))
        if v and sec is not None and any(r.get(c, "").strip() for c in USER_COLS
                                         if c != "备注"):
            prior[(v, sec)] = {c: r.get(c, "") for c in USER_COLS}
            n_prior += 1
    print(f"从旧表继承 {n_prior} 条已填标注")

    # 2) 载入模型
    import joblib
    bundle = joblib.load(MODEL)
    clf, classes, medians = bundle["model"], bundle["classes"], bundle["medians"]
    baselines = {c: load_baseline(c) for c in classes}

    # 3) 逐视频重算所有拍
    rows = []
    n_matched = 0
    for vd in sorted(glob.glob(os.path.join(sub_dir, "*"))):
        if not os.path.isdir(vd):
            continue
        name = os.path.basename(vd)
        ac = glob.glob(os.path.join(vd, "*_angles.csv"))
        if not ac:
            continue
        bc = os.path.join(vd, f"{name}_ball.csv")
        try:
            X, times, fps = extract_strokes(ac[0],
                                            bc if os.path.exists(bc) else None)
        except Exception:
            continue
        if len(X) == 0:
            continue
        elbow = X[:, 0].copy()
        Xi, _ = impute(X, medians)
        proba = clf.predict_proba(Xi)
        for k in range(len(X)):
            p = proba[k]
            j = int(np.argmax(p))
            tech, conf = classes[j], float(p[j])
            el = float(elbow[k]) if not np.isnan(elbow[k]) else None
            t = float(times[k])
            uncertain = conf < CONF
            verdict = "—"
            if not uncertain:
                b = baselines.get(tech)
                if b and el is not None:
                    mean, std, _, _ = b
                    dev = el - mean
                    if abs(dev) > max(40.0, 3.0 * min(std, 20.0)):
                        uncertain = True
                    elif abs(dev) <= TOL:
                        verdict = f"✅合格(肘{el:.0f}°/基准{mean:.0f}°)"
                    else:
                        d = "偏伸直" if dev > 0 else "偏屈"
                        verdict = f"⚠️{d}{abs(dev):.0f}°(肘{el:.0f}°)"
            model_txt = "不确定" if uncertain else tech
            row = {c: "" for c in COLS}
            row.update({
                "视频文件名": name, "时间点(分:秒)": fmt_time(t),
                "关键帧#": f"{k+1:03d}", "模型识别": model_txt,
                "置信度": f"{conf*100:.0f}%", "系统评判": verdict,
                "备注": "" if not uncertain else "模型没认出,请标",
            })
            row["_t"] = t  # 临时: 供一对一匹配
            rows.append(row)

    # 一对一回填: 每条旧标注只落到"同视频里时间最近且未被占用"的那一拍
    # (之前按±1s容差会把一个标注贴到相邻两拍上,导致错标)
    for (v, sec), labels in prior.items():
        cands = [r for r in rows if r["视频文件名"] == v and not r.get("_used")]
        if not cands:
            continue
        best = min(cands, key=lambda r: abs(r["_t"] - sec))
        if abs(best["_t"] - sec) <= 1.5:  # 最近拍也须在 1.5s 内,否则视为找不到
            for c in USER_COLS:
                if labels.get(c, "").strip():
                    best[c] = labels[c]
            best["_used"] = True
            n_matched += 1

    for r in rows:
        r.pop("_t", None)
        r.pop("_used", None)
    print(f"全量拍数 {len(rows)}，回填已标 {n_matched} 条(应≈{n_prior})")

    # 4) 写出(优先覆盖 _label_queue.csv;被占用则写 _stroke_sheet.csv)
    out = os.path.join(sub_dir, "_label_queue.csv")
    try:
        f = open(out, "w", newline="", encoding="utf-8-sig")
    except PermissionError:
        out = os.path.join(sub_dir, "_stroke_sheet.csv")
        f = open(out, "w", newline="", encoding="utf-8-sig")
        print("⚠️ _label_queue.csv 被占用(还开着?),改写到 _stroke_sheet.csv")
    with f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"已写: {out}")
    print("列顺序:参考列(图/模型识别/评判)在前,标注列(动作类型/是否规范)在后供你填")


if __name__ == "__main__":
    main()
