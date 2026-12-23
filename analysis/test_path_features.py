#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对照实验:加了挥拍轨迹特征之后,技术识别到底有没有变好?

只在**已经重跑出轨迹坐标**的视频上比,同一批数据、同一套交叉验证,
唯一变量是特征集:
    A 组 = 现有 15 个关节角度统计特征
    B 组 = A + 10 个轨迹形状特征
两组都按内容规范ID做 GroupKFold(重复素材不会同时进训练和验证)。

为什么要单独做这个对照:
    直接在全量上加特征然后看总分,分不清是特征起了作用还是数据变了。
    固定数据、只换特征,才能把功劳/锅算清楚。

用法:
    python test_path_features.py [--min-strokes 10]
"""

import argparse
import glob
import os
import sys
from collections import Counter

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from stroke_features import extract_strokes, impute, FEATURE_NAMES  # noqa: E402
from swing_path_features import (extract_path, has_path_columns,  # noqa: E402
                                 PATH_FEATURE_NAMES)
from compare_to_reference import read_angle_csv  # noqa: E402
from video_dedup import canonical_id, is_canonical  # noqa: E402
from technique_taxonomy import SLUG2CN  # noqa: E402
from excluded_videos import is_excluded  # noqa: E402

RA = P.under("reference_analysis")
SOURCE_ONLY = {"wang_all", "students", "lessons", "matches"}


LABEL_TOOL_CSV = os.path.join(P.LABEL_TOOL, "标注结果.csv")
BATCH_SHEET = os.path.join(P.LABEL_BATCH, "标注表.csv")


def user_labels():
    """人工标注: 视频名 → {秒: slug}。文件夹标签实测 33% 自相矛盾,不可作真值。

    三个来源:
      ① 逐拍标注工具(标注工具\\标注结果.csv) —— 时间点是秒的小数,最精确
      ② 待打分\\打分表.csv —— 由"改文件夹名"式整段标注填的
      ③ matches/students 的 _label_queue.csv —— 更早的逐拍队列
    """
    import csv
    from collections import defaultdict
    from technique_taxonomy import CN2SLUG, NOT_A_STROKE
    import retrain_with_labels as rt
    out = defaultdict(dict)
    srcs = [rt.SCORING_SHEET, LABEL_TOOL_CSV, BATCH_SHEET]
    srcs += [os.path.join(RA, s, "_label_queue.csv") for s in ("matches",
                                                               "students")]
    for p in srcs:
        for r in rt.read_any(p):
            cn = (r.get("动作类型") or "").strip()
            v = (r.get("视频文件名") or "").strip()
            if is_excluded(v):
                continue      # 素材层面不可用,见 excluded_videos.py
            # 标注工具存的是秒(小数);旧表存的是 分:秒
            sec = r.get("时间点秒")
            try:
                sec = float(sec) if sec not in (None, "") else None
            except ValueError:
                sec = None
            if sec is None:
                sec = rt.parse_sec(r.get("时间点(分:秒)", ""))
            if v and sec is not None and cn and cn not in NOT_A_STROKE \
                    and cn in CN2SLUG:
                out[v][sec] = CN2SLUG[cn]
    return out


def collect():
    """收集**已有轨迹列**的视频 → (X_angle, X_path, y, g)。

    真值一律用**人工标注**,不用文件夹名: 实测 42 段视频里 14 段同时挂在
    多个技术目录下(正手攻球目录的 14 段全部如此),拿文件夹当真值等于
    用一份自相矛盾的答案去评分,对照结果不可信。
    """
    ulab = user_labels()
    Xa, Xp, y, g = [], [], [], []
    n_vid = n_skip_old = n_nolabel = 0
    seen = set()
    for sub in sorted(os.listdir(RA)):
        d = os.path.join(RA, sub)
        if not os.path.isdir(d) or sub in SOURCE_ONLY:
            continue
        for vd in sorted(glob.glob(os.path.join(d, "*"))):
            if not os.path.isdir(vd):
                continue
            name = os.path.basename(vd)
            if not is_canonical(name) or name in seen:
                continue
            ac = glob.glob(os.path.join(vd, "*_angles.csv"))
            if not ac:
                continue
            try:
                cols = read_angle_csv(ac[0])
            except Exception:
                continue
            if not has_path_columns(cols):
                n_skip_old += 1
                continue
            lab = ulab.get(name)
            if not lab:
                n_nolabel += 1
                continue
            seen.add(name)
            bc = os.path.join(vd, f"{name}_ball.csv")
            bc = bc if os.path.exists(bc) else None
            try:
                A, ta, _ = extract_strokes(ac[0], bc)
                P, tp, _ = extract_path(ac[0], bc)
            except Exception:
                continue
            if len(A) == 0 or len(A) != len(P):
                continue
            secs = np.array(sorted(lab))
            n_used = 0
            for i, t in enumerate(ta):
                j = int(np.argmin(np.abs(secs - t)))
                if abs(secs[j] - t) > 1.5:
                    continue        # 这一拍没有人工标注,不猜
                Xa.append(A[i])
                Xp.append(P[i])
                y.append(lab[secs[j]])
                g.append(canonical_id(name))
                n_used += 1
            if n_used:
                n_vid += 1
    if not Xa:
        return None
    return (np.vstack(Xa), np.vstack(Xp), np.array(y), np.array(g),
            n_vid, n_skip_old, n_nolabel)


def main():
    ap = argparse.ArgumentParser(description="轨迹特征对照实验")
    ap.add_argument("--min-strokes", type=int, default=10)
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score, confusion_matrix

    got = collect()
    print("=" * 74)
    print("对照实验:关节角度特征  vs  角度+轨迹特征")
    print("=" * 74)
    if not got:
        sys.exit("还没有任何视频带轨迹坐标列。先跑:\n"
                 "  python batch_reference.py <视频目录> --out <分析目录> --force")
    Xa, Xp, y, g, n_vid, n_old, n_nolab = got
    print(f"参与对照: {n_vid} 段视频 / {len(y)} 拍")
    print(f"  真值用**人工标注**(文件夹标签 33% 自相矛盾,不能当真值)")
    print(f"  仍是老格式没轨迹列: {n_old} 段(需 --force 重跑才能加入)")
    print(f"  有轨迹列但没有人工标注: {n_nolab} 段")

    cnt = Counter(y)
    vids = {k: len({g[i] for i in range(len(y)) if y[i] == k}) for k in cnt}
    keep = {k for k, v in cnt.items()
            if v >= args.min_strokes and vids[k] >= 2}
    print(f"\n参与类别(≥{args.min_strokes}拍 且 ≥2段视频):")
    for k, v in cnt.most_common():
        mark = "✅" if k in keep else "✗"
        print(f"   {mark} {SLUG2CN.get(k, k):<12}{v:>4}拍/{vids[k]:>2}段")
    if len(keep) < 2:
        sys.exit("\n参与类别不足 2 个,等更多视频重跑完再来对照。")

    m = np.isin(y, list(keep))
    Xa, Xp, y, g = Xa[m], Xp[m], y[m], g[m]
    ngrp = len(np.unique(g))
    if ngrp < 2:
        sys.exit("独立视频不足 2 段,做不了跨视频验证。")

    def run(X, tag):
        Xi, _ = impute(X)
        clf = RandomForestClassifier(n_estimators=300, random_state=0,
                                     class_weight="balanced")
        pred = cross_val_predict(clf, Xi, y, groups=g,
                                 cv=GroupKFold(min(5, ngrp)))
        acc = accuracy_score(y, pred)
        print(f"\n{tag}: 跨视频准确率 {acc*100:.1f}%")
        classes = sorted(keep)
        for c in classes:
            idx = y == c
            print(f"    {SLUG2CN.get(c, c):<12}{accuracy_score(y[idx], pred[idx])*100:>5.0f}%"
                  f"  (n={int(idx.sum())})")
        return acc, pred

    chance = max(Counter(y).values()) / len(y)
    print(f"\n瞎猜基线: {chance*100:.1f}%")
    acc_a, _ = run(Xa, "A 组 · 只用关节角度特征(现状)")
    acc_b, pred_b = run(np.hstack([Xa, Xp]), "B 组 · 角度 + 轨迹特征")

    print("\n" + "=" * 74)
    d = (acc_b - acc_a) * 100
    print(f"结论: 加轨迹特征后 {d:+.1f} 个百分点")
    if d >= 5:
        print("  ✅ 提升明显 —— 值得把全部视频重跑一遍补上轨迹坐标。")
    elif d >= 2:
        print("  ○ 有提升但不大 —— 可以做,但别指望它单独解决问题。")
    else:
        print("  ⚠️ 没有实质提升 —— 轨迹特征在这批数据上没帮上忙,\n"
              "     不要为它付全量重跑的代价,换思路。")

    # 轨迹特征各自的重要性(看是哪几个在起作用)
    Xi, _ = impute(np.hstack([Xa, Xp]))
    clf = RandomForestClassifier(n_estimators=300, random_state=0,
                                 class_weight="balanced").fit(Xi, y)
    names = list(FEATURE_NAMES) + list(PATH_FEATURE_NAMES)
    imp = sorted(zip(names, clf.feature_importances_), key=lambda t: -t[1])
    print("\n特征重要性 Top10(★ = 新增的轨迹特征):")
    for nme, w in imp[:10]:
        star = "★" if nme in PATH_FEATURE_NAMES else " "
        print(f"  {star} {nme:<24}{w:.3f}")
    share = sum(w for nme, w in imp if nme in PATH_FEATURE_NAMES)
    print(f"\n轨迹特征合计占重要性 {share*100:.0f}%"
          f"(占特征数 {len(PATH_FEATURE_NAMES)/len(names)*100:.0f}%)")


if __name__ == "__main__":
    main()
