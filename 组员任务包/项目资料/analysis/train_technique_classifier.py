#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
技术动作识别器训练(经典机器学习,不是深度学习——数据量决定的诚实选择)。

数据: reference_analysis/<技术>/ 里所有已分析视频,每次挥拍一个样本,
      标签 = 所在技术子集名。有球轨迹CSV的自动剔除假挥拍。
模型: RandomForest(对小样本稳、可解释特征重要性、无需调参狂魔)。
验证: **GroupKFold 按视频分组**——同一视频的挥拍不允许同时出现在训练和
      验证集(否则模型背视频背景就能作弊,准确率虚高)。

只训练样本量足够的类(默认 ≥40 拍),王老师 N=1 的单示范类不参与
(它们的正确角色是 DTW 模板,不是分类训练数据)。

用法:
    python train_technique_classifier.py [--min-strokes 40]
输出:
    analysis/models/technique_clf.joblib (模型+特征名+类名+填补中位数)
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from stroke_features import extract_strokes, impute, FEATURE_NAMES  # noqa: E402
from video_dedup import canonical_id, is_canonical  # noqa: E402
from excluded_videos import is_excluded  # noqa: E402

ROOT = P.under("reference_analysis")
# 非"单一技术"的子集不能当类别: wang_all(档案) + students/lessons/matches
# (这些是"来源"文件夹,里面混着多种技术的挥拍,拿子集名当标签是错的)
EXCLUDE_SUBSETS = {"wang_all", "students", "lessons", "matches"}


def ambiguous_videos():
    """找出**同时被归入多个技术目录**的视频 → 它们的文件夹标签不可信。

    实测(2026-08-29): 技术目录里 42 段独立视频有 14 段(33%)同时挂在两个
    技术下面;其中"正手攻球"目录的 14 段**全部**如此,"反手推挡"19 段里 13 段
    如此,最常见的矛盾组合正是 反手推挡+正手攻球 —— 而混淆矩阵里错得最多的
    也正是这两类。等于一直在教模型"同一段画面既是A又是B",标签自相矛盾,
    再多素材也学不出来。这类视频的文件夹标签一律不作数(有人工标注的另说)。
    """
    from collections import defaultdict
    subs_of = defaultdict(set)
    for sub in sorted(os.listdir(ROOT)):
        sub_dir = os.path.join(ROOT, sub)
        if not os.path.isdir(sub_dir) or sub in EXCLUDE_SUBSETS:
            continue
        for name in os.listdir(sub_dir):
            if os.path.isdir(os.path.join(sub_dir, name)):
                subs_of[canonical_id(name)].add(sub)
    return {v for v, s in subs_of.items() if len(s) > 1}


def harvest(drop_ambiguous=True):
    """遍历有标签子集 → (X, y, groups(视频id), 类分布)。

    分组用 **内容规范ID** 而不是文件名: 实测数据集里有 9 组内容完全相同、
    文件名不同的视频,按文件名分组会让同一段素材同时进训练集和验证集,
    跨视频准确率虚高(见 video_dedup.py)。

    drop_ambiguous: 剔除文件夹标签自相矛盾的视频(见 ambiguous_videos)。
    """
    X_all, y_all, g_all = [], [], []
    per_class = {}
    ambig = ambiguous_videos() if drop_ambiguous else set()
    n_ambig = 0
    for sub in sorted(os.listdir(ROOT)):
        sub_dir = os.path.join(ROOT, sub)
        if not os.path.isdir(sub_dir) or sub in EXCLUDE_SUBSETS:
            continue
        for vd in sorted(glob.glob(os.path.join(sub_dir, "*"))):
            if not os.path.isdir(vd):
                continue
            name = os.path.basename(vd)
            # 同一段素材的副本只取代表那份: 否则它的挥拍被计两次,
            # 该技术的样本量凭空翻倍,类别权重和基准都被带偏。
            if not is_canonical(name):
                continue
            if is_excluded(name):
                continue      # 素材层面不可用,见 excluded_videos.py
            if canonical_id(name) in ambig:
                n_ambig += 1
                continue
            ac = os.path.join(vd, f"{name}_angles.csv")
            if not os.path.exists(ac):
                cands = glob.glob(os.path.join(vd, "*_angles.csv"))
                ac = cands[0] if cands else None
            if not ac:
                continue
            bc = os.path.join(vd, f"{name}_ball.csv")
            try:
                X, times, fps = extract_strokes(ac, bc if os.path.exists(bc) else None)
            except Exception:
                continue
            if len(X) == 0:
                continue
            X_all.append(X)
            y_all += [sub] * len(X)
            g_all += [canonical_id(name)] * len(X)
            per_class[sub] = per_class.get(sub, 0) + len(X)
    if n_ambig:
        print(f"[文件夹标签自相矛盾] 剔除 {n_ambig} 个目录条目"
              f"({len(ambig)} 段视频同时挂在多个技术下,标签不作数;"
              "有人工标注的仍会从标注表进来)")
    if not X_all:
        sys.exit("[错误] 没有可用训练数据")
    return np.vstack(X_all), np.array(y_all), np.array(g_all), per_class


def main():
    ap = argparse.ArgumentParser(description="训练技术识别器")
    ap.add_argument("--min-strokes", type=int, default=40,
                    help="类最少挥拍数(不足的类不参与训练)")
    args = ap.parse_args()

    X, y, groups, per_class = harvest()
    print("各类挥拍样本:")
    for k, v in sorted(per_class.items(), key=lambda kv: -kv[1]):
        mark = "" if v >= args.min_strokes else "  <- 样本不足,不参与"
        print(f"  {k:<24}{v:>5}{mark}")

    keep = {k for k, v in per_class.items() if v >= args.min_strokes}
    if len(keep) < 2:
        sys.exit("[错误] 样本足够的类不足 2 个,无法训练分类器")
    m = np.isin(y, list(keep))
    X, y, groups = X[m], y[m], groups[m]
    X, medians = impute(X)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score, confusion_matrix

    clf = RandomForestClassifier(n_estimators=300, random_state=0,
                                 class_weight="balanced")
    n_videos = len(np.unique(groups))
    n_splits = min(5, n_videos)
    print(f"\n交叉验证: GroupKFold({n_splits}) 按视频分组 "
          f"({n_videos} 个视频, {len(X)} 拍, {len(keep)} 类)")
    pred = cross_val_predict(clf, X, y, groups=groups,
                             cv=GroupKFold(n_splits=n_splits))
    acc = accuracy_score(y, pred)
    classes = sorted(keep)
    cm = confusion_matrix(y, pred, labels=classes)
    print(f"\n跨视频准确率: {acc*100:.1f}%")
    print("混淆矩阵(行=真实, 列=预测):")
    print(f"{'':<24}" + "".join(f"{c[:14]:>16}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c:<24}" + "".join(f"{cm[i, j]:>16}" for j in range(len(classes))))

    clf.fit(X, y)
    imp = sorted(zip(FEATURE_NAMES, clf.feature_importances_),
                 key=lambda t: -t[1])
    print("\n特征重要性 Top5:")
    for name, w in imp[:5]:
        print(f"  {name:<20}{w:.3f}")

    import joblib
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "technique_clf.joblib")
    joblib.dump({"model": clf, "features": FEATURE_NAMES,
                 "classes": classes, "medians": medians,
                 "cv_accuracy": acc}, out)
    print(f"\n模型已存: {out}")
    print("⚠️ 诚实边界: 只认识上面列出的类;新技术/陌生视角的挥拍会被硬塞进"
          "最像的已知类——推理时看概率,低于阈值应标'不确定'。")


if __name__ == "__main__":
    main()
