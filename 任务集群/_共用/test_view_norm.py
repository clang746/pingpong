# -*- coding: utf-8 -*-
"""便宜的机位补偿:场次内 z-score 归一化 / 差分特征。

## 为什么先试这个,而不是直接上 3D

同一动作从不同机位拍,特征值会变(角度是 3D 角的 2D 投影;躯干倾角相对画面
竖直方向量)。单目 3D 提升能从根上解决,但要装 torch + 权重,而且它最不可靠的
输出恰恰是全局朝向 —— 估错就等于把问题换个地方。

在花那个代价之前,先试两个零成本的想法:

  **z-score**:机位带来的主要是**系统性偏移**(这个机位下肘角普遍偏小),
  在同一场次内做标准化就把偏移抵消了。代价为零。

  **差分**:用"触球时肘角 − 引拍时肘角"代替绝对肘角。投影带来的偏置
  在相减时部分抵消,留下的是动作本身的变化量。

## 评估协议必须和基线完全一致

否则数字不可比。这里照搬 `train_technique_classifier`:
  - GroupKFold **按内容指纹分组**(不是文件名 —— 那会让重复视频泄漏)
  - 同一个随机森林
  - **必须和"瞎猜基线"比**,不能只看准确率(本项目栽过:
    68.9% 看着不低,但瞎猜就有 70.5%)

用法: python test_view_norm.py
"""

import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_technique_classifier as TC          # noqa: E402
from stroke_features import FEATURE_NAMES        # noqa: E402


# 差分特征:哪些量相减有意义。全是"同一关节在不同时刻",相减后
# 机位带来的投影偏置部分抵消。
DIFF_PAIRS = [
    ("elbow_contact", "elbow_start"),   # 引拍到触球,肘角变了多少
    ("elbow_max", "elbow_min"),         # 肘的活动范围(其实就是 rom,留着做对照)
    ("elbow_end", "elbow_contact"),     # 触球到随挥
    ("shoulder_contact", "shoulder_rom"),
    ("trunk_mean", "trunk_rom"),
]


def zscore_by_group(X, groups):
    """在每个场次内做 z-score。

    机位带来的是系统性偏移(这个机位下肘角普遍偏小几度),
    组内标准化正好把它消掉,而组内的相对差异 —— 也就是动作本身 —— 保留。

    组内样本太少(<4)时不做:那时的均值方差本身就是噪声,
    强行标准化只会把噪声放大。
    """
    X = np.asarray(X, dtype=float).copy()
    g = np.asarray(groups)
    for u in np.unique(g):
        m = (g == u)
        if m.sum() < 4:
            continue
        sub = X[m]
        mu = np.nanmean(sub, axis=0)
        sd = np.nanstd(sub, axis=0)
        sd[~np.isfinite(sd) | (sd < 1e-6)] = 1.0
        X[m] = (sub - mu) / sd
    return X


def add_diffs(X, names):
    """在原特征后面追加差分列。"""
    idx = {n: i for i, n in enumerate(names)}
    cols, new_names = [], list(names)
    for a, b in DIFF_PAIRS:
        if a in idx and b in idx:
            cols.append(X[:, idx[a]] - X[:, idx[b]])
            new_names.append("d_%s_%s" % (a, b))
    if not cols:
        return X, new_names
    return np.hstack([X, np.column_stack(cols)]), new_names


def evaluate(X, y, groups, tag, n_splits=5):
    """和基线同一套:GroupKFold 按内容分组 + 随机森林 + 瞎猜基线。"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import balanced_accuracy_score, f1_score
    X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0,
                      posinf=0.0, neginf=0.0)
    y = np.asarray(y)
    groups = np.asarray(groups)
    n_g = len(np.unique(groups))
    k = min(n_splits, n_g)
    if k < 2:
        print("  %-22s 组数不够(%d),没法交叉验证" % (tag, n_g))
        return None
    clf = RandomForestClassifier(n_estimators=400, random_state=0,
                                 class_weight="balanced_subsample", n_jobs=-1)
    pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=k))
    acc = float((pred == y).mean())
    chance = Counter(y).most_common(1)[0][1] / len(y)
    # 用了 class_weight 之后,"准确率 vs 瞎猜"不再公平:平衡权重本来就是
    # 拿多数类准确率换少数类召回。类别极度不均衡时该看的是这两个:
    #   平衡准确率 = 各类召回的平均,瞎猜的平衡准确率恒为 1/类别数
    #   宏 F1 = 各类 F1 的平均,不被多数类淹没
    bacc = float(balanced_accuracy_score(y, pred))
    mf1 = float(f1_score(y, pred, average="macro", zero_division=0))
    n_cls = len(set(y))
    print("  %-22s %2d维  准确率%.1f%%(瞎猜%.1f%%)  平衡准确率%.1f%%(瞎猜%.1f%%)  宏F1 %.3f"
          % (tag, X.shape[1], acc * 100, chance * 100,
             bacc * 100, 100.0 / n_cls, mf1))
    return {"tag": tag, "acc": acc, "chance": chance, "bacc": bacc,
            "bchance": 1.0 / n_cls, "mf1": mf1, "dim": X.shape[1]}


def main():
    print("=" * 74)
    print("机位补偿的便宜做法 —— 场次内 z-score / 差分特征")
    print("=" * 74)
    got = TC.harvest()
    # harvest 的返回结构在不同版本里不一样,做一次防御性解包
    if isinstance(got, tuple) and len(got) >= 3:
        X, y, groups = got[0], got[1], got[2]
    else:
        print("harvest() 返回结构不符合预期:", type(got))
        return 1
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)
    print("样本 %d 拍 / %d 类 / %d 个内容分组" %
          (len(y), len(set(y)), len(set(groups))))
    print("类别分布:", dict(Counter(y).most_common()))
    print()

    res = []
    res.append(evaluate(X, y, groups, "A 原始特征(基线)"))
    Xz = zscore_by_group(X, groups)
    res.append(evaluate(Xz, y, groups, "B 场次内 z-score"))
    Xd, names_d = add_diffs(X, FEATURE_NAMES)
    res.append(evaluate(Xd, y, groups, "C 原始 + 差分"))
    Xdz = zscore_by_group(Xd, groups)
    res.append(evaluate(Xdz, y, groups, "D 差分 + z-score"))

    res = [r for r in res if r]
    print()
    if not res:
        print("没有可用结果。")
        return 1
    base = res[0]
    # 判优用**平衡准确率**:它才是"每个技术都认得出"的度量,
    # 而这正是本项目要的(21 类里 10 类零样本,只看总准确率会被多数类掩盖)
    best = max(res, key=lambda r: r["bacc"])
    print("=" * 74)
    print("按平衡准确率比(瞎猜 = %.1f%%):" % (base["bchance"] * 100))
    for r in res:
        print("   %-22s %.1f%%   宏F1 %.3f" % (r["tag"], r["bacc"] * 100, r["mf1"]))
    gain = best["bacc"] - base["bacc"]
    print()
    print("最好的是 %s,相对基线 %+.1f 个点" % (best["tag"], gain * 100))
    print()
    if best["bacc"] <= best["bchance"] * 1.5:
        print("**所有做法都没打赢瞎猜。** 便宜的机位补偿救不了当前的数据 ——")
        print("问题不在表示,在类别极度不均衡(69% 是同一个技术,10 类零样本)。")
        print("按计划,下一步才轮到单目 3D,而且要先用双视角一致性检验它。")
    elif gain < 0.03:
        print("改善不到 2 个点,基本是噪声。结论同上。")
    else:
        print("有实质改善。值得把这个变换固化进特征管线,再谈 3D。")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
