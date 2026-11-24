#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
诊断技术识别器卡在哪:是**数据不够**,还是**特征不够**。

这个问题决定下一步该干什么,不能靠猜:
    数据不够 → 去标更多视频(人力活,慢)
    特征不够 → 去改特征(我的活,快),标再多也白搭

判据一 学习曲线
    按**视频**逐步增加训练素材,看准确率随素材量怎么变。
    还在往上走 = 加数据有用;已经压平 = 加数据没用,是特征的锅。

判据二 训练集上的表现(拟合能力)
    同一批数据,不做交叉验证、直接训完再测自己:
    连自己都学不会 → 特征根本没包含区分这些技术的信息(欠拟合);
    自己学得很好但跨视频差 → 特征有信息但泛化不了(过拟合/域差异)。

判据三 特征重要性 + 逐特征单独判别力
    哪些特征在干活,哪些是摆设。

用法:
    python diagnose_bottleneck.py
"""

import os
import sys
from collections import Counter

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stroke_features import FEATURE_NAMES, impute  # noqa: E402
from technique_taxonomy import SLUG2CN  # noqa: E402


def load_data(min_strokes=15, min_videos=2):
    """复用重训脚本的采数逻辑,拿到与上线模型完全一致的数据集。"""
    import retrain_with_labels as rt
    Xa, ya, ga, _per = rt.harvest_auto()
    Xu, yu, gu, _sk, _dup = rt.harvest_user()
    if len(Xu):
        dup = np.zeros(len(Xa), dtype=bool)
        for xu in Xu:
            dup |= np.all(np.isclose(Xa, xu, equal_nan=True), axis=1)
        Xa, ya, ga = Xa[~dup], ya[~dup], ga[~dup]
    X = np.vstack([Xa, Xu]) if len(Xu) else Xa
    y = np.concatenate([ya, yu]) if len(Xu) else ya
    g = np.concatenate([ga.astype(str), gu.astype(str)]) if len(Xu) else ga.astype(str)
    cnt = Counter(y)
    vids = {k: len({g[i] for i in range(len(y)) if y[i] == k}) for k in cnt}
    keep = {k for k, v in cnt.items()
            if v >= min_strokes and vids[k] >= min_videos}
    m = np.isin(y, list(keep))
    return X[m], y[m], g[m], sorted(keep)


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score

    X, y, g, classes = load_data()
    Xi, _med = impute(X)
    groups = np.unique(g)
    chance = max(Counter(y).values()) / len(y)
    print("=" * 74)
    print("技术识别器瓶颈诊断")
    print("=" * 74)
    print(f"数据: {len(y)} 拍 / {len(groups)} 段独立视频 / {len(classes)} 类")
    print(f"瞎猜基线(永远猜最大类): {chance*100:.1f}%")

    def mk():
        return RandomForestClassifier(n_estimators=300, random_state=0,
                                      class_weight="balanced")

    # ---- 判据二: 拟合能力 --------------------------------------------------
    clf = mk().fit(Xi, y)
    train_acc = accuracy_score(y, clf.predict(Xi))
    cv_pred = cross_val_predict(mk(), Xi, y, groups=g,
                                cv=GroupKFold(min(5, len(groups))))
    cv_acc = accuracy_score(y, cv_pred)
    print("\n" + "-" * 74)
    print("判据二:拟合能力(同一批数据,训完测自己 vs 跨视频)")
    print("-" * 74)
    print(f"  训练集自测: {train_acc*100:.1f}%")
    print(f"  跨视频验证: {cv_acc*100:.1f}%")
    gap = train_acc - cv_acc
    if train_acc < 0.85:
        print("  → 连训练集自己都学不好 = **欠拟合**:特征里就没有区分这些技术"
              "\n     的信息。这种情况下标再多数据也不会变好,该改特征。")
    elif gap > 0.3:
        print(f"  → 自测很高但跨视频差 {gap*100:.0f} 个点 = **泛化不了**:"
              "特征学到的\n     多是'这段视频长什么样'而不是'这个技术长什么样'。"
              "\n     解法是更多**不同**视频(不是同一段更多拍),或更抗视角的特征。")
    else:
        print("  → 拟合与泛化都还行,继续加数据大概率有效。")

    # ---- 判据一: 学习曲线 --------------------------------------------------
    print("\n" + "-" * 74)
    print("判据一:学习曲线(按视频逐步加素材,看准确率走势)")
    print("-" * 74)
    rng = np.random.default_rng(0)
    fracs = [0.3, 0.5, 0.7, 0.85, 1.0]
    print(f"{'用到的视频':>10}{'拍数':>8}{'跨视频准确率':>14}")
    curve = []
    for f in fracs:
        accs = []
        for rep in range(3):          # 抽 3 次取平均,免得被某次抽样带偏
            k = max(4, int(len(groups) * f))
            sel = rng.choice(groups, k, replace=False)
            m = np.isin(g, sel)
            ys, gs = y[m], g[m]
            if len(set(ys)) < 2:
                continue
            ng = len(np.unique(gs))
            if ng < 2:
                continue
            try:
                p = cross_val_predict(mk(), Xi[m], ys, groups=gs,
                                      cv=GroupKFold(min(5, ng)))
                accs.append(accuracy_score(ys, p))
            except ValueError:
                continue
        if accs:
            a = float(np.mean(accs))
            curve.append((f, a))
            n_v = max(4, int(len(groups) * f))
            print(f"{n_v:>10}{int(m.sum()):>8}{a*100:>13.1f}%")
    if len(curve) >= 3:
        tail = curve[-1][1] - curve[-3][1]
        print(f"\n  最后两档的提升: {tail*100:+.1f} 个百分点")
        if tail < 0.02:
            print("  → 曲线已经压平:**再加同类素材收益很小**,瓶颈不在数据量。")
        else:
            print("  → 曲线还在上升:加更多不同视频仍有明显收益。")

    # ---- 判据三: 特征 ------------------------------------------------------
    print("\n" + "-" * 74)
    print("判据三:哪些特征在干活")
    print("-" * 74)
    imp = sorted(zip(FEATURE_NAMES, clf.feature_importances_),
                 key=lambda t: -t[1])
    for name, w in imp:
        bar = "█" * int(w * 100)
        print(f"  {name:<20}{w:.3f} {bar}")
    print("\n  注: 现有 15 个特征全部来自 4 条关节角度曲线 + 腕速。")
    print("  单机位 2D 下,正手攻球/弧圈的区别主要在**拍面摩擦与挥拍轨迹方向**")
    print("  (向前压 vs 向上摩擦),而关节角度统计量几乎看不到这个区别 ——")
    print("  这正是它们互相混淆的物理原因,不是样本不够。")


if __name__ == "__main__":
    main()
