#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四种"动作表示"的对照:人手挑的统计量 vs 原始骨架序列。

回答用户的问题:"能不能让机器更智能一些,像人眼那样看动作,
而不是靠我预先想好的那几个数"。这里用同一批数据、同一套交叉验证,
只换喂给模型的东西,让数字说话:

    A 角度统计量(现状)     15 个 —— 肘/肩/膝/躯干角度的均值、极值、幅度
    B A + 轨迹形状         25 个 —— 加上手腕相对身体怎么走
    C 原始骨架序列         384 个 —— 12 个关节 × 16 帧 × (x,y),全无人为压缩
    D B + C                          两者都给

诚实前提:
    我们只有几百拍标注,这个量**训不动**真正的图卷积网络(ST-GCN 那类),
    硬上只会把训练集背下来。所以这里比的是"表示"而不是"网络",
    模型统一用随机森林;C 组另给一个 PCA 降维版本,看高维原始表示
    是否需要压缩才稳。等标注上了规模再谈换网络。

    真值一律用**人工标注**:文件夹标签实测 33% 自相矛盾(同一段视频
    同时挂在多个技术目录下),拿它当答案评分,评出来的分不作数。

用法:
    python test_skeleton_model.py [--min-strokes 8] [--flip]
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
from stroke_features import extract_strokes, impute, FEATURE_NAMES  # noqa: E402
from swing_path_features import extract_path, has_path_columns  # noqa: E402
from skeleton_sequence import (stroke_tensors, flatten,  # noqa: E402
                               load_keypoints, T_RESAMPLE, N_JOINTS)
from compare_to_reference import read_angle_csv  # noqa: E402
from video_dedup import canonical_id, is_canonical  # noqa: E402
from technique_taxonomy import SLUG2CN  # noqa: E402
from test_path_features import user_labels, SOURCE_ONLY, RA  # noqa: E402


def collect(canonical_side=False):
    """→ (A, P, S, y, g, 统计)。A=角度特征 P=轨迹特征 S=骨架序列。"""
    ulab = user_labels()
    A, P, S, y, g = [], [], [], [], []
    n_vid = n_nokp = n_nolab = 0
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
            lab = ulab.get(name)
            if not lab:
                n_nolab += 1
                continue
            if load_keypoints(vd, name) is None:
                n_nokp += 1
                continue
            try:
                cols = read_angle_csv(ac[0])
            except Exception:
                continue
            if not has_path_columns(cols):
                continue
            seen.add(name)
            bc = os.path.join(vd, f"{name}_ball.csv")
            bc = bc if os.path.exists(bc) else None
            try:
                Xa, ta, _ = extract_strokes(ac[0], bc)
                Xp, _tp, _ = extract_path(ac[0], bc)
            except Exception:
                continue
            if len(Xa) == 0 or len(Xa) != len(Xp):
                continue
            tens = stroke_tensors(vd, list(ta), name,
                                  canonical_side=canonical_side)
            Sf, ok = flatten(tens)
            secs = np.array(sorted(lab))
            used = 0
            for i, t in enumerate(ta):
                if not ok[i]:
                    continue
                j = int(np.argmin(np.abs(secs - t)))
                if abs(secs[j] - t) > 1.5:
                    continue
                A.append(Xa[i]); P.append(Xp[i]); S.append(Sf[i])
                y.append(lab[secs[j]]); g.append(canonical_id(name))
                used += 1
            if used:
                n_vid += 1
    if not A:
        return None
    return (np.vstack(A), np.vstack(P), np.vstack(S),
            np.array(y), np.array(g), (n_vid, n_nokp, n_nolab))


def main():
    ap = argparse.ArgumentParser(description="动作表示对照实验")
    ap.add_argument("--min-strokes", type=int, default=8)
    ap.add_argument("--flip", action="store_true",
                    help="开启左右规范化。实测有害(88.6%%->80.7%%),"
                         "默认关闭;留着是为了让这个结论可复现")
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score

    got = collect(canonical_side=args.flip)
    print("=" * 76)
    print("动作表示对照:人手挑的统计量  vs  原始骨架序列")
    print("=" * 76)
    if not got:
        sys.exit("还没有带关键点序列的视频。先跑:\n"
                 "  python batch_reference.py <视频目录> --out <分析目录> --force")
    Xa, Xp, Xs, y, g, (n_vid, n_nokp, n_nolab) = got
    print(f"参与对照: {n_vid} 段视频 / {len(y)} 拍"
          f"  (左右规范化: {'开' if args.flip else '关(实测开启反而更差)'})")
    print(f"  有人工标注但还没存关键点序列: {n_nokp} 段(需 --force 重跑)")
    print(f"  有关键点但没有人工标注: {n_nolab} 段")

    cnt = Counter(y)
    vids = {k: len({g[i] for i in range(len(y)) if y[i] == k}) for k in cnt}
    keep = {k for k, v in cnt.items()
            if v >= args.min_strokes and vids[k] >= 2}
    print(f"\n参与类别(≥{args.min_strokes}拍 且 ≥2段视频):")
    for k, v in cnt.most_common():
        print(f"   {'✅' if k in keep else '✗'} {SLUG2CN.get(k, k):<12}"
              f"{v:>4}拍/{vids[k]:>2}段")
    if len(keep) < 2:
        sys.exit("\n参与类别不足 2 个,等更多视频重跑完再来。")

    m = np.isin(y, list(keep))
    Xa, Xp, Xs, y, g = Xa[m], Xp[m], Xs[m], y[m], g[m]
    ngrp = len(np.unique(g))
    chance = max(Counter(y).values()) / len(y)
    print(f"\n瞎猜基线: {chance*100:.1f}%   独立视频 {ngrp} 段")

    def run(X, tag, pca=None):
        steps = [SimpleImputer(strategy="median")]
        if pca:
            steps.append(PCA(n_components=min(pca, X.shape[1], len(y) - 1),
                             random_state=0))
        steps.append(RandomForestClassifier(n_estimators=300, random_state=0,
                                            class_weight="balanced"))
        clf = make_pipeline(*steps)
        pred = cross_val_predict(clf, X, y, groups=g,
                                 cv=GroupKFold(min(5, ngrp)))
        acc = accuracy_score(y, pred)
        per = "  ".join(
            f"{SLUG2CN.get(c, c)}{accuracy_score(y[y == c], pred[y == c])*100:.0f}%"
            for c in sorted(keep))
        print(f"  {tag:<34}{X.shape[1]:>5}维  {acc*100:>5.1f}%   {per}")
        return acc

    print("\n" + "-" * 76)
    print(f"  {'表示':<34}{'维数':>5}    {'准确率':>5}   各类召回")
    print("-" * 76)
    accs = {}
    accs["A"] = run(Xa, "A 角度统计量(现状)")
    accs["B"] = run(np.hstack([Xa, Xp]), "B A + 轨迹形状")
    accs["C"] = run(Xs, "C 原始骨架序列")
    accs["C-pca"] = run(Xs, "C' 骨架序列 + PCA降到20维", pca=20)
    accs["D"] = run(np.hstack([Xa, Xp, Xs]), "D 全都给")

    print("\n" + "=" * 76)
    best = max(accs, key=accs.get)
    print(f"最好的表示: {best}  ({accs[best]*100:.1f}%)")
    print(f"相对现状(A) 的提升: {(accs[best]-accs['A'])*100:+.1f} 个百分点")
    # 【本脚本自己踩过的坑】判定必须先和瞎猜基线比。
    # 曾经只比 C>B 就报"骨架序列更强",而当时 C=58.3% 其实低于
    # 瞎猜基线 65.2% —— 所有表示都不如"永远猜最大类",却被判成了成功。
    if accs[best] <= chance:
        print("  X 没有任何表示能打赢'永远猜最大类'(%.1f%%)。" % (chance * 100))
        print("     在这批数据上,换表示解决不了问题 —— 先看下面的同场次检验,")
        print("     多半是每个技术只来自一个拍摄场次,模型无从学起。")
    elif accs["C"] > accs["B"] + 0.03 or accs["D"] > accs["B"] + 0.03:
        print("  OK 原始骨架序列比人手挑的统计量强,且高于瞎猜 ——")
        print("     '让模型自己看动作'这条路走得通,值得继续投入。")
    elif accs["C"] < accs["A"]:
        print("  ! 原始序列反而更差。这个样本量下高维表示容易被背下来,")
        print("     不是思路错,是标注量还不够撑起这种表示。")
    else:
        print("  ~ 原始序列与手挑特征相当,现阶段没有明显优势,等标注上量再测。")
    within_session(Xa, Xp, Xs, y, g, keep)

    print("\n注意: 本对照只换表示、不换模型(统一随机森林)。"
          "\n      几百拍的规模训不动图卷积网络,换网络要等标注上量。")


def session_of(video_name):
    """视频名 -> 拍摄场次(素材来源 + 机位)。同场次 = 同机位同选手同场地。"""
    return "__".join(str(video_name).split("__")[:2])


def within_session(Xa, Xp, Xs, y, g, keep):
    """**同场次检验** —— 上面那个总分不能信,这个才能信。

    为什么必须单独做: 实测三个技术几乎各自来自一个机位(反手推挡 47/48 拍
    出自 ball_trajectory__back,正手弧圈 24/24 出自 school_team__wide),
    技术和机位一一对应。这种数据上模型只要认出"这是哪个机位"就能拿高分,
    88.6% 里有多少是真认动作、多少是认机位,根本分不清。
    只在**同一个场次内部**比(机位、选手、场地全固定),剩下的差异才只有技术。
    """
    from collections import Counter
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import accuracy_score

    print(chr(10) + "=" * 76)
    print("同场次检验(机位固定,唯一变量是技术) —— 这个数才反映真实能力")
    print("=" * 76)
    sess = np.array([session_of(v) for v in g])
    any_run = False
    for s in sorted(set(sess)):
        m = sess == s
        ys, gs = y[m], g[m]
        cls = Counter(ys)
        if len(cls) < 2 or len(set(gs)) < 2:
            continue
        any_run = True
        chance = max(cls.values()) / len(ys)
        dist = {SLUG2CN.get(k, k): v for k, v in cls.most_common()}
        print(chr(10) + "[%s] %d 拍 / %d 段  %s" % (s, len(ys), len(set(gs)), dist))
        print("   瞎猜基线 %.0f%%" % (chance * 100))
        for tag, X, pca in (("A 角度统计量", Xa[m], None),
                            ("B A+轨迹", np.hstack([Xa, Xp])[m], None),
                            ("C' 骨架序列+PCA", Xs[m], 20)):
            steps = [SimpleImputer(strategy="median")]
            if pca:
                steps.append(PCA(n_components=max(2, min(pca, X.shape[1],
                                             int(len(ys) * 0.5))),
                                 random_state=0))
            steps.append(RandomForestClassifier(n_estimators=300,
                                                random_state=0,
                                                class_weight="balanced"))
            try:
                pred = cross_val_predict(make_pipeline(*steps), X, ys,
                                         groups=gs,
                                         cv=GroupKFold(min(5, len(set(gs)))))
                acc = accuracy_score(ys, pred)
            except Exception as e:
                print("   %-18s 跑不了(%s)" % (tag, e))
                continue
            mark = "OK" if acc > chance + 0.1 else ("~" if acc > chance else "X")
            print("   %-18s%6.1f%%  %s" % (tag, acc * 100, mark))
    if not any_run:
        print(chr(10) + "没有任何场次同时含 2 个以上技术 —— **做不了无混淆检验**。")
        print("必须补: 同一机位下拍到的不同技术。已知 ball_trajectory__side")
        print("场次里有 反手快攻31拍 + 反手推挡28拍,重跑它就能做这个检验。")
    else:
        print(chr(10) + "读法: 同场次下仍明显高于瞎猜 = 模型真的在认动作;")
        print("      掉到瞎猜附近 = 之前的高分主要来自认机位。")



if __name__ == "__main__":
    main()
