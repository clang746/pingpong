#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
跨场次检验 —— 模型学的是动作,还是机位?

背景(2026-08-29 实测):
    按"留出一段视频"验证时,骨架序列拿到 88.6%,看着很漂亮。但那批数据里
    技术与机位几乎一一对应(反手推挡全出自 back 机位、正手弧圈全出自 wide),
    模型只要认出机位就能得分。补进同技术的新机位素材后,同一套方法掉到
    58.3%,而瞎猜基线是 65.2% —— 说明那 88.6% 主要是在认机位。

    但"再拍一批多机位素材"这条路不存在(素材是别人给的,就这么多)。
    所以改用现有素材里**王老师的 18 段示范**当第二个场次:不同选手、
    不同机位、不同场地。有 5 个技术因此凑齐了 ≥2 个场次。

两种验证口径的差值,就是"机位依赖"的量:
    留一视频(LOVO) —— 同场次的其他视频还在训练集里,机位这条捷径仍在
    留一场次(LOSO) —— 整个机位从训练集里拿走,只能靠动作本身

    两者差得越多,说明模型越依赖机位。LOSO 才是产品上线后面对新视频的真实处境。

用法:
    python test_cross_session.py [--min-strokes 4]
"""
import argparse, glob, os, sys, collections
import numpy as np
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stroke_features import extract_strokes            # noqa: E402
from video_dedup import canonical_id, is_canonical      # noqa: E402
from technique_taxonomy import SLUG2CN                  # noqa: E402
from test_path_features import user_labels, SOURCE_ONLY, RA  # noqa: E402
from swing_path_features import extract_path, has_path_columns  # noqa: E402
from skeleton_sequence import stroke_tensors, flatten, load_keypoints  # noqa: E402
from compare_to_reference import read_angle_csv  # noqa: E402

BALLTRAJ = ("ball_trajectory", "school_team", "students", "lessons", "matches")


def session_of(name):
    """视频名 -> 拍摄场次。参考库里按技术归类的王老师示范统一算作一个场次。"""
    if str(name).startswith(BALLTRAJ):
        return "__".join(str(name).split("__")[:2])
    return "wang_demo"


def collect(need_rich=False):
    """need_rich=True 时只保留三种表示都齐的拍,保证 A/B/C 对照同行。"""
    ulab = user_labels()
    X, P, S, y, g, s = [], [], [], [], [], []
    n_norich = 0
    seen = set()
    for sub in sorted(os.listdir(RA)):
        d = os.path.join(RA, sub)
        if not os.path.isdir(d) or sub in SOURCE_ONLY:
            continue
        for vd in sorted(glob.glob(os.path.join(d, "*"))):
            if not os.path.isdir(vd):
                continue
            name = os.path.basename(vd)
            if not is_canonical(name) or (sub, name) in seen:
                continue
            ac = glob.glob(os.path.join(vd, "*_angles.csv"))
            if not ac:
                continue
            seen.add((sub, name))
            bc = os.path.join(vd, name + "_ball.csv")
            bc = bc if os.path.exists(bc) else None
            try:
                F, t, _ = extract_strokes(ac[0], bc)
            except Exception:
                continue
            if len(F) == 0:
                continue
            rich = False
            Pf = np.full((len(F), 10), np.nan)
            Sf = np.full((len(F), 384), np.nan)
            if need_rich:
                try:
                    cols = read_angle_csv(ac[0])
                except Exception:
                    cols = None
                if (cols is not None and has_path_columns(cols)
                        and load_keypoints(vd, name) is not None):
                    try:
                        Pf, _tp, _ = extract_path(ac[0], bc)
                        Sf, ok = flatten(stroke_tensors(vd, list(t), name))
                        rich = len(Pf) == len(F) and ok.all()
                    except Exception:
                        rich = False
                if not rich:
                    n_norich += len(F)
                    continue
            lab = ulab.get(name)
            if lab:
                secs = np.array(sorted(lab))
                for i, tt in enumerate(t):
                    j = int(np.argmin(np.abs(secs - tt)))
                    if abs(secs[j] - tt) > 1.5:
                        continue
                    X.append(F[i]); P.append(Pf[i]); S.append(Sf[i])
                    y.append(lab[secs[j]])
                    g.append(canonical_id(name)); s.append(session_of(name))
            else:
                for i in range(len(F)):
                    X.append(F[i]); P.append(Pf[i]); S.append(Sf[i])
                    y.append(sub)
                    g.append(canonical_id(name)); s.append(session_of(name))
    if not X:
        return None
    return (np.vstack(X), np.vstack(P), np.vstack(S),
            np.array(y), np.array(g), np.array(s), n_norich)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-strokes", type=int, default=4)
    ap.add_argument("--rich", action="store_true",
                    help="同时比较 角度/角度+轨迹/骨架序列 三种表示")
    args = ap.parse_args()
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.metrics import accuracy_score

    got = collect(need_rich=args.rich)
    if got is None:
        sys.exit("没有可用样本(--rich 需先用 --force 重跑出关键点)")
    X, Pf, Sf, y, g, s, n_norich = got
    print("=" * 76)
    print("跨场次检验:模型学的是动作,还是机位?")
    print("=" * 76)

    # 只保留"至少出现在 2 个场次"的技术 —— 单场次的类无法验证泛化
    sess_of_cls = collections.defaultdict(set)
    for lab, ss in zip(y, s):
        sess_of_cls[lab].add(ss)
    keep = {c for c, ss in sess_of_cls.items()
            if len(ss) >= 2 and int((y == c).sum()) >= args.min_strokes}
    dropped = sorted(set(y) - keep)
    print(f"\n可做跨场次检验的技术({len(keep)} 个):")
    for c in sorted(keep, key=lambda c: -int((y == c).sum())):
        d = collections.Counter(s[y == c])
        print(f"   {SLUG2CN.get(c,c):<12}{int((y==c).sum()):>4}拍  {dict(d)}")
    print(f"\n只有 1 个场次、**无法验证泛化**的技术({len(dropped)} 个):")
    print("   " + "、".join(SLUG2CN.get(c, c) for c in dropped))
    print("   这些技术模型可以'认得出',但没有第二个机位能证明它不是在认场景。")

    m = np.isin(y, list(keep))
    X, y, g, s = X[m], y[m], g[m], s[m]
    chance = max(collections.Counter(y).values()) / len(y)
    print(f"\n参与: {len(y)} 拍 / {len(set(g))} 段视频 / {len(set(s))} 个场次")
    if args.rich and n_norich:
        print(f"(因缺关键点被排除 {n_norich} 拍 —— 这些视频需先跑 batch_reference --force)")
    print(f"瞎猜基线(永远猜最大类): {chance*100:.1f}%")

    def clf():
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, random_state=0,
                                   class_weight="balanced"))

    print("\n" + "-" * 76)
    reps = [("A 角度统计量", X)]
    if args.rich:
        reps += [("B A+轨迹", np.hstack([X, Pf])),
                 ("C 骨架序列", Sf),
                 ("D 全都给", np.hstack([X, Pf, Sf]))]
    res = {}
    for rtag, XX in reps:
        for tag, groups in (("留一视频", g), ("留一场次", s)):
            pred = cross_val_predict(clf(), XX, y, groups=groups,
                                     cv=LeaveOneGroupOut())
            acc = accuracy_score(y, pred)
            res[(rtag, tag)] = (acc, pred)
            mark = "OK" if acc > chance else "X 打不赢瞎猜"
            print(f"{rtag:<16}{tag:<12}{acc*100:>6.1f}%   {mark}")
    res["留一视频(LOVO,现在的做法)"] = res[("A 角度统计量", "留一视频")]
    res["留一场次(LOSO,上线后的真实处境)"] = res[("A 角度统计量", "留一场次")]
    print("-" * 76)
    a1 = res["留一视频(LOVO,现在的做法)"][0]
    a2 = res["留一场次(LOSO,上线后的真实处境)"][0]
    print(f"机位依赖 = 两者之差: {(a1-a2)*100:+.1f} 个百分点")
    if a1 - a2 > 0.15:
        print("  => 差距很大:换个机位模型就废,之前的成绩主要靠认场景。")
    elif a1 - a2 > 0.05:
        print("  => 有明显机位依赖,但没有完全依赖。")
    else:
        print("  => 机位依赖很小,模型确实在认动作。")

    print("\n各技术在'留一场次'下的表现(这才是产品实际能力):")
    cands = [r for r in res if isinstance(r, tuple) and r[1] == "留一场次"]
    best_rep = max(cands, key=lambda r: res[r][0])
    print(f"(下表用留一场次下最好的表示: {best_rep[0]})")
    pred = res[best_rep][1]
    for c in sorted(keep, key=lambda c: -int((y == c).sum())):
        idx = y == c
        if idx.sum():
            print(f"   {SLUG2CN.get(c,c):<12}{accuracy_score(y[idx], pred[idx])*100:>5.0f}%"
                  f"  (n={int(idx.sum())})")


if __name__ == "__main__":
    main()
