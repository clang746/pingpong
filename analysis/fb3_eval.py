#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-019 第 3 步（下）：在扩大后的拍上成对考 2D / 3D。

照任务-013 第 6 步的口径：同一批拍、同一种分折（LeaveOneGroupOut，8 个场次各留一次），
模型 StandardScaler + LogisticRegression(class_weight="balanced")。

出表：
  ① 2D / 3D / 2D+3D 的每类召回、平衡准确率、准确率、macro-F1，以及 b / c；
  ② 单特征阈值成对：wl2↔wl3、sw2↔sw3、rot2↔rot3、el2↔el3；
  ③ 单特征组内去均值 AUC（2D 一列、3D 一列）—— 013 里最能说明问题的诊断。

某折训练集只有一类时退到多数类，并在输出里写明。

产物：`_wb_019\\pair3d_all.csv`、`_wb_019\\eval_all.json`
"""

import csv
import json
import os
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
OUT = r"E:\pingpong_data\_wb_019"
F2D = ["wl2", "sw2", "el2", "rot2", "shw2", "old"]
F3D = ["wl3", "sw3", "el3", "elf3", "rot3"]
PAIRS = [("wl2", "wl3"), ("sw2", "sw3"), ("rot2", "rot3"), ("el2", "el3")]


def model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))


def metr(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    r1 = float((yp[yt == 1] == 1).mean()) if (yt == 1).any() else float("nan")
    r0 = float((yp[yt == 0] == 0).mean()) if (yt == 0).any() else float("nan")
    return {"n": int(len(yt)), "n_pos": int((yt == 1).sum()), "n_neg": int((yt == 0).sum()),
            "rec_pos": r1, "rec_neg": r0,
            "bal_acc": float(np.nanmean([r1, r0])), "acc": float((yt == yp).mean()),
            "macro_f1": float(f1_score(yt, yp, average="macro"))}


def logo_pred(X, y, g, logo, notes):
    yp = np.full(len(y), -1)
    for tr, te in logo.split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            yp[te] = int(y[tr][0])
            notes.append("折 %s 训练集只有一类，退到多数类" % sorted(set(g[te])))
            continue
        yp[te] = model().fit(X[tr], y[tr]).predict(X[te])
    return yp


def thr_cv(x, y, g, logo):
    """单特征阈值：每折在训练集上挑平衡准确率最好的阈值（方向也由训练集定）。"""
    yp = np.zeros(len(y), dtype=int)
    thrs = []
    for tr, te in logo.split(x.reshape(-1, 1), y, g):
        best, bt, sgn = -1, 0.0, 1
        for t in np.unique(np.round(x[tr], 3)):
            for k in (1, -1):
                p = (x[tr] > t).astype(int) if k > 0 else (x[tr] <= t).astype(int)
                r1 = (p[y[tr] == 1] == 1).mean() if (y[tr] == 1).any() else 0
                r0 = (p[y[tr] == 0] == 0).mean() if (y[tr] == 0).any() else 0
                b = (r1 + r0) / 2
                if b > best:
                    best, bt, sgn = b, t, k
        thrs.append((round(float(bt), 3), sgn))
        yp[te] = (x[te] > bt).astype(int) if sgn > 0 else (x[te] <= bt).astype(int)
    return metr(y, yp), yp, thrs


def boot_ci(rows, col, n=2000, seed=7):
    """组内去均值 AUC 的 bootstrap 95% 区间（按拍重采样）。
    50 拍撑不起一个点估计，必须给区间 —— 区间跨 0.5 就等于「方向还不确定」。"""
    rng = np.random.default_rng(seed)
    a = [r for r in rows if r[col] != ""]
    y = np.array([int(r["y"]) for r in a])
    x = np.array([float(r[col]) for r in a])
    g = np.array([r["group"] for r in a])
    cen = x.copy()
    for gg in set(g):
        m = g == gg
        cen[m] = x[m] - x[m].mean()
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        vals.append(roc_auc_score(y[i], cen[i]))
    vals = np.array(vals)
    return {"auc_centered": float(roc_auc_score(y, cen)),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_gt_0.5": float((vals > 0.5).mean())}


def boot_diff(y, yp2, yp3, n=2000, seed=7):
    """2D 与 3D 平衡准确率之差（配对 bootstrap）的 95% 区间。"""
    rng = np.random.default_rng(seed)
    y, yp2, yp3 = np.asarray(y), np.asarray(yp2), np.asarray(yp3)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        a, b = y[i], y[i]
        if len(set(a)) < 2:
            continue
        d = metr(a, yp2[i])["bal_acc"] - metr(b, yp3[i])["bal_acc"]
        vals.append(d)
    vals = np.array(vals)
    return {"diff_2d_minus_3d": float(metr(y, yp2)["bal_acc"] - metr(y, yp3)["bal_acc"]),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_gt_0": float((vals > 0).mean())}


def auc_pair(rows, col):
    a = [r for r in rows if r[col] != ""]
    y = np.array([int(r["y"]) for r in a])
    x = np.array([float(r[col]) for r in a])
    g = np.array([r["group"] for r in a])
    if len(set(y)) < 2:
        return None
    cen = x.copy()
    for gg in set(g):
        m = g == gg
        cen[m] = x[m] - x[m].mean()
    return {"n": int(len(y)), "auc": float(roc_auc_score(y, x)),
            "auc_centered": float(roc_auc_score(y, cen))}


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "feat3d_all.csv"),
                                           encoding="utf-8-sig"))]
    # 成对比较用「两套特征都齐」的同一批拍
    both = [r for r in rows if all(r[c] != "" for c in F2D + F3D)]
    y = np.array([int(r["y"]) for r in both])
    g = np.array([r["group"] for r in both])
    logo = LeaveOneGroupOut()
    notes = []
    res = {"n": len(both), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
           "n_groups": int(len(set(g))), "notes": notes}

    X2 = np.array([[float(r[c]) for c in F2D] for r in both])
    X3 = np.array([[float(r[c]) for c in F3D] for r in both])
    yp2 = logo_pred(X2, y, g, logo, notes)
    yp3 = logo_pred(X3, y, g, logo, notes)
    yp23 = logo_pred(np.hstack([X2, X3]), y, g, logo, notes)
    res["2d"], res["3d"], res["2d+3d"] = metr(y, yp2), metr(y, yp3), metr(y, yp23)
    res["b_2d_wrong_3d_right"] = int(((yp2 != y) & (yp3 == y)).sum())
    res["c_2d_right_3d_wrong"] = int(((yp2 == y) & (yp3 != y)).sum())
    res["both_right"] = int(((yp2 == y) & (yp3 == y)).sum())
    res["both_wrong"] = int(((yp2 != y) & (yp3 != y)).sum())

    # ② 单特征阈值成对
    res["thr"] = {}
    for a, b in PAIRS:
        sub = [r for r in rows if r[a] != "" and r[b] != ""]
        yy = np.array([int(r["y"]) for r in sub])
        gg = np.array([r["group"] for r in sub])
        m2, p2, t2 = thr_cv(np.array([float(r[a]) for r in sub]), yy, gg,
                            LeaveOneGroupOut())
        m3, p3, t3 = thr_cv(np.array([float(r[b]) for r in sub]), yy, gg,
                            LeaveOneGroupOut())
        res["thr"]["%s_vs_%s" % (a, b)] = {
            "2d": dict(m2, thresholds=t2), "3d": dict(m3, thresholds=t3),
            "b": int(((p2 != yy) & (p3 == yy)).sum()),
            "c": int(((p2 == yy) & (p3 != yy)).sum())}

    # ③ 单特征组内去均值 AUC
    res["auc"] = {c: auc_pair(rows, c) for c in F2D + F3D}

    # ④ bootstrap 区间（50 拍的点估计不算数）
    res["boot"] = {c: boot_ci(rows, c) for c in ("wl2", "wl3", "sw3", "el2", "old")}
    res["boot_diff_2d_3d"] = boot_diff(y, yp2, yp3)

    # 分位数
    res["median"] = {}
    for c in ("wl2", "wl3", "sw3", "el3", "rot3", "old"):
        d = {}
        for lab, nm in (("1", "pos"), ("0", "neg")):
            v = np.array([float(r[c]) for r in rows if r["y"] == lab and r[c] != ""])
            if len(v):
                d[nm] = {"n": int(len(v)), "med": float(np.median(v)),
                         "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))}
        res["median"][c] = d

    with open(os.path.join(OUT, "pair3d_all.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label_id", "video_id", "group", "t", "cat", "y", "pred2d", "pred3d",
                    "ok2d", "ok3d"] + F2D + F3D)
        for i, r in enumerate(both):
            w.writerow([r["label_id"], r["video_id"], r["group"], r["t"], r["slug"], y[i],
                        int(yp2[i]), int(yp3[i]), int(yp2[i] == y[i]), int(yp3[i] == y[i])]
                       + [r[c] for c in F2D + F3D])

    def line(nm, m):
        print("%-8s n=%2d  正手召回 %.3f  反手召回 %.3f  平衡 %.3f  准确 %.3f  macroF1 %.3f"
              % (nm, m["n"], m["rec_pos"], m["rec_neg"], m["bal_acc"], m["acc"], m["macro_f1"]))

    print("=== 扩样本后的成对考（LOGO，%d 场次 / %d 拍：正 %d 反 %d）==="
          % (res["n_groups"], res["n"], res["n_pos"], res["n_neg"]))
    line("2D", res["2d"]); line("3D", res["3d"]); line("2D+3D", res["2d+3d"])
    print("b（2D 错 3D 对）= %d    c（2D 对 3D 错）= %d    都对 %d    都错 %d"
          % (res["b_2d_wrong_3d_right"], res["c_2d_right_3d_wrong"],
             res["both_right"], res["both_wrong"]))
    print()
    print("=== 单特征阈值成对 ===")
    print("%-12s %8s %8s %4s %4s" % ("配对", "2D 平衡", "3D 平衡", "b", "c"))
    for k, d in res["thr"].items():
        print("%-12s %8.3f %8.3f %4d %4d"
              % (k, d["2d"]["bal_acc"], d["3d"]["bal_acc"], d["b"], d["c"]))
    print()
    print("=== 单特征 AUC（总体 / 组内去均值）===")
    print("%-6s %4s %8s %8s" % ("特征", "n", "总体", "组内去均值"))
    for c in F2D + F3D:
        d = res["auc"].get(c)
        if d:
            print("%-6s %4d %8.3f %8.3f" % (c, d["n"], d["auc"], d["auc_centered"]))
    print()
    print("=== 两类中位数 ===")
    for c in ("wl2", "wl3", "sw3", "el3", "rot3"):
        d = res["median"][c]
        if "pos" in d and "neg" in d:
            print("%-5s 正手 %+.3f (n=%d)  反手 %+.3f (n=%d)"
                  % (c, d["pos"]["med"], d["pos"]["n"], d["neg"]["med"], d["neg"]["n"]))
    print()
    print("=== bootstrap 95% 区间（组内去均值 AUC）===")
    for c, d in res["boot"].items():
        print("%-5s AUC %.3f  区间 [%.3f, %.3f]   P(AUC>0.5)=%.2f"
              % (c, d["auc_centered"], d["ci95"][0], d["ci95"][1], d["p_gt_0.5"]))
    d = res["boot_diff_2d_3d"]
    print("2D − 3D 平衡准确率 %.3f，区间 [%.3f, %.3f]，P(差>0)=%.2f"
          % (d["diff_2d_minus_3d"], d["ci95"][0], d["ci95"][1], d["p_gt_0"]))
    if notes:
        print("注意：%s" % notes)

    with open(os.path.join(OUT, "eval_all.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n写出 %s" % os.path.join(OUT, "eval_all.json"))


if __name__ == "__main__":
    main()
