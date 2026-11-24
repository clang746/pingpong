#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-013 第 6 步：在 3D 子集上成对考 2D 和 3D。

同一批拍、同一种分折（LeaveOneGroupOut，8 个场次各留一次），2D 特征和 3D 特征
各跑一遍，模型同第 4 步（StandardScaler + LogisticRegression，class_weight=balanced）。

报：两边各自的每类召回、平衡准确率；不一致的拍分两类计数：
    b = 2D 错、3D 对        c = 2D 对、3D 错
单特征阈值也成对报：wl2 对 wl3、rot2 对 rot3（阈值在训练折上挑）。

某折训练集只有一类时（样本太少会碰上），这一折退到「训练集多数类」，并在输出里写明。

产物：`_wb_013\\pair3d.csv`（逐拍预测）、`eval.json` 里的 `pair3d` 一节
"""

import csv
import json
import os
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from paths import DATA_ROOT

warnings.filterwarnings("ignore")
OUT = DATA_ROOT + "/_wb_013"
F2D = ["wl2", "sw2", "el2", "rot2", "shw2", "old"]
F3D = ["wl3", "sw3", "el3", "elf3", "rot3"]


def model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))


def metr(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    r1 = float((yp[yt == 1] == 1).mean()) if (yt == 1).any() else float("nan")
    r0 = float((yp[yt == 0] == 0).mean()) if (yt == 0).any() else float("nan")
    return {"n": int(len(yt)), "n_pos": int((yt == 1).sum()), "n_neg": int((yt == 0).sum()),
            "rec_pos": r1, "rec_neg": r0,
            "bal_acc": float(np.nanmean([r1, r0])),
            "acc": float((yt == yp).mean()),
            "macro_f1": float(f1_score(yt, yp, average="macro"))}


def logo_pred(rows, cols, y, g, logo, notes):
    X = np.array([[float(r[c]) for c in cols] for r in rows])
    yp = np.full(len(y), -1)
    sc = np.zeros(len(y))
    for tr, te in logo.split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            yp[te] = int(y[tr][0])
            notes.append("折 %s 训练集只有一类，退到多数类" % sorted(set(g[te])))
            continue
        m = model().fit(X[tr], y[tr])
        yp[te] = m.predict(X[te])
        sc[te] = m.decision_function(X[te])
    return yp, sc


def thr_pair(rows, col, y, g, logo):
    """单特征阈值：每折在训练集上挑平衡准确率最好的阈值，套到测试集。"""
    x = np.array([float(r[col]) for r in rows])
    yp_hi = np.zeros(len(y), dtype=int)      # 大于阈值判正手
    yp_lo = np.zeros(len(y), dtype=int)      # 小于阈值判正手（方向也让人眼定）
    thrs = []
    for tr, te in logo.split(x.reshape(-1, 1), y, g):
        best, bt, sgn = -1, 0.0, 1
        for t in np.unique(np.round(x[tr], 3)):
            for k in (1, -1):
                p = ((x[tr] > t).astype(int) if k > 0 else (x[tr] <= t).astype(int))
                r1 = (p[y[tr] == 1] == 1).mean() if (y[tr] == 1).any() else 0
                r0 = (p[y[tr] == 0] == 0).mean() if (y[tr] == 0).any() else 0
                b = (r1 + r0) / 2
                if b > best:
                    best, bt, sgn = b, t, k
        thrs.append((round(float(bt), 3), sgn))
        yp_hi[te] = ((x[te] > bt).astype(int) if sgn > 0 else (x[te] <= bt).astype(int))
        yp_lo[te] = yp_hi[te]
    return metr(y, yp_hi), yp_hi, thrs


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "feat3d_subset.csv"),
                                           encoding="utf-8-sig"))]
    rows = [r for r in rows if all(r.get(c, "") != "" for c in F2D + F3D)]
    y = np.array([int(r["y"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    logo = LeaveOneGroupOut()
    notes = []

    res = {"n": len(rows), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
           "n_groups": int(len(set(g))), "features_2d": F2D, "features_3d": F3D}

    yp2, sc2 = logo_pred(rows, F2D, y, g, logo, notes)
    yp3, sc3 = logo_pred(rows, F3D, y, g, logo, notes)
    res["2d"] = metr(y, yp2)
    res["3d"] = metr(y, yp3)
    b = int(((yp2 != y) & (yp3 == y)).sum())
    c = int(((yp2 == y) & (yp3 != y)).sum())
    res["b_2d_wrong_3d_right"] = b
    res["c_2d_right_3d_wrong"] = c
    res["both_wrong"] = int(((yp2 != y) & (yp3 != y)).sum())
    res["both_right"] = int(((yp2 == y) & (yp3 == y)).sum())

    # 单特征阈值成对
    res["thr"] = {}
    for a, bb in (("wl2", "wl3"), ("rot2", "rot3")):
        m2, p2, t2 = thr_pair(rows, a, y, g, logo)
        m3, p3, t3 = thr_pair(rows, bb, y, g, logo)
        res["thr"]["%s_vs_%s" % (a, bb)] = {
            "2d": dict(m2, thresholds=t2), "3d": dict(m3, thresholds=t3),
            "b": int(((p2 != y) & (p3 == y)).sum()),
            "c": int(((p2 == y) & (p3 != y)).sum())}

    # 多特征对比：2D+3D 一起，看 3D 有没有在 2D 之上再加东西
    yp23, _ = logo_pred(rows, F2D + F3D, y, g, logo, notes)
    res["2d+3d"] = metr(y, yp23)
    res["notes"] = notes

    with open(os.path.join(OUT, "pair3d.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label_id", "video_id", "group", "t", "cat", "y", "pred2d", "pred3d",
                    "ok2d", "ok3d"] + F2D + F3D)
        for i, r in enumerate(rows):
            w.writerow([r["label_id"], r["video_id"], r["group"], r["t"], r["cat"], y[i],
                        int(yp2[i]), int(yp3[i]), int(yp2[i] == y[i]), int(yp3[i] == y[i])]
                       + [r[c] for c in F2D + F3D])

    def line(nm, m):
        return ("%-8s n=%2d  正手召回 %.3f  反手召回 %.3f  平衡 %.3f  准确 %.3f  macroF1 %.3f"
                % (nm, m["n"], m["rec_pos"], m["rec_neg"], m["bal_acc"], m["acc"],
                   m["macro_f1"]))

    print("=== 3D 子集成对考（LeaveOneGroupOut，%d 场次 / %d 拍：正 %d 反 %d）==="
          % (res["n_groups"], res["n"], res["n_pos"], res["n_neg"]))
    print(line("2D", res["2d"]))
    print(line("3D", res["3d"]))
    print(line("2D+3D", res["2d+3d"]))
    print("b（2D 错 3D 对）= %d    c（2D 对 3D 错）= %d    都对 %d    都错 %d"
          % (b, c, res["both_right"], res["both_wrong"]))
    for k, d in res["thr"].items():
        print("阈值对 %-10s 2D 平衡 %.3f / 3D 平衡 %.3f  （b=%d c=%d）"
              % (k, d["2d"]["bal_acc"], d["3d"]["bal_acc"], d["b"], d["c"]))
    if notes:
        print("注意：%s" % notes)
    print()
    print("逐拍：")
    for i, r in enumerate(rows):
        print("  %-10s v%-3s %-22s y=%s 2D=%s%s 3D=%s%s"
              % (r["label_id"], r["video_id"], r["group"][:22], y[i], yp2[i],
                 "" if yp2[i] == y[i] else "✗", yp3[i], "" if yp3[i] == y[i] else "✗"))

    path = os.path.join(OUT, "eval.json")
    old = {}
    if os.path.exists(path):
        try:
            old = json.load(open(path, encoding="utf-8"))
        except Exception:
            old = {}
    old["pair3d"] = res
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    print("\n写出 %s（pair3d 一节）" % path)


if __name__ == "__main__":
    main()
