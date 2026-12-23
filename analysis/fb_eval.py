#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-013 第 4 步：2D 考试（按场次分组）。

- GroupKFold(min(5, 分组数)) 和 LeaveOneGroupOut 两种分折都跑；
- StandardScaler + LogisticRegression(class_weight="balanced")，不上随机森林；
- 报正手召回 / 反手召回 / 平衡准确率 / macro-F1，和「全猜反手」基线并排；
- 四组成对比：只用 old、只用 wl2、只用 sw2、全部 2D 特征；
- 单特征阈值：每折在训练集上挑一个阈值，套到测试集（不偷看测试集）；
- 场次内：两类都 ≥5 拍的分组，逐个报该类在 LOSO 预测里的召回。

产物：`_wb_013\\eval.json`（第 6 步的 3D 成对结果也写进同一个文件）
"""

import csv
import json
import os
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
OUT = r"E:\pingpong_data\_wb_013"
ALL2D = ["wl2", "sw2", "el2", "rot2", "shw2", "old"]
SETS = {"old": ["old"], "wl2": ["wl2"], "sw2": ["sw2"], "all2d": ALL2D}


def load(name="feat2d.csv"):
    rows = list(csv.DictReader(open(os.path.join(OUT, name), encoding="utf-8-sig")))
    return [r for r in rows if r.get("y") in ("0", "1")]


def mat(rows, cols):
    X = np.array([[float(r[c]) if r.get(c, "") != "" else np.nan for c in cols]
                  for r in rows], dtype=float)
    keep = ~np.isnan(X).any(axis=1)
    return X[keep], np.array([int(r["y"]) for r in rows])[keep], keep


def model():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))


def metrics(yt, yp, sc=None):
    yt, yp = np.asarray(yt), np.asarray(yp)
    rec1 = float((yp[yt == 1] == 1).mean()) if (yt == 1).any() else float("nan")
    rec0 = float((yp[yt == 0] == 0).mean()) if (yt == 0).any() else float("nan")
    acc = float((yt == yp).mean())
    out = {"n": int(len(yt)), "n_pos": int((yt == 1).sum()), "n_neg": int((yt == 0).sum()),
           "rec_pos": rec1, "rec_neg": rec0,
           "bal_acc": float(np.nanmean([rec1, rec0])), "acc": acc,
           "macro_f1": float(f1_score(yt, yp, average="macro")),
           "pred_pos_rate": float(yp.mean())}
    if sc is not None:
        out["auc"] = float(roc_auc_score(yt, sc))
    return out


def cv_eval(rows, cols, splitter, groups):
    X, y, keep = mat(rows, cols)
    g = np.array([r["group"] for r in rows])[keep]
    n_folds = splitter.get_n_splits(X, y, g)
    try:
        yp = cross_val_predict(model(), X, y, groups=g, cv=splitter)
        sc = cross_val_predict(model(), X, y, groups=g, cv=splitter,
                               method="decision_function")
        return metrics(y, yp, sc), yp, y, g, X, n_folds, "ok"
    except Exception as e:                      # 某折只有一类
        yp = np.full(len(y), 0)
        sc = np.zeros(len(y))
        for tr, te in splitter.split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                yp[te] = 0
                continue
            m = model().fit(X[tr], y[tr])
            yp[te] = m.predict(X[te])
            sc[te] = m.decision_function(X[te])
        return metrics(y, yp, sc), yp, y, g, X, n_folds, "fallback: %s" % e


def thr_rule_cv(rows, col, splitter):
    """单特征阈值：每折在训练集上扫阈值挑平衡准确率最高的，套到测试集。"""
    X, y, keep = mat(rows, [col])
    x = X[:, 0]
    g = np.array([r["group"] for r in rows])[keep]
    yp = np.zeros(len(y), dtype=int)
    thrs = []
    for tr, te in splitter.split(x.reshape(-1, 1), y, g):
        best, bt = -1, 0.0
        for t in np.unique(np.round(x[tr], 3)):
            p = (x[tr] > t).astype(int)
            r1 = (p[y[tr] == 1] == 1).mean() if (y[tr] == 1).any() else 0
            r0 = (p[y[tr] == 0] == 0).mean() if (y[tr] == 0).any() else 0
            b = (r1 + r0) / 2
            if b > best:
                best, bt = b, t
        thrs.append(round(float(bt), 4))
        yp[te] = (x[te] > bt).astype(int)
    return metrics(y, yp), yp, y, thrs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="输入 feat2d<suffix>.csv / 输出 pred2d<suffix>.csv")
    args = ap.parse_args()
    rows = load("feat2d%s.csv" % args.suffix)
    groups = np.array([r["group"] for r in rows])
    n_g = len(set(groups))
    n_splits = min(5, n_g)
    gkf = GroupKFold(n_splits=n_splits)
    logo = LeaveOneGroupOut()
    y_all = np.array([int(r["y"]) for r in rows])

    res = {"n_strokes": len(rows), "n_groups": int(n_g),
           "n_pos": int((y_all == 1).sum()), "n_neg": int((y_all == 0).sum()),
           "n_splits_groupkfold": int(n_splits), "cv": {}, "single_thr": {},
           "per_group": [], "baseline": {}}

    base = np.zeros(len(rows), dtype=int)      # 全猜反手
    res["baseline"]["all_backhand"] = metrics(y_all, base)
    preds = {}

    for tag, sp in (("GroupKFold", gkf), ("LeaveOneGroupOut", logo)):
        res["cv"][tag] = {}
        preds[tag] = {}
        for sname, cols in SETS.items():
            m, yp, y, g, X, nf, note = cv_eval(rows, cols, sp, groups)
            m["note"] = note
            m["n_folds"] = int(nf)
            res["cv"][tag][sname] = m
            preds[tag][sname] = yp
            if tag == "LeaveOneGroupOut" and sname == "all2d":
                res["_logo_pred_all2d"] = dict(zip([str(i) for i in range(len(rows))],
                                                   [int(v) for v in yp]))
        # 单特征阈值（两种分折）
        res["single_thr"][tag] = {}
        for col in ALL2D:
            m, yp, y, thrs = thr_rule_cv(rows, col, sp)
            m["thr_per_fold"] = thrs
            res["single_thr"][tag][col] = m

    # ---- 场次内：两类都 ≥5 拍的分组 ----
    X, y, keep = mat(rows, ALL2D)
    g = np.array([r["group"] for r in rows])[keep]
    pred = np.full(len(y), -1)
    for tr, te in logo.split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            pred[te] = 0
            continue
        pred[te] = model().fit(X[tr], y[tr]).predict(X[te])
    for gg in sorted(set(g), key=lambda k: -(g == k).sum()):
        m = (g == gg)
        n1, n0 = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        if n1 < 5 or n0 < 5:
            continue
        res["per_group"].append({
            "group": gg, "n_pos": n1, "n_neg": n0,
            "rec_pos": float((pred[m][y[m] == 1] == 1).mean()),
            "rec_neg": float((pred[m][y[m] == 0] == 0).mean()),
            "bal_acc": float(((pred[m][y[m] == 1] == 1).mean()
                              + (pred[m][y[m] == 0] == 0).mean()) / 2)})

    # ---- 诊断：单特征 AUC（总体 / 去掉场次均值后）----
    res["feat_auc"] = {}
    for col in ALL2D:
        Xc, yc, kc = mat(rows, [col])
        gc = np.array([r["group"] for r in rows])[kc]
        xc = Xc[:, 0].copy()
        cen = xc.copy()
        for gg in set(gc):
            m = gc == gg
            cen[m] = xc[m] - xc[m].mean()
        res["feat_auc"][col] = {
            "n": int(len(yc)),
            "auc": float(roc_auc_score(yc, xc)),
            "auc_centered": float(roc_auc_score(yc, cen)),
        }

    # ---- 逐拍预测导出（第 8 步挑错例用）----
    kept = [r for r, k in zip(rows, keep) if k]
    with open(os.path.join(OUT, "pred2d%s.csv" % args.suffix), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label_id", "video_id", "video", "group", "t", "frame", "cat", "y",
                    "pred", "ok", "wl2", "sw2", "el2", "rot2", "shw2", "old",
                    "hand", "work_dir", "stored_path"])
        for i, r in enumerate(kept):
            w.writerow([r["label_id"], r["video_id"], r["video"], r["group"], r["t"],
                        r.get("frame", ""), r["cat"], y[i], int(pred[i]),
                        int(pred[i] == y[i])] + [r[c] for c in ALL2D]
                       + [r.get("hand", ""), r.get("work_dir", ""), r.get("stored_path", "")])

    # ---- 诊断：GroupKFold 和 LOSO 的预测是不是真的不一样 ----
    a = preds["GroupKFold"].get("all2d")
    b = preds["LeaveOneGroupOut"].get("all2d")
    res["diag"] = {"gkf_vs_logo_same": (a is not None and b is not None
                                        and len(a) == len(b) and bool((a == b).all())),
                   "gkf_vs_logo_diff": int((a != b).sum()) if a is not None and b is not None else -1}

    # ---- 打印 ----
    def line(name, m):
        return ("%-10s n=%3d  正手召回 %5.3f  反手召回 %5.3f  平衡 %5.3f  macroF1 %5.3f"
                % (name, m["n"], m["rec_pos"], m["rec_neg"], m["bal_acc"], m["macro_f1"]))

    print("=== 数据 ===")
    print("拍数 %d（正 %d / 反 %d），分组 %d，GroupKFold %d 折"
          % (len(rows), res["n_pos"], res["n_neg"], n_g, n_splits))
    print()
    print("=== 基线（全猜反手）===")
    print(line("all反手", res["baseline"]["all_backhand"]))
    for tag in ("GroupKFold", "LeaveOneGroupOut"):
        print()
        print("=== %s ===" % tag)
        for sname in SETS:
            print(line(sname, res["cv"][tag][sname]))
        print("-- 单特征阈值（阈值在训练折上挑）--")
        for col in ALL2D:
            m = res["single_thr"][tag][col]
            print("%-6s 平衡 %5.3f  正手召回 %5.3f  反手召回 %5.3f  阈值中位 %s"
                  % (col, m["bal_acc"], m["rec_pos"], m["rec_neg"],
                     np.median(m["thr_per_fold"])))
    print()
    print("=== 单特征 AUC（总体 / 组内去均值）===")
    for col in ALL2D:
        d = res["feat_auc"][col]
        print("%-5s n=%3d  总体 %.3f  组内去均值 %.3f" % (col, d["n"], d["auc"], d["auc_centered"]))
    print("GroupKFold 与 LOSO 的逐拍预测不同条数：%d（0 = 两种分折完全一样，要看是不是写错了）"
          % res["diag"]["gkf_vs_logo_diff"])
    print()
    print("=== 场次内（两类都 ≥5 拍）===")
    for r in res["per_group"]:
        print("%-28s 正 %3d 反 %3d  正手召回 %5.3f  反手召回 %5.3f  平衡 %5.3f"
              % (r["group"][:28], r["n_pos"], r["n_neg"], r["rec_pos"], r["rec_neg"],
                 r["bal_acc"]))

    path = os.path.join(OUT, "eval%s.json" % args.suffix)
    old = {}
    if os.path.exists(path):
        try:
            old = json.load(open(path, encoding="utf-8"))
        except Exception:
            old = {}
    old.update({k: v for k, v in res.items() if not k.startswith("_")})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    print()
    print("写出 %s" % path)


if __name__ == "__main__":
    main()
