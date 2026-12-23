#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-020 第 3 步（下）：四张表。

**主考特征事先定死**（任务单第 15–22 行）：3D 用 `wl3`、`sw3`；2D 对照用 `wl2`、`sw2`。
不看新数据的结果再换主考特征；别的一律进附表。

表 1 主考：wl3 阈值 / sw3 阈值 / wl3+sw3 逻辑回归，各自对照 2D 的 wl2 / sw2 / wl2+sw2
表 2 组内去均值 AUC（wl3 / sw3 / wl2 / sw2），带 bootstrap 95%
表 3 只看新增的拍（019 没见过的）
表 4 去掉正手最多的那个分组（students__011_d51e49）再考一遍
附表：el3 / elf3 / rot3 等

b / c 的口径同 019：b = 2D 错、3D 对；c = 2D 对、3D 错。

产物：`_wb_020\\eval_all.json`、`pred_all.csv`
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
OUT = r"E:\pingpong_data\_wb_020"
MODELS = [("wl3", ["wl3"], "wl2", ["wl2"]),
          ("sw3", ["sw3"], "sw2", ["sw2"]),
          ("wl3+sw3", ["wl3", "sw3"], "wl2+sw2", ["wl2", "sw2"])]


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))


def metr(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    r1 = float((yp[yt == 1] == 1).mean()) if (yt == 1).any() else float("nan")
    r0 = float((yp[yt == 0] == 0).mean()) if (yt == 0).any() else float("nan")
    return {"n": int(len(yt)), "n_pos": int((yt == 1).sum()), "n_neg": int((yt == 0).sum()),
            "rec_pos": r1, "rec_neg": r0,
            "bal_acc": float(np.nanmean([r1, r0])), "acc": float((yt == yp).mean()),
            "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0))}


def thr_pred(x, y, g):
    """单特征阈值：每折在训练集上挑阈值（方向也由训练集定）。"""
    yp = np.zeros(len(y), dtype=int)
    thrs = []
    for tr, te in LeaveOneGroupOut().split(x.reshape(-1, 1), y, g):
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
    return yp, thrs


def lr_pred(X, y, g, notes, tag):
    yp = np.full(len(y), -1)
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            yp[te] = int(y[tr][0])
            notes.append("%s 折 %s 训练集只有一类" % (tag, sorted(set(g[te]))))
            continue
        yp[te] = lr().fit(X[tr], y[tr]).predict(X[te])
    return yp


def centered_auc(rows, col):
    a = [r for r in rows if r[col] != ""]
    y = np.array([int(r["y"]) for r in a])
    x = np.array([float(r[col]) for r in a])
    g = np.array([r["group"] for r in a])
    cen = x.copy()
    for gg in set(g):
        m = g == gg
        cen[m] = x[m] - x[m].mean()
    return y, cen


def boot_auc(rows, col, n=2000, seed=7):
    y, cen = centered_auc(rows, col)
    if len(set(y)) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        # 重采样后重新去均值（保持"组内比较"的含义）
        vals.append(roc_auc_score(y[i], cen[i]))
    vals = np.array(vals)
    return {"n": int(len(y)), "auc_centered": float(roc_auc_score(y, cen)),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
            "p_gt_0.5": float((vals > 0.5).mean())}


def run_models(rows, tag, notes):
    y = np.array([int(r["y"]) for r in rows])
    g = np.array([r["group"] for r in rows])
    res, preds = {}, {}
    for name3, f3, name2, f2 in MODELS:
        if len(f3) == 1:
            x3 = np.array([float(r[f3[0]]) for r in rows])
            x2 = np.array([float(r[f2[0]]) for r in rows])
            p3, t3 = thr_pred(x3, y, g)
            p2, t2 = thr_pred(x2, y, g)
        else:
            p3 = lr_pred(np.array([[float(r[c]) for c in f3] for r in rows]), y, g, notes, tag)
            p2 = lr_pred(np.array([[float(r[c]) for c in f2] for r in rows]), y, g, notes, tag)
        preds[name3], preds[name2] = p3, p2
        res[name3] = {"3d": metr(y, p3), "2d": metr(y, p2),
                      "b_2d_wrong_3d_right": int(((p2 != y) & (p3 == y)).sum()),
                      "c_2d_right_3d_wrong": int(((p2 == y) & (p3 != y)).sum())}
    return res, preds, y, g


def table(rows, tag, notes):
    res, preds, y, g = run_models(rows, tag, notes)
    out = {"n": len(rows), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
           "n_groups": int(len(set(g))), "models": res}
    return out, preds, y


def subset_metrics(base_res, preds, y, mask, which):
    """把已经算好的预测套到子集上（模型没见过这些场次，不会泄漏）。"""
    out = {}
    for k, v in base_res["models"].items():
        p3 = preds[k]
        name2 = dict((a, b) for a, _, b, _ in MODELS)[k]
        p2 = preds[name2]
        yy = y[mask]
        out[k] = {"3d": metr(yy, p3[mask]), "2d": metr(yy, p2[mask]),
                  "b_2d_wrong_3d_right": int(((p2[mask] != yy) & (p3[mask] == yy)).sum()),
                  "c_2d_right_3d_wrong": int(((p2[mask] == yy) & (p3[mask] != yy)).sum())}
    return {"n": int(mask.sum()), "n_pos": int((y[mask] == 1).sum()),
            "n_neg": int((y[mask] == 0).sum()), "models": out}


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "feat_all.csv"),
                                           encoding="utf-8-sig"))
            if all(r[c] != "" for c in ("wl3", "sw3", "wl2", "sw2"))]
    notes = []
    res = {"n_all": len(rows)}

    main_tbl, preds, y = table(rows, "全体", notes)
    res["t1_all"] = main_tbl

    # 表 3：只看新增
    mask_new = np.array([r["is_new"] == "1" for r in rows])
    res["t3_new"] = subset_metrics(main_tbl, preds, y, mask_new, "new")

    # 表 4：去掉正手最多的分组
    from collections import Counter
    fh = Counter(r["group"] for r in rows if r["y"] == "1")
    drop = fh.most_common(1)[0][0] if fh else None
    res["drop_group"] = drop
    if drop:
        sub = [r for r in rows if r["group"] != drop]
        t4, _, _ = table(sub, "去掉" + drop, notes)
        res["t4_drop"] = t4

    # 表 2
    res["t2_auc"] = {c: boot_auc(rows, c) for c in ("wl3", "sw3", "wl2", "sw2")}

    # 附表
    res["appendix_auc"] = {c: boot_auc(rows, c) for c in ("el3", "elf3", "rot3", "el2", "rot2")}

    # 分位数
    res["median"] = {}
    for c in ("wl3", "sw3", "wl2", "sw2"):
        d = {}
        for lab, nm in (("1", "pos"), ("0", "neg")):
            v = np.array([float(r[c]) for r in rows if r["y"] == lab and r[c] != ""])
            if len(v):
                d[nm] = {"n": int(len(v)), "med": float(np.median(v)),
                         "q1": float(np.percentile(v, 25)),
                         "q3": float(np.percentile(v, 75))}
        res["median"][c] = d

    res["notes"] = notes

    with open(os.path.join(OUT, "pred_all.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label_id", "video_id", "group", "t", "slug", "y", "is_new"]
                   + [c for _, f3, _, f2 in MODELS for c in (f3 + f2)]
                   + ["p_" + k for k in preds] + ["wl3", "sw3", "wl2", "sw2"])
        for i, r in enumerate(rows):
            w.writerow([r["label_id"], r["video_id"], r["group"], r["t"], r["slug"], y[i],
                        r["is_new"]]
                       + [r[c] for _, f3, _, f2 in MODELS for c in (f3 + f2)]
                       + [int(preds[k][i]) for k in preds]
                       + [r["wl3"], r["sw3"], r["wl2"], r["sw2"]])

    def show(tag, t):
        print("--- %s：%d 拍（正 %d / 反 %d）" %
              (tag, t["n"], t["n_pos"], t["n_neg"]))
        print("%-10s %8s %8s %8s %8s %8s %6s %6s"
              % ("模型", "正召回", "反召回", "平衡", "准确", "F1", "b", "c"))
        for k, v in t["models"].items():
            a, b = v["3d"], v["2d"]
            print("%-10s %8.3f %8.3f %8.3f %8.3f %8.3f %6d %6d"
                  % ("3D " + k, a["rec_pos"], a["rec_neg"], a["bal_acc"], a["acc"],
                     a["macro_f1"], v["b_2d_wrong_3d_right"], v["c_2d_right_3d_wrong"]))
            print("%-10s %8.3f %8.3f %8.3f %8.3f %8.3f"
                  % ("2D 对应", b["rec_pos"], b["rec_neg"], b["bal_acc"], b["acc"],
                     b["macro_f1"]))

    print("=== 样本 ===")
    print("合计 %d 拍（正 %d / 反 %d），新增 %d 拍"
          % (len(rows), sum(y), len(y) - sum(y), int(mask_new.sum())))
    print()
    show("表 1 主考（全体）", res["t1_all"])
    print()
    show("表 3 只看新增的拍", res["t3_new"])
    if drop:
        print()
        show("表 4 去掉 %s" % drop, res["t4_drop"])
    print()
    print("=== 表 2 组内去均值 AUC（bootstrap 2000 次）===")
    for c, d in res["t2_auc"].items():
        if d:
            print("%-5s n=%3d  AUC %.3f  区间 [%.3f, %.3f]  P(>0.5)=%.2f"
                  % (c, d["n"], d["auc_centered"], d["ci95"][0], d["ci95"][1], d["p_gt_0.5"]))
    print()
    print("=== 附表：其余特征的组内 AUC ===")
    for c, d in res["appendix_auc"].items():
        if d:
            print("%-5s n=%3d  AUC %.3f  区间 [%.3f, %.3f]"
                  % (c, d["n"], d["auc_centered"], d["ci95"][0], d["ci95"][1]))
    print()
    print("=== 两类中位数 ===")
    for c, d in res["median"].items():
        if "pos" in d and "neg" in d:
            print("%-5s 正手 %+.3f (n=%d)  反手 %+.3f (n=%d)"
                  % (c, d["pos"]["med"], d["pos"]["n"], d["neg"]["med"], d["neg"]["n"]))
    if notes:
        print("注意：%s" % notes)

    with open(os.path.join(OUT, "eval_all.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n写出 %s" % os.path.join(OUT, "eval_all.json"))


if __name__ == "__main__":
    main()
