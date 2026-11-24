#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016：把模型输出的 CSV 和 OpenTTGames 的 ball_markup.json 比。

指标（任务单第 4 步定的口径）：

    召回   有球的帧里，预测离真值 ≤5 px 的比例
    误检率 没球的帧里，模型却说有球的比例
    位置误差 命中帧上的中位/90 分位像素距离

**"没球的帧"只算真值里有记录的**：OpenTTGames 只在事件窗口那 16 帧标了球，
窗口以外的帧不代表"没球"（只是没标）。所以这里分两栏报：

    fp_marked  真值里明确标了 (-1,-1) 的帧（球被挡住/出画），这批是干净的负样本
    fp_unmarked 标注窗口以外的帧 —— 只是"没标"，不等于没球，只作参考
"""

import argparse
import csv
import json
import os
import sys

import numpy as np


def load_pred(path):
    d = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = int(float(r.get("Visibility") or 0))
            if v == 0 or r.get("X") in (None, ""):
                continue
            x, y = float(r["X"]), float(r["Y"])
            if x <= 0 and y <= 0:
                continue
            d[int(float(r["Frame"]))] = (x, y)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--n_frames", type=int, default=0)
    ap.add_argument("--tol", type=float, default=5.0)
    ap.add_argument("--events", default="",
                    help="events_markup.json：给了就只在「事件前4后12帧按 stride 抽」的帧上评测（和训练口径一致）")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--pre", type=int, default=4)
    ap.add_argument("--post", type=int, default=12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    gt = {int(k): (v["x"], v["y"]) for k, v in json.load(open(args.gt)).items()}
    mode = "all_gt"
    if args.events:
        ev = json.load(open(args.events))
        keep = set()
        for e in ev:
            e = int(e)
            for k in range(0, (args.pre + args.post) // args.stride + 1):
                f = e - args.pre + k * args.stride
                if f in gt:
                    keep.add(f)
        gt = {f: v for f, v in gt.items() if f in keep}
        mode = "stride%d" % args.stride
    pred = load_pred(args.pred)

    pos = [f for f, (x, y) in gt.items() if x >= 0 and y >= 0]
    neg = [f for f, (x, y) in gt.items() if x < 0 or y < 0]

    errs, hit = [], 0
    for f in pos:
        p = pred.get(f)
        if p is None:
            continue
        e = float(np.hypot(p[0] - gt[f][0], p[1] - gt[f][1]))
        errs.append(e)
        if e <= args.tol:
            hit += 1

    n_frames = args.n_frames or (max(max(gt) if gt else 0, max(pred) if pred else 0) + 1)
    unmarked = [f for f in pred if f not in gt]

    res = {
        "pred": os.path.basename(args.pred),
        "eval_frames": mode,
        "gt_frames": len(gt),
        "gt_pos_frames": len(pos),
        "gt_neg_frames": len(neg),
        "pred_frames": len(pred),
        "pred_rate_all": round(100.0 * len(pred) / max(1, n_frames), 1),
        "pred_rate_on_gt": round(100.0 * len([f for f in pos if f in pred]) / max(1, len(pos)), 1),
        "recall@%.0fpx" % args.tol: round(100.0 * hit / max(1, len(pos)), 2),
        "n_hit": hit,
        "err_median": round(float(np.median(errs)), 2) if errs else None,
        "err_p90": round(float(np.percentile(errs, 90)), 2) if errs else None,
        "err_mean": round(float(np.mean(errs)), 2) if errs else None,
        "fp_marked": len([f for f in neg if f in pred]),
        "fp_marked_rate": round(100.0 * len([f for f in neg if f in pred]) / max(1, len(neg)), 1),
        "pred_on_unmarked": len(unmarked),
        "pred_on_unmarked_rate": round(100.0 * len(unmarked) / max(1, n_frames - len(gt)), 1),
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
