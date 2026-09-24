# -*- coding: utf-8 -*-
"""标注台上的候选拍,和训练真正用得上的拍,差多少?(任务 18B,只量不改)

## 为什么要量

13B 里有 19~20 条人工标注因为"标注时刻前后 1.5 秒内没有挥拍"进不了训练。
两边用的是**同一个**挥拍检测(`compare_to_reference.find_contacts`),但:

    标注台候选(server._hints)   全部检出的挥拍,时刻往前挪 0.12s 方便暂停
    训练取样(stroke_features.extract_strokes)
                                 有球轨迹文件时只留"±0.3s 内有击球"的;
                                 窗口贴着片头片尾、不足 6 帧的也丢掉

于是人可能认真标了一拍,训练那边却因为球验证把那一拍筛掉了 ——
标了等于没标,而且谁都不知道。**不量清楚之前不改。**

## 量什么

每段视频:
  候选数 / 训练能用的数 / 被筛掉的数(及原因:球验证 or 贴边)
  反过来:训练能用、但标注台上没有对应候选的(理论上应为 0,要验证)
  以及**人工标注落在"被筛掉的候选"上**的条数 —— 那是真正白标的

    python analysis/label_candidates_vs_training.py
    python analysis/label_candidates_vs_training.py --csv 结果.csv
"""
import argparse
import csv
import glob
import os
import sqlite3
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "backend"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from compare_to_reference import (read_angle_csv, find_contacts,  # noqa
                                  infer_fps, load_ball_hits)
from stroke_features import extract_strokes  # noqa

UI_SHIFT = 0.12       # 标注台把候选往前挪的秒数(server._hints 里写死的)
MATCH_TOL = 0.05      # 两边是同一个检测器,帧号一致;留一点取整余量
LABEL_TOL = 1.5       # 训练那边人工标注配拍的容差(retrain_with_labels)
BALL_TOL = 0.3        # extract_strokes 的 ball_match_tol


def per_video(wd):
    """→ dict 或 None(没有角度表)。"""
    ac = glob.glob(os.path.join(glob.escape(wd), "*_angles.csv"))
    if not ac:
        return None
    bc = glob.glob(os.path.join(glob.escape(wd), "*_ball.csv"))
    cols = read_angle_csv(ac[0])
    f = infer_fps(cols)
    contacts = find_contacts(cols["wrist_speed_px_s"], f)
    cand = np.array([c / f for c in contacts])          # 候选的真实触球时刻
    try:
        _X, t_train, _ = extract_strokes(ac[0], bc[0] if bc else None)
        t_train = np.asarray(t_train, float)
    except Exception as e:
        return {"错误": str(e)}
    hits = None
    if bc:
        try:
            hits = load_ball_hits(bc[0])
        except Exception:
            hits = None
    dropped_ball, dropped_edge = [], []
    for t in cand:
        if len(t_train) and np.min(np.abs(t_train - t)) <= MATCH_TOL:
            continue
        if hits is not None and len(hits) and np.min(np.abs(hits - t)) > BALL_TOL:
            dropped_ball.append(t)
        else:
            dropped_edge.append(t)
    extra = [t for t in t_train
             if not len(cand) or np.min(np.abs(cand - t)) > MATCH_TOL]
    return {"候选": len(cand), "训练能用": len(t_train),
            "球验证筛掉": len(dropped_ball), "贴边或其他": len(dropped_edge),
            "训练有但候选没有": len(extra), "有球文件": bool(bc),
            "_cand": cand, "_train": t_train,
            "_dropped": np.array(dropped_ball + dropped_edge)}


def main():
    ap = argparse.ArgumentParser(description="标注台候选拍 vs 训练可用拍")
    ap.add_argument("--csv", help="按视频的结果另存一份")
    a = ap.parse_args()
    import db as D
    con = sqlite3.connect("file:" + D.DB_PATH.replace("\\", "/") + "?mode=ro",
                          uri=True)
    con.row_factory = sqlite3.Row
    vids = con.execute("SELECT id, orig_name, work_dir FROM videos"
                       " WHERE status='processed' AND work_dir IS NOT NULL"
                       " ORDER BY id").fetchall()
    labels = {}
    for r in con.execute("SELECT video_id, t_sec, labeler_id FROM labels"
                         " WHERE deleted_at IS NULL"):
        labels.setdefault(r["video_id"], []).append((r["t_sec"], r["labeler_id"]))

    rows, tot = [], {"候选": 0, "训练能用": 0, "球验证筛掉": 0, "贴边或其他": 0,
                     "训练有但候选没有": 0}
    lab_tot = {"标注": 0, "落在被筛掉的候选上": 0, "附近没有任何候选": 0}
    n_err = 0
    for v in vids:
        wd = v["work_dir"]
        if not wd or not os.path.isdir(wd):
            continue
        d = per_video(wd)
        if d is None:
            continue
        if "错误" in d:
            n_err += 1
            continue
        for k in tot:
            tot[k] += d[k]
        # 人工标注的去向:落在哪种拍上
        n_on_dropped = n_no_cand = 0
        for t_lab, _who in labels.get(v["id"], []):
            lab_tot["标注"] += 1
            near_train = (len(d["_train"]) and
                          np.min(np.abs(d["_train"] - t_lab)) <= LABEL_TOL)
            if near_train:
                continue
            near_drop = (len(d["_dropped"]) and
                         np.min(np.abs(d["_dropped"] - t_lab)) <= LABEL_TOL)
            if near_drop:
                n_on_dropped += 1
            else:
                n_no_cand += 1
        lab_tot["落在被筛掉的候选上"] += n_on_dropped
        lab_tot["附近没有任何候选"] += n_no_cand
        rows.append({"视频": v["id"], "名字": v["orig_name"],
                     "候选": d["候选"], "训练能用": d["训练能用"],
                     "球验证筛掉": d["球验证筛掉"], "贴边或其他": d["贴边或其他"],
                     "筛掉比例": round((d["候选"] - d["训练能用"]) / d["候选"], 3)
                     if d["候选"] else 0.0,
                     "训练有但候选没有": d["训练有但候选没有"],
                     "有球文件": "有" if d["有球文件"] else "无",
                     "白标的人工标注": n_on_dropped})

    print("=" * 74)
    print("标注台候选拍 vs 训练可用拍  —— %d 段视频(另 %d 段读不了)"
          % (len(rows), n_err))
    print("=" * 74)
    c = tot["候选"]
    print("候选(标注台灰色刻度)合计 %d 拍;训练能用 %d 拍" % (c, tot["训练能用"]))
    print("  被筛掉 %d 拍(%.1f%%):球验证筛掉 %d,贴边或其他 %d"
          % (c - tot["训练能用"], 100.0 * (c - tot["训练能用"]) / max(1, c),
             tot["球验证筛掉"], tot["贴边或其他"]))
    print("  反过来:训练能用、但标注台上没有对应候选的 %d 拍" % tot["训练有但候选没有"])
    have_ball = [r for r in rows if r["有球文件"] == "有"]
    print("\n有球轨迹文件的视频 %d 段(只有这些会被球验证筛);没有的 %d 段"
          "(候选 = 训练,一拍不筛)" % (len(have_ball), len(rows) - len(have_ball)))
    if have_ball:
        rs = sorted(r["筛掉比例"] for r in have_ball)
        print("  这些视频的筛掉比例:中位 %.0f%%,最少 %.0f%%,最多 %.0f%%"
              % (100 * rs[len(rs) // 2], 100 * rs[0], 100 * rs[-1]))
    print("\n生效标注 %d 条的去向:" % lab_tot["标注"])
    print("  1.5s 内有训练能用的拍(能进训练) %d 条"
          % (lab_tot["标注"] - lab_tot["落在被筛掉的候选上"] - lab_tot["附近没有任何候选"]))
    print("  **落在被筛掉的候选上(标了但训练用不上)** %d 条"
          % lab_tot["落在被筛掉的候选上"])
    print("  附近根本没有检出挥拍 %d 条" % lab_tot["附近没有任何候选"])

    print("\n筛掉比例最高的 15 段(有球文件的):")
    print("%-6s%-40s%6s%8s%8s%8s%8s" % ("视频", "名字", "候选", "训练用", "球筛",
                                        "比例", "白标"))
    for r in sorted(have_ball, key=lambda r: -r["筛掉比例"])[:15]:
        print("#%-5s%-40s%6d%8d%8d%7.0f%%%8d"
              % (r["视频"], (r["名字"] or "")[:38], r["候选"], r["训练能用"],
                 r["球验证筛掉"], 100 * r["筛掉比例"], r["白标的人工标注"]))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\n按视频的明细:%s" % a.csv)


if __name__ == "__main__":
    main()
