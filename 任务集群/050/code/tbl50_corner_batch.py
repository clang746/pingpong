# -*- coding: utf-8 -*-
"""任务-050 角点批量复评：五折 / 新场次 / 五档学习曲线 / 粗定位-精配准 / 视频轨迹。

输出 /gemini/data-1/tbl50_human_all/corner_batch.json，并打印一张可直接粘进 md 的表。
每行：参考帧数 · 配对帧数 · 缺失 · 线中位 · 四角平均中位 / p90 · 最差角中位 / p90 · 四角全≤5%。
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_corner_eval import agg, frame_metrics  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
CV = "/gemini/data-1/tbl50_cv"


def load_pred(p):
    j = json.load(open(p, encoding="utf-8"))
    return j["frames"] if isinstance(j, dict) and "frames" in j else j


def run(tag, pred_path, ref_eval, LAB, GT, converter=None):
    ref = [r["frame_id"] for r in json.load(open(ref_eval, encoding="utf-8"))]
    P = load_pred(pred_path)
    if converter:
        P = converter(P, LAB)
    rows, miss, skip = [], [], 0
    for fid in ref:
        if fid not in GT or fid not in LAB:
            skip += 1
            continue
        if fid not in P:
            miss.append(fid)
            continue
        rows.append(dict(frame_id=fid, **frame_metrics(P[fid], GT[fid], LAB[fid]["lines"])))
    ok = [r for r in rows if r.get("mean") is not None]
    return dict(tag=tag, pred=pred_path, ref=ref_eval, n_ref=len(ref), n_paired=len(rows),
                n_missing=len(miss), missing=miss[:10], n_skip=skip,
                n_invalid=len(rows) - len(ok),
                line=agg(rows, "line"), mean=agg(ok, "mean"), worst=agg(ok, "worst"),
                tan=agg(ok, "tan_med"), nor=agg(ok, "nor_med"),
                all_le5=int(sum(1 for r in ok if r["worst"] <= 5.0)), n_valid=len(ok),
                rows=rows)


def main():
    GT = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    jobs = []
    # 五折（各自留出）
    for k in range(5):
        jobs.append(("CV fold%d（留出）" % k, os.path.join(CV, "pred_cv_fold%d_ho_ref.json" % k),
                     os.path.join(CV, "eval_cv_fold%d_ho_ref.json" % k), None))
    jobs.append(("CV 合并（101 帧）", os.path.join(CV, "pred_cv_all_ref.json"),
                 os.path.join(CV, "eval_cv_all_ref.json"), None))
    jobs.append(("新场次 64 帧", os.path.join(A, "pred_ext_fold0_ref.json"),
                 os.path.join(A, "eval_ext_new.json"), None))
    for N in (0, 10, 20, 30, 40):
        jobs.append(("学习曲线 N=%d" % N, os.path.join(CV, "pred_curve2_%d_ho_ref.json" % N),
                     os.path.join(CV, "eval_curve2_%d.json" % N), None))
    jobs.append(("主模型 粗定位（未精配准）", os.path.join(A, "pred_al40.json"),
                 os.path.join(A, "eval_al40_ref.json"), None))
    jobs.append(("主模型 精配准", os.path.join(A, "pred_al40_ref.json"),
                 os.path.join(A, "eval_al40_ref.json"), None))

    out = []
    for tag, pred, ref, conv in jobs:
        if not (os.path.exists(pred) and os.path.exists(ref)):
            print("跳过（缺文件）", tag, os.path.basename(pred)); continue
        r = run(tag, pred, ref, LAB, GT, conv)
        out.append(r)
        print("%-26s 参考%3d 配对%3d 缺%2d | 线%5.2f%% | 角中位%6.2f%% p90%6.2f%% | 最差角中位%6.2f%% p90%6.2f%% | 全≤5%% %3d/%3d"
              % (tag, r["n_ref"], r["n_paired"], r["n_missing"], r["line"].get("median") or -1,
                 r["mean"].get("median") or -1, r["mean"].get("p90") or -1,
                 r["worst"].get("median") or -1, r["worst"].get("p90") or -1,
                 r["all_le5"], r["n_valid"]), flush=True)

    # 视频轨迹：tracks_all 用帧号，需要 frame_no→frame_id；稳定化版只算 show=1 的帧
    T = json.load(open("/gemini/data-1/tbl50_human/tracks_all.json", encoding="utf-8"))
    S = json.load(open("/gemini/data-1/tbl50_human/tracks_stab.json", encoding="utf-8"))["videos"]
    for tag, src, only_shown in (("视频原始轨迹", T, False), ("视频稳定化后显示的帧", S, True)):
        rows = []
        for fid, r in LAB.items():
            vid = str(r["video_id"])
            if fid not in GT or vid not in src or not src[vid].get("ok", True):
                continue
            n = str(int(r["frame_no"]))
            fr = src[vid].get("frames", {})
            if n not in fr:
                continue
            if only_shown and src[vid].get("show", {}).get(n, 1) != 1:
                continue
            rows.append(dict(frame_id=fid, **frame_metrics(fr[n], GT[fid], r["lines"])))
        ok = [x for x in rows if x.get("mean") is not None]
        out.append(dict(tag=tag, n_ref=len(rows), n_paired=len(rows), n_missing=0,
                        n_invalid=len(rows) - len(ok), line=agg(rows, "line"),
                        mean=agg(ok, "mean"), worst=agg(ok, "worst"),
                        tan=agg(ok, "tan_med"), nor=agg(ok, "nor_med"),
                        all_le5=int(sum(1 for x in ok if x["worst"] <= 5.0)), n_valid=len(ok),
                        rows=rows))
        r = out[-1]
        print("%-26s 参考%3d 配对%3d | 线%5.2f%% | 角中位%6.2f%% p90%6.2f%% | 最差角中位%6.2f%% p90%6.2f%% | 全≤5%% %3d/%3d"
              % (tag, r["n_ref"], r["n_paired"], r["line"].get("median") or -1,
                 r["mean"].get("median") or -1, r["mean"].get("p90") or -1,
                 r["worst"].get("median") or -1, r["worst"].get("p90") or -1,
                 r["all_le5"], r["n_valid"]), flush=True)

    json.dump(out, open(os.path.join(A, "corner_batch.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nCORNER_BATCH_OK ->", os.path.join(A, "corner_batch.json"))


if __name__ == "__main__":
    main()
