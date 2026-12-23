#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 5 步第 4 小点：前后帧跳动（本机/服务器 CPU 都能跑，不占显存）。

对每张难画面，取 frame-2..frame+2 共 5 帧，用 rtmlib 跑两个候选同门模型
（Body=performance / Wholebody），算「这一帧的 12 关节离这 5 帧中位位置有多远」，
按躯干长归一。跳动大 = 这个模型在这一帧不稳。

balanced 在平台 npz 里只有难画面帧本身，没有前后帧，算不了 —— 如实记 "na"。

命令：
    python judge34_temporal.py --csv 挑中的画面.csv --videos /gemini/data-1/videos \
        --out /gemini/code/zoo/judge34/out/seq_jitter.csv --half 2
"""

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

J12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]     # 肩肘腕髋膝踝
THR = 0.3


def torso_of(kp, sc, thr=THR):
    """躯干长（两肩中点到两髋中点）与中心；点不够返回 None。"""
    if min(sc[5], sc[6], sc[11], sc[12]) < thr:
        return None
    s = (kp[5] + kp[6]) / 2.0
    h = (kp[11] + kp[12]) / 2.0
    L = float(np.hypot(*(s - h)))
    if L < 5:
        return None
    return (s + h) / 2.0, L


def pick_person(kps, scs, ref=None):
    """ref=None 取面积最大；否则取躯干中心离 ref 最近。"""
    best, bestd = None, 1e18
    for k, s in zip(kps, scs):
        k = np.asarray(k, float); s = np.asarray(s, float)
        if s[:17].max() < THR:
            continue
        t = torso_of(k, s)
        if t is None:
            continue
        if ref is None:
            w = k[:, 0].max() - k[:, 0].min()
            h = k[:, 1].max() - k[:, 1].min()
            d = -(w * h)                     # 面积越大越好 → 取负
        else:
            d = float(np.hypot(*(t[0] - ref)))
        if d < bestd:
            best, bestd = (k, s), d
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--video-map", default="", help="可选 json：video_id -> 本机视频路径")
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu 太慢（约 1 分钟/帧），有卡就用 cuda")
    args = ap.parse_args()

    from rtmlib import Body, Wholebody
    from video_io import open_video

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    if args.limit:
        rows = rows[:args.limit]
    vmap = {}
    if args.video_map and os.path.isfile(args.video_map):
        vmap = json.load(open(args.video_map, encoding="utf-8"))

    models = {
        "performance": Body(mode="performance", device=args.device, backend="onnxruntime"),
        "wholebody": Wholebody(mode="performance", device=args.device, backend="onnxruntime"),
    }
    print("两个模型已加载", flush=True)

    out, n_skip = [], 0
    for ri, r in enumerate(rows, 1):
        vid = str(r["video_id"]); f0 = int(r["frame"])
        vp = vmap.get(vid) or os.path.join(args.videos, "v%s.mp4" % vid)
        if not os.path.isfile(vp):
            n_skip += 1
            continue
        cap = open_video(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want = [f for f in range(f0 - args.half, f0 + args.half + 1) if 0 <= f < total]
        frames = {}
        for f in want:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if ok:
                frames[f] = img
        cap.release()
        if f0 not in frames:
            n_skip += 1
            continue

        for mname, mdl in models.items():
            got = {}
            for f, img in frames.items():
                kps, scs = mdl(img)
                if len(kps) == 0:
                    continue
                got[f] = (np.asarray(kps, float), np.asarray(scs, float))
            if f0 not in got:
                out.append({"category": r["category"], "video_id": vid, "frame": f0,
                            "model": mname, "jitter": "", "n_frames": 0,
                            "note": "难画面帧没检出人"})
                continue
            base = pick_person(*got[f0])
            if base is None:
                out.append({"category": r["category"], "video_id": vid, "frame": f0,
                            "model": mname, "jitter": "", "n_frames": 0,
                            "note": "躯干点不足"})
                continue
            bt = torso_of(*base)
            if bt is None:
                out.append({"category": r["category"], "video_id": vid, "frame": f0,
                            "model": mname, "jitter": "", "n_frames": 0,
                            "note": "躯干长算不出"})
                continue
            ref, L = bt
            seq, idx0 = [], None
            for f in want:
                if f not in got:
                    continue
                p = base if f == f0 else pick_person(*got[f], ref=ref)
                if p is None:
                    continue
                k, sc = p
                if torso_of(k, sc) is None:
                    continue
                if f == f0:
                    idx0 = len(seq)
                seq.append(k[J12])
            if len(seq) < 3 or idx0 is None:
                out.append({"category": r["category"], "video_id": vid, "frame": f0,
                            "model": mname, "jitter": "", "n_frames": len(seq),
                            "note": "可用帧不足 3"})
                continue
            arr = np.stack(seq, 0)                      # (n,12,2)
            med = np.median(arr, 0)
            d = np.linalg.norm(arr[idx0] - med, axis=1)
            jit = float(np.median(d)) / L
            out.append({"category": r["category"], "video_id": vid, "frame": f0,
                        "model": mname, "jitter": "%.4f" % jit, "n_frames": len(seq),
                        "note": ""})
        if ri % 10 == 0:
            print("已处理 %d/%d 帧" % (ri, len(rows)), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "frame", "model",
                                          "jitter", "n_frames", "note"])
        w.writeheader(); w.writerows(out)

    # 按类别汇总中位数（判定要用「这一类跳动中位数」）
    byc = {}
    for r in out:
        if r["jitter"]:
            byc.setdefault((r["category"], r["model"]), []).append(float(r["jitter"]))
    med = {("%s|%s" % k): round(float(np.median(v)), 4) for k, v in byc.items()}
    print(json.dumps({"rows": len(out), "skipped": n_skip, "median_by_class": med},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
