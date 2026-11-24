#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查二：背景闪不闪 —— 图片版 vs 视频版。

    python analysis/depth27_check_flicker.py --model dav2_l
    python analysis/depth27_check_flicker.py --model vda_l --input-size 392

## 原理

图片版每帧单独算，同一面墙这一帧近、下一帧远，会"闪"；视频版就是为解决这个
做的。镜头不动时，背景深度应该基本不变。所以：

  1. 每段在第 1 步的窗口里取连续 150 帧（5 秒）；
  2. 背景掩膜 = 去掉台面多边形、去掉每帧人框外扩 30 像素之后剩下的像素；
  3. 图片版每帧尺度不一样，**先把每一帧对第一帧做一次 a·x + b 对齐**
     （只用背景像素），视频版也做同样的对齐，保证公平；
  4. 每个像素算两个数：时间上的标准差 ÷ 均值（相对闪烁）、相邻帧变化的中位数；
     取所有背景像素的中位数；
  5. 图（给用户看，AI 不开）：随便挑一个背景点，画它的深度随时间曲线。

## 输出

  - `闪烁检查_<model>.csv`：每段一行
  - `闪烁/<clip>_<model>.png`：背景点深度-时间曲线
"""
import argparse
import csv
import io
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import depth27_run as R          # noqa: E402
import depth27_paths as P        # noqa: E402

PERSON_PAD = 30
MAX_BG_SAMPLE = 200000

# kp npz 在网盘上，读一次要一两秒；每帧重读会把整段拖到几分钟。
_KP_CACHE = {}


def _kp(vid):
    if vid not in _KP_CACHE:
        p = os.path.join(P.wb11(), "clips", "%d_kp.npz" % vid)
        _KP_CACHE[vid] = np.load(p, allow_pickle=True) if os.path.isfile(p) else None
    return _KP_CACHE[vid]


def load_clips():
    p = os.path.join(P.out_dir(), "clips.csv")
    rows = []
    if os.path.isfile(p):
        with io.open(p, "r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    return rows


def person_bbox(vid, frame, tol=15):
    d = _kp(vid)
    if d is None or "kpts" not in d.files:
        return None
    frames = np.asarray(d["frames"]).astype(int)
    idx = int(np.argmin(np.abs(frames - frame)))
    if abs(int(frames[idx]) - frame) > tol:
        return None
    kp = d["kpts"][idx]
    sc = d["scores"][idx] if "scores" in d.files else np.ones(len(kp))
    pts = kp[sc > 0.3]
    if len(pts) < 3:
        return None
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return (x0 - PERSON_PAD, y0 - PERSON_PAD, x1 + PERSON_PAD, y1 + PERSON_PAD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(R.MODELS))
    ap.add_argument("--clips", default="", help="视频id逗号分隔，默认 clips.csv 全部")
    ap.add_argument("--nframes", type=int, default=150)
    ap.add_argument("--input-size", type=int, default=518)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = a.out or P.out_dir()
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "闪烁"), exist_ok=True)

    clips = load_clips()
    if a.clips:
        want = {int(x) for x in a.clips.split(",")}
        clips = [c for c in clips if int(c["id"]) in want]
    if not clips:
        print("[错] clips.csv 里没有要跑的段")
        return 2

    import torch
    if torch.cuda.is_available():
        fb, tb = torch.cuda.mem_get_info()
        print("GPU %s 空闲 %.2f/%.2f GB" % (torch.cuda.get_device_name(0),
                                          fb / 1e9, tb / 1e9))
    fam = R.MODELS[a.model][0]
    model, ckpt, kind, extra = R.build_model(a.model, "cuda")
    print("模型 %s kind=%s %s  输入尺寸 %d" % (a.model, kind, extra, a.input_size))

    rows = []
    for c in clips:
        vid = int(c["id"])
        vp = P.video_path(vid, c["path"])
        if not vp:
            print("[跳] v%d 视频不在" % vid)
            continue
        ws, we = int(c["win_start"]), int(c["win_end"])
        n = min(a.nframes, we - ws + 1)
        ids = list(range(ws, ws + n))
        frames, fps, (h, w), got = R.read_frames(vp, ids)
        print("v%d 取 %d 帧 %dx%d" % (vid, len(frames), w, h))

        # 台面掩膜
        mc = np.zeros((h, w), np.uint8)
        corners = np.asarray(__import__("json").loads(c["corners"]), float)
        cv2.fillPoly(mc, [corners.astype(np.int32)], 1)
        masks = []
        for fid in got:
            m = (mc == 0)
            bb = person_bbox(vid, fid)
            if bb is not None:
                x0, y0, x1, y1 = [int(round(v)) for v in bb]
                m[max(0, y0):min(h, y1 + 1), max(0, x0):min(w, x1 + 1)] = False
            masks.append(m)
        common = np.logical_and.reduce(masks)
        frac = common.mean()
        if frac < 0.20:
            print("  [跳] 背景只剩 %.1f%% 画面（<20%%）" % (frac * 100))
            rows.append(dict(vid=vid, model=a.model, input_size=a.input_size,
                             n_frames=len(got), rel_flicker_med="", adj_diff_med="",
                             bg_px=int(common.sum()), note="背景<20%，跳过"))
            continue

        # 深度
        if fam in ("dav2", "dav2m", "depthpro"):
            ds = [np.asarray(model.infer_image(fr.astype(np.float32) / 255.0,
                                               a.input_size), np.float32)
                  for fr in frames]
            ds = np.stack(ds)
        else:
            arr = np.stack(frames)
            d, _ = model.infer_video_depth(arr, fps, input_size=a.input_size,
                                           device="cuda", fp32=False)
            ds = np.asarray(d, np.float32)

        # 背景像素（抽样）
        ys, xs = np.nonzero(common)
        if len(ys) > MAX_BG_SAMPLE:
            sel = np.linspace(0, len(ys) - 1, MAX_BG_SAMPLE).astype(int)
            ys, xs = ys[sel], xs[sel]
        stack = ds[:, ys, xs].astype(np.float64)     # (N, M)
        # 对齐到第一帧
        p0 = stack[0]
        A = np.stack([p0, np.ones_like(p0)], axis=1)  # (M,2)
        aligned = np.empty_like(stack)
        aligned[0] = stack[0]
        for i in range(1, len(stack)):
            coef, *_ = np.linalg.lstsq(A, stack[i], rcond=None)
            aligned[i] = coef[0] * stack[i] + coef[1]

        mean = aligned.mean(axis=0)
        std = aligned.std(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = std / np.abs(mean)
        rel = rel[np.isfinite(rel)]
        adj = np.median(np.abs(np.diff(aligned, axis=0)), axis=0)
        rel_med = float(np.median(rel))
        adj_med = float(np.median(adj))
        print("  rel=%.5f  adj=%.5f  bg=%d px" % (rel_med, adj_med, len(ys)))

        rows.append(dict(vid=vid, model=a.model, input_size=a.input_size,
                         n_frames=len(got), rel_flicker_med=round(rel_med, 6),
                         adj_diff_med=round(adj_med, 6), bg_px=int(len(ys)), note=""))

        # 曲线：取 rel 中位的那个像素
        order = np.argsort(np.where(np.isfinite(std / np.abs(mean)),
                                    std / np.abs(mean), np.nan))
        pick = int(order[len(order) // 2]) if len(order) else 0
        ts = np.asarray(got) / float(fps)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 2.6), dpi=110)
            ax.plot(ts, aligned[:, pick], lw=1.2)
            ax.set_xlabel("t (s)"); ax.set_ylabel("depth (aligned)")
            ax.set_title("v%d %s  background point depth" % (vid, a.model), fontsize=9)
            fig.tight_layout()
            png = os.path.join(out, "闪烁", "%d_%s.png" % (vid, a.model))
            fig.savefig(png); plt.close(fig)
            print("  曲线 %s" % png)
        except Exception as e:
            print("  [警] 曲线没画出来: %r" % e)

    p = os.path.join(out, "闪烁检查_%s.csv" % a.model)
    if rows:
        with io.open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print("写出", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
