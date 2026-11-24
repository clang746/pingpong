# -*- coding: utf-8 -*-
"""任务-058 续单 · 按时间表重采样成 30 fps（修快放/慢放）。

为什么必须重采样再做模型：运行版把源帧逐个喂给 GVHMR，时间却按「序号/30」记。
- v105 源 59.94 fps → 模型看到的是 2 倍快放
- v113 源 25.00 fps → 模型看到的是慢放，且 30fps 下要重复插帧
只改产物里的帧率字段**修不了模型已经看过的运动**，所以要在进模型前重采样。

做法：按 timebase_fast.json 的 rows（k, τₖ, src_frame）逐行取源帧，写成恒定 30fps mp4。
同时输出**框的重映射表**（重采样帧 k ← 源帧 src_frame），给 batch 用。

用法：python rv58_resample.py --vids 105,113 --out /gemini/data-1/wb058/resampled
输出：<out>/v{vid}_30fps.mp4 + <out>/v{vid}_map.json（K 行：k → src_frame）
"""
import argparse
import json
import os

import numpy as np

VIDEO_DIR = "/gemini/data-1/videos"
TB = "/gemini/data-1/wb058/timebase_fast.json"


def resample_one(vid, tb, outdir):
    import cv2
    key = "v%d" % vid
    if key not in tb:
        print("v%-4d !! 时间表里没有" % vid)
        return None
    d = tb[key]
    rows = np.asarray(d["rows"], np.float64)          # [k, tau, src_frame, src_time]
    src_idx = rows[:, 2].astype(np.int64)
    src = os.path.join(VIDEO_DIR, "v%d.mp4" % vid)
    if not os.path.exists(src):
        print("v%-4d !! 缺源视频" % vid)
        return None
    cap = cv2.VideoCapture(src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    os.makedirs(outdir, exist_ok=True)
    dst = os.path.join(outdir, "v%d_30fps.mp4" % vid)
    vw = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    # 顺序读（不逐帧 seek，省时间）：按 src_idx 递增取
    want = np.unique(src_idx)
    got = {}
    fi = 0
    wi = 0
    while wi < len(want) and fi < n_src:
        ok, fr = cap.read()
        if not ok:
            break
        if fi == want[wi]:
            got[int(fi)] = fr.copy()
            wi += 1
        fi += 1
    cap.release()
    n_missing = 0
    for k in src_idx:
        fr = got.get(int(k))
        if fr is None:
            n_missing += 1
            fr = np.zeros((h, w, 3), np.uint8)          # 缺帧用黑帧占位（会被记录）
        vw.write(fr)
    vw.release()
    mp = os.path.join(outdir, "v%d_map.json" % vid)
    json.dump(dict(video_id=vid, src_fps=d["src_fps"], K=int(d["K"]),
                   src_frame=[int(x) for x in src_idx], missing=int(n_missing)),
              open(mp, "w", encoding="utf-8"), ensure_ascii=False)
    print("v%-4d %d → %d 帧（缺 %d）%dx%d  %s" % (vid, n_src, d["K"], n_missing, w, h, dst))
    return dict(vid=vid, K=int(d["K"]), missing=n_missing, dst=dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", required=True)
    ap.add_argument("--out", default="/gemini/data-1/wb058/resampled")
    a = ap.parse_args()
    tb = json.load(open(TB, encoding="utf-8"))
    res = []
    for v in a.vids.split(","):
        r = resample_one(int(v), tb, a.out)
        if r:
            res.append(r)
    print("\n完成 %d 段" % len(res))


if __name__ == "__main__":
    main()
