# -*- coding: utf-8 -*-
"""任务-058 续单 · 时间表（快速版）：容器元数据，秒级建 72 段。

与 rv58_timebase.py（逐帧 pts，精确但慢）的区别：
- 快速版假设 CFR（恒定帧率），用 cv2 的 FPS/FRAME_COUNT + PyAV 的 start_time；
- 精确版的逐帧 pts 用于**校验这个假设**（只在几个代表段上跑）。

输出同格式：/gemini/data-1/wb058/timebase_fast.json
  rows = [[k, tau, src_frame, src_time], ...]，src_time = t0 + src_frame/fps（CFR）
"""
import argparse
import json
import os

import numpy as np

VIDEO_DIR = "/gemini/data-1/videos"
OUT = "/gemini/data-1/wb058/timebase_fast.json"
SEGS = "/gemini/data-1/wb058/segs058.json"
FPS = 30.0


def probe(vid):
    import cv2
    p = os.path.join(VIDEO_DIR, "v%d.mp4" % vid)
    if not os.path.exists(p):
        return None
    c = cv2.VideoCapture(p)
    fps = float(c.get(cv2.CAP_PROP_FPS))
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    if fps <= 0 or n <= 0:
        return None
    try:
        import av
        with av.open(p) as ct:
            vs = ct.streams.video[0]
            t0 = float(vs.start_time * vs.time_base) if vs.start_time is not None else 0.0
            if vs.average_rate:
                fps2 = float(vs.average_rate)
            else:
                fps2 = fps
    except Exception:
        t0, fps2 = 0.0, fps
    return dict(fps=float(fps), fps_av=float(fps2), n=int(n), t0=float(t0),
                dur=float(n / fps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segs", default=SEGS)
    a = ap.parse_args()
    segs = json.load(open(a.segs, encoding="utf-8"))
    out, warns = {}, []
    print("%-6s %8s %8s %7s %9s %7s %s" % ("视频", "cv2fps", "avgfps", "帧", "时长s", "K30", "提示"))
    for s in segs:
        v = int(s["video_id"])
        d = probe(v)
        if d is None:
            print("v%-5d !! 读不到" % v)
            continue
        dur = d["dur"]
        K = int(np.floor(dur * FPS + 1e-6))
        tau = np.arange(K, dtype=np.float64) / FPS
        src = np.clip(np.round(tau * d["fps"]).astype(np.int64), 0, d["n"] - 1)
        st = d["t0"] + src / d["fps"]
        rows = np.stack([np.arange(K), tau, src, st], axis=1)
        reuse = int(K - len(np.unique(src)))
        dev = abs(d["fps"] - FPS) / FPS
        w = []
        if dev > 0.01:
            w.append("帧率差%.0f%%" % (100 * dev))
        if reuse:
            w.append("重复%d" % reuse)
        if abs(d["fps"] - d["fps_av"]) > 0.01:
            w.append("cv2/av fps 不一致 %.3f/%.3f" % (d["fps"], d["fps_av"]))
        out["v%d" % v] = dict(src_fps=round(d["fps"], 5), fps_av=round(d["fps_av"], 5), src_n=d["n"],
                              src_dur=round(dur, 3), t0=round(d["t0"], 6), K=K,
                              reuse=reuse, warn=w, rows=rows.tolist())
        if w:
            warns.append((v, w))
        print("%-6s %8.3f %8.3f %7d %9.2f %7d %s" % ("v%d" % v, d["fps"], d["fps_av"], d["n"], dur, K, "; ".join(w)))
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("\n写 %s：%d 段；需要重采样的段 %d" % (OUT, len(out), len(warns)))
    print("需要重采样：", [w[0] for w in warns])


if __name__ == "__main__":
    main()
