# -*- coding: utf-8 -*-
"""任务-058 续单 · 第 1 步：统一时间轴（72 段）。

问题（负责人核对第一轮）：运行版把每个源帧直接拷贝，时间一律写成「序号/30」。
- v105 源 59.94 fps、31.31 秒，骨架末帧标成 62.53 秒（快放 2 倍）
- v113 源 25.00 fps、222.08 秒，骨架末帧标成 185.03 秒（慢放）
- 72 段里 17 段的源平均帧率与 30 相差超过 1%

做法（任务单第 1 条）：
  τₖ = τ₀ + k/30（k = 0..K-1），每个目标时刻取**最近的源显示帧**；
  记录 模型序号 k / 目标时刻 τₖ / 源帧号 / 源显示时刻 pts；
  低帧率片源重复用到同一帧时记下来；缺视频处断开。
给身体、2D 轨迹、手裁剪、标定、考试**共用这一张表**。

输出：/gemini/data-1/wb058/timebase.json
  { "v105": {"src_fps":59.94, "src_n":1877, "src_dur":31.31, "t0":0.0,
             "K":940, "rows":[[k, tau, src_frame, src_pts], ...],
             "reuse": <重复用同一源帧的样点数>, "max_dt": <最大对时差秒>,
             "warn": [...]}, ... }

用法：python rv58_timebase.py [--only 105,113] [--segs <segs.json>]
"""
import argparse
import json
import os
import sys

import numpy as np

VIDEO_DIR = "/gemini/data-1/videos"
OUT = "/gemini/data-1/wb058/timebase.json"
SEGS = "/gemini/data-1/wb058/segs058.json"
TARGET_FPS = 30.0


def read_pts(video):
    """用 PyAV 读逐帧显示时间戳（秒，相对容器起点）。读不到 pts 就用 index/fps 兜底。"""
    import av
    times = []
    with av.open(video) as c:
        vs = c.streams.video[0]
        fps = float(vs.average_rate) if vs.average_rate else float(vs.guessed_rate or 30)
        tb = float(vs.time_base) if vs.time_base else (1.0 / fps)
        for fr in c.decode(video=0):
            if fr.pts is not None:
                times.append(float(fr.pts) * tb)
            else:
                times.append(len(times) / fps)
    return np.asarray(times, np.float64), fps


def build_one(vid):
    p = os.path.join(VIDEO_DIR, "v%d.mp4" % vid)
    if not os.path.exists(p):
        return None, {"why": "缺视频 %s" % p}
    pts, fps = read_pts(p)
    if len(pts) < 2:
        return None, {"why": "帧数不足 %d" % len(pts)}
    # 归一：把第一帧的显示时刻当 0（与标注播放器起点一致）
    t0_raw = float(pts[0])
    tt = pts - t0_raw
    dur = float(tt[-1] - tt[0]) + (1.0 / fps)
    K = int(np.floor(dur * TARGET_FPS + 1e-6))
    tau = np.arange(K, dtype=np.float64) / TARGET_FPS
    # 每个目标时刻取最近的源显示帧
    idx = np.searchsorted(tt, tau)
    idx = np.clip(idx, 1, len(tt) - 1)
    left, right = idx - 1, idx
    choose = np.where(np.abs(tt[left] - tau) <= np.abs(tt[right] - tau), left, right)
    rows = np.stack([np.arange(K), tau, choose.astype(np.int64), tt[choose]], axis=1)
    dt = float(np.max(np.abs(tt[choose] - tau)))
    reuse = int(len(choose) - len(np.unique(choose)))
    warn = []
    if abs(fps - TARGET_FPS) / TARGET_FPS > 0.01:
        warn.append("源帧率 %.2f 与 30 差 %.1f%%（模型需要按本表重采样，否则快放/慢放）"
                    % (fps, 100 * abs(fps - TARGET_FPS) / TARGET_FPS))
    if reuse:
        warn.append("%d 个样点重复用到同一源帧（低帧率）" % reuse)
    if dt > 0.5 / TARGET_FPS:
        warn.append("最大对时差 %.1f ms 超过半帧" % (1000 * dt))
    return dict(src_fps=float(fps), src_n=int(len(pts)), src_dur=round(dur, 3), t0=round(t0_raw, 6),
                K=K, rows=rows.tolist(), reuse=reuse, max_dt=round(dt, 6), warn=warn), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--segs", default=SEGS)
    a = ap.parse_args()
    segs = json.load(open(a.segs, encoding="utf-8"))
    vids = [int(s["video_id"]) for s in segs]
    if a.only:
        want = set(int(x) for x in a.only.split(","))
        vids = [v for v in vids if v in want]
    out = {}
    if os.path.exists(OUT) and a.only:
        out = json.load(open(OUT, encoding="utf-8"))
    print("%-6s %8s %7s %9s %7s %9s %6s %s" %
          ("视频", "源fps", "源帧", "源时长s", "K", "最大对时差ms", "重复", "警告"))
    bad = []
    for v in vids:
        d, err = build_one(v)
        if d is None:
            print("%-6s  !! %s" % ("v%d" % v, err["why"]))
            bad.append((v, err["why"]))
            continue
        out["v%d" % v] = d
        print("%-6s %8.3f %7d %9.2f %7d %9.1f %6d %s" %
              ("v%d" % v, d["src_fps"], d["src_n"], d["src_dur"], d["K"], 1000 * d["max_dt"],
               d["reuse"], "; ".join(d["warn"])[:60]))
    if not a.only:
        json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
        print("\n写 %s：%d 段" % (OUT, len(out)))
    if bad:
        print("失败 %d 段：%s" % (len(bad), bad[:6]))


if __name__ == "__main__":
    main()
