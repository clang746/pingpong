#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016 第 1 步：用**现在**的球追踪器重跑老方法基线。

## 为什么要重跑

`reference_analysis` 里现成的 48 份 `*_ball.csv` 全是 7–8 月生成的，
比 2026-09-05 换成"按重力挑点"的版本还早。直接拿它们量出来的
「0/21 过关」量的是更老那一版，不能当老方法的基线。

## 做法

对任务单指定的 9 个视频，各跑**前 60 秒**：

    ball_tracker.track_ball_segments(灰度帧)   ← 老方法本体，只 import 不改
    每次读 900 帧、相邻两块重叠 12 帧            ← 照抄 ball_landing.analyze

分块是因为整片 720p 一次读进内存会爆（这台机器可用内存只有几百 MB）。

输出 `<out>/<视频号>_ball.csv`，表头和 `batch_ball_tracks.py` 一样：
`frame,time_s,x_px,y_px`，看不见的帧留空。

量尺：`ball_quality.flight_quality(csv, torso)`，
torso = `growth_metrics._torso_len(compare_to_reference.read_angle_csv(angles))`。

## 用法

    python analysis/ballnet_old_baseline.py                  # 9 个全跑
    python analysis/ballnet_old_baseline.py --ids 21         # 只跑一个
    python analysis/ballnet_old_baseline.py --chunk 400      # 内存紧时缩小块
"""

import argparse
import csv
import glob
import json
import os
import sqlite3
import sys
import time

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ball_tracker as BT              # noqa: E402
import ball_quality as BQ              # noqa: E402
import growth_metrics as GM            # noqa: E402
import compare_to_reference as CTR     # noqa: E402
from video_io import open_video        # noqa: E402

DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"
OUT_DEFAULT = DATA_ROOT + "/_wb_016\old"

# 任务单第 1 步点名的 9 个视频：正侧面 2、前侧 2、后方 2、对打 2、远景 1
VIDS = [21, 22, 14, 17, 8, 12, 71, 73, 95]


def video_rows(ids):
    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    q = ("select id, orig_name, stored_path, work_dir, fps, width, height, "
         "duration from videos where id in (%s)" % ",".join("?" * len(ids)))
    got = {r["id"]: dict(r) for r in con.execute(q, ids)}
    con.close()
    return got


def torso_of(work_dir):
    """躯干长（像素）。work_dir 下的 *_angles.csv → read_angle_csv → _torso_len"""
    if not work_dir or not os.path.isdir(work_dir):
        return None, None
    ac = glob.glob(os.path.join(work_dir, "*_angles.csv"))
    if not ac:
        return None, None
    try:
        torso = GM._torso_len(CTR.read_angle_csv(ac[0]))
    except Exception:
        return None, ac[0]
    return torso, ac[0]


def track_chunked(path, max_seconds=60.0, chunk=900, overlap=12):
    """分块读 + 老方法追踪。→ (dict frame->(x,y), info)

    分块写法照抄 `ball_landing.analyze`：一次 900 帧、相邻两块重叠 12 帧，
    免得跨块的那一拍被切断。重叠区的帧号会重复，保留**先出现**的那个点。
    """
    cap = open_video(path)
    if not cap.isOpened():
        return None, {"why": "打不开视频"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n_read = min(total, int(round(max_seconds * fps))) if total else 0

    track, base, buf, i, n_seg = {}, 0, [], 0, 0
    hw = None
    while i < n_read:
        ok, fr = cap.read()
        if not ok:
            break
        if hw is None:
            hw = fr.shape[:2]
        buf.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        i += 1
        if len(buf) >= chunk or i >= n_read:
            tr, segs = BT.track_ball_segments(buf)
            n_seg += len(segs)
            for k in range(len(tr)):
                x, y = tr[k]
                if np.isnan(x):
                    continue
                f = base + k
                if f not in track:
                    track[f] = (float(x), float(y))
            keep = buf[-overlap:] if len(buf) > overlap else buf
            base = base + len(buf) - len(keep)
            buf = keep
    cap.release()
    return track, {"fps": fps, "total_frames": total, "n_read": i,
                   "frame_hw": hw, "n_seg": n_seg}


def write_csv(path, track, fps, n_read):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "x_px", "y_px"])
        for i in range(n_read):
            p = track.get(i)
            if p is None:
                w.writerow([i, round(i / fps, 4), "", ""])
            else:
                w.writerow([i, round(i / fps, 4), round(p[0], 1), round(p[1], 1)])


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", type=int, default=VIDS)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--chunk", type=int, default=900)
    ap.add_argument("--overlap", type=int, default=12)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = video_rows(args.ids)
    summary = {}
    print("%-6s %-28s %7s %7s %7s %6s %8s %s"
          % ("id", "视频", "读帧", "检出", "检出率", "段数", "a/torso", "结论"))
    for vid in args.ids:
        r = rows.get(vid)
        if not r:
            print("%-6d [库里没有这一条]" % vid)
            continue
        name = os.path.basename(r["stored_path"] or "")
        t0 = time.time()
        track, info = track_chunked(r["stored_path"], args.seconds,
                                    args.chunk, args.overlap)
        if track is None:
            print("%-6d %-28s %s" % (vid, name[:28], info.get("why")))
            summary[vid] = {"why": info.get("why"), "name": name}
            continue
        out_csv = os.path.join(args.out, "%d_ball.csv" % vid)
        write_csv(out_csv, track, info["fps"], info["n_read"])
        torso, angle_csv = torso_of(r["work_dir"])
        q = BQ.flight_quality(out_csv, torso) if torso else {
            "ok": False, "why": "拿不到躯干长", "n_win": 0}
        det = len(track)
        n_read = info["n_read"]
        summary[vid] = {"name": name, "n_read": n_read, "n_det": det,
                        "det_rate": round(100.0 * det / max(1, n_read), 1),
                        "n_seg": info["n_seg"], "torso": torso,
                        "fps": info["fps"], "frame_hw": info["frame_hw"],
                        "csv": out_csv, "angle_csv": angle_csv,
                        "quality": q, "seconds": round(time.time() - t0, 1)}
        print("%-6d %-28s %7d %7d %6.0f%% %6d %8s %s"
              % (vid, name[:28], n_read, det,
                 100.0 * det / max(1, n_read), info["n_seg"],
                 ("%.2f" % q["a_med"]) if q.get("a_med") is not None else "-",
                 ("√ 可用" if q.get("ok") else q.get("why", ""))[:40]))

    with open(os.path.join(args.out, "_baseline_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("\n汇总: %s" % os.path.join(args.out, "_baseline_summary.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
