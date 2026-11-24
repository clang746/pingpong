#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-019 第 2 步（本机侧）：把要补传的拍切成小片段。

做法和任务-011 的 `make_stroke_clips.py` 一样：**按帧号逐帧读、管道喂给 ffmpeg 重编码**，
不用 `-ss` 定位 —— 这样片段里的第 k 帧就是原视频的第 keep[k] 帧，
`_kp.npz` 里 `kpts[keep]` 与片段逐帧对齐，不会差一帧。

- 每拍窗口：击球帧前后各 0.75 秒
- 同一视频内重叠/相接（间隔 ≤2 帧）的窗口并成一段
- 总量超过 20 MB 就停下来报数，不传

产物：`_wb_019\\upload\\<vid>_s<i>.mp4`、`_wb_019\\upload\\<vid>_s<i>_kp.npz`、
      `_wb_019\\upload\\manifest.csv`
"""

import csv
import glob
import os
import subprocess
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_019"
UP = os.path.join(OUT, "upload")
VIDS = (14, 65, 66, 70, 71, 72, 73, 74)
HALF = 0.75
LIMIT_MB = 20.0


def load_kp(work_dir):
    f = glob.glob(os.path.join(work_dir, "*_keypoints.npz"))[0]
    d = np.load(f, allow_pickle=True)
    return (d["kpts"], d["scores"], np.asarray(d["frames"]).astype(np.int64),
            float(np.asarray(d["fps"]).ravel()[0]), f)


def main():
    os.makedirs(UP, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "list.csv"),
                                           encoding="utf-8-sig"))]
    todo = {}
    for r in rows:
        if r["in_3d"] == "0":
            todo.setdefault(int(r["video_id"]), []).append(r)

    man, total = [], 0.0
    for vid in VIDS:
        if vid not in todo:
            continue
        wd = todo[vid][0]["video"] and None
        # work_dir 从库里取（只读）
        import sqlite3
        con = sqlite3.connect("file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro",
                             uri=True, timeout=30)
        v = con.execute("SELECT stored_path, work_dir FROM videos WHERE id=?", (vid,)).fetchone()
        con.close()
        src, wd = v[0], v[1]
        kpts, scores, frames, fps, kpath = load_kp(wd)

        wins = sorted((int(round((float(r["t"]) - HALF) * fps)),
                       int(round((float(r["t"]) + HALF) * fps))) for r in todo[vid])
        merged = []
        for a, b in wins:
            a, b = max(0, a), min(len(frames) - 1, b)
            if merged and a <= merged[-1][1] + 2:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])

        cap = cv2.VideoCapture(src)
        Wi, Hi = int(cap.get(3)), int(cap.get(4))
        cap.release()
        for i, (a, b) in enumerate(merged, 1):
            keep = np.arange(a, b + 1)
            out_mp4 = os.path.join(UP, "%d_s%d.mp4" % (vid, i))
            cap = cv2.VideoCapture(src)
            pos = 0
            ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", "%dx%d" % (Wi, Hi), "-r", "%.6f" % fps, "-i", "-",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                 "-an", out_mp4], stdin=subprocess.PIPE)
            for fi in keep:
                while pos < fi:
                    cap.grab()
                    pos += 1
                ok, img = cap.read()
                pos += 1
                if not ok:
                    break
                ff.stdin.write(img.tobytes())
            ff.stdin.close()
            ff.wait()
            cap.release()
            np.savez(os.path.join(UP, "%d_s%d_kp.npz" % (vid, i)),
                     kpts=kpts[keep], scores=scores[keep], frames=frames[keep],
                     fps=np.float64(fps), ranges=np.array([[a, b]]))
            mb = os.path.getsize(out_mp4) / 1e6
            total += mb
            nstroke = sum(1 for r in todo[vid]
                          if a <= int(round(float(r["t"]) * fps)) <= b)
            man.append({"file": "%d_s%d.mp4" % (vid, i), "video_id": vid,
                        "src": os.path.basename(src), "start_s": round(a / fps, 2),
                        "end_s": round(b / fps, 2), "frames": int(len(keep)),
                        "strokes": nstroke, "size_mb": round(mb, 2),
                        "w": Wi, "h": Hi, "fps": round(fps, 3)})
            print("%-16s 视频#%-3d %6.2f-%6.2f s  帧 %4d  %5.2f MB  拍 %d"
                  % (man[-1]["file"], vid, a / fps, b / fps, len(keep), mb, nstroke))

    with open(os.path.join(UP, "manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)
    print()
    print("片段 %d 个，合计 %.2f MB（上限 %.0f MB）" % (len(man), total, LIMIT_MB))
    print("覆盖拍数 %d" % sum(m["strokes"] for m in man))
    if total > LIMIT_MB:
        print("!! 超过上限，停在这里，不传。")


if __name__ == "__main__":
    main()
