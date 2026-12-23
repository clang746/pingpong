#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 4 步（a）：导出「1 秒连续帧」小段，用来量逐帧抖动。

每类取 1 个代表画面，从它的时刻往前 0.5 秒开始，取 30 帧（30 fps 下正好 1 秒）。
各模型在这些连续帧上跑一遍，就能量相邻帧关节跳动。

产物：`_wb_025\\seq\\*.jpg`、`_wb_025\\seq\\index.csv`
"""

import csv
import os
import sqlite3

import cv2

OUT = r"E:\pingpong_data\_wb_025"
SEQ = os.path.join(OUT, "seq")
N = 30


def main():
    os.makedirs(SEQ, exist_ok=True)
    frames = list(csv.DictReader(open(os.path.join(OUT, "frames", "index.csv"),
                                      encoding="utf-8-sig")))
    first = {}
    for r in frames:
        first.setdefault(r["category"], r)
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro", uri=True)
    paths = {r[0]: r[1] for r in con.execute("SELECT id, stored_path FROM videos")}
    con.close()

    idx = []
    for cat, r in first.items():
        vid = int(r["video_id"])
        f0 = max(0, int(r["frame"]) - N // 2)
        cap = cv2.VideoCapture(paths[vid])
        for k in range(N):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + k)
            ok, img = cap.read()
            if not ok:
                break
            name = "%s_%03d.jpg" % (cat.split("_")[0], k)
            cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
                os.path.join(SEQ, name))
            idx.append({"file": name, "category": cat, "video_id": vid,
                        "frame": f0 + k, "k": k})
        cap.release()
        print("%-12s 视频#%d 帧 %d–%d" % (cat, vid, f0, f0 + N - 1))

    with open(os.path.join(SEQ, "index.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(idx[0].keys()))
        w.writeheader()
        w.writerows(idx)
    print("导出 %d 帧到 %s" % (len(idx), SEQ))


if __name__ == "__main__":
    main()
