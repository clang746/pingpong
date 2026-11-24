#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 1 步（a）：素材盘点。

对每段有标注、能播放的视频抽一帧中段画面，拼成缩略图总览，
用来人工判断「是不是一张球台、固定机位、对打」。
同时把每段的标注数、分辨率、时长写成 csv，供挑画面用。

产物：`_wb_025\\survey\\sheet_*.jpg`、`_wb_025\\survey\\videos.csv`
"""

import csv
import os
import sqlite3

import cv2
import numpy as np
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_025"
SV = os.path.join(OUT, "survey")
DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"


def grab(path, frame):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def main():
    os.makedirs(SV, exist_ok=True)
    con = sqlite3.connect(DB, uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute("""
        SELECT v.id, v.session_key, v.orig_name, v.stored_path, v.fps, v.width,
               v.height, v.duration, v.n_frames, COUNT(l.id) nl
        FROM videos v LEFT JOIN labels l ON l.video_id = v.id AND l.deleted_at IS NULL
        WHERE v.width > 0 GROUP BY v.id HAVING nl > 0
        ORDER BY v.session_key, v.id""").fetchall()
    con.close()

    items, meta = [], []
    for r in rows:
        img = grab(r["stored_path"], (r["n_frames"] or 100) * 0.4)
        if img is None:
            img = np.zeros((240, 320, 3), np.uint8)
            note = "打不开"
        else:
            note = ""
        h, w = img.shape[:2]
        img = cv2.resize(img, (320, int(h * 320 / w)))
        cv2.rectangle(img, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(img, "#%d %s" % (r["id"], r["session_key"][:26]), (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        items.append(img)
        meta.append({"video_id": r["id"], "session_key": r["session_key"],
                     "orig_name": r["orig_name"], "fps": r["fps"],
                     "width": r["width"], "height": r["height"],
                     "duration": r["duration"], "n_frames": r["n_frames"],
                     "n_labels": r["nl"], "readable": 0 if note else 1})

    with open(os.path.join(SV, "videos.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0].keys()))
        w.writeheader()
        w.writerows(meta)

    # 4 列，每张 320 宽、统一高 180
    CELL_W, CELL_H = 320, 180
    per_sheet, per_row = 12, 3
    for s in range(0, len(items), per_sheet):
        chunk = items[s:s + per_sheet]
        cells = []
        for im in chunk:
            im = cv2.resize(im, (CELL_W, CELL_H))
            cells.append(im)
        while len(cells) % per_row:
            cells.append(np.zeros((CELL_H, CELL_W, 3), np.uint8))
        sheet = np.vstack([np.hstack(cells[i:i + per_row])
                           for i in range(0, len(cells), per_row)])
        p = os.path.join(SV, "sheet_%d.jpg" % (s // per_sheet + 1))
        cv2.imencode(".jpg", sheet)[1].tofile(p)
        print("写出 %s（%d 张）" % (p, len(chunk)))

    print("视频 %d 段，打不开 %d 段" % (len(meta), sum(1 - m["readable"] for m in meta)))


if __name__ == "__main__":
    main()
