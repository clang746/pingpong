#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 2/3 步（a）：把挑中的画面导出成整帧 jpg，供各模型跑。

导出的是**原分辨率整帧**（和平台平时输入一致），文件名 `<video>_<frame>.jpg`，
另写 `frames/index.csv` 记类别和时刻。

产物：`_wb_025\\frames\\*.jpg`
"""

import csv
import os

import cv2
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_025"
FR = os.path.join(OUT, "frames")


def main():
    os.makedirs(FR, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(OUT, "挑中的画面.csv"),
                                    encoding="utf-8-sig")))
    con = __import__("sqlite3").connect(
        "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro", uri=True)
    paths = {r[0]: r[1] for r in con.execute("SELECT id, stored_path FROM videos")}
    con.close()

    idx, seen = [], {}
    for r in rows:
        vid, fr = int(r["video_id"]), int(r["frame"])
        key = (vid, fr)
        if key in seen:                     # 同一帧被两类选中，只跑一次
            continue
        seen[key] = True
        cap = cv2.VideoCapture(paths[vid])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
        ok, img = cap.read()
        cap.release()
        if not ok:
            print("!! %s 取不到帧" % (key,))
            continue
        name = "%d_%06d.jpg" % (vid, fr)
        cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
            os.path.join(FR, name))
        idx.append({"file": name, "video_id": vid, "frame": fr, "t": r["t"],
                    "category": r["category"], "session_key": r["session_key"]})

    with open(os.path.join(FR, "index.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(idx[0].keys()))
        w.writeheader()
        w.writerows(idx)
    tot = sum(os.path.getsize(os.path.join(FR, i["file"])) for i in idx) / 1e6
    print("导出 %d 帧到 %s，合计 %.1f MB" % (len(idx), FR, tot))


if __name__ == "__main__":
    main()
