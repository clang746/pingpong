#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · 给对比网页导出每个片段的代表帧。

为什么要这个：网页上只有骨架的话，看不出「锁的人对不对」——
而「锁错人」正是任务-025 栽的坑。所以每个片段配一张真实画面，
网页里作为 2D 面板的底图（半透明），骨架叠在上面。

取片段中间那一帧：起点和终点都是动作边界，中间帧最能看清人。

用法
----
  python hum32_frames.py --npz-dir /gemini/code/zoo/hum32/out/batch/v1 \
                         --out-dir /gemini/code/zoo/hum32/out/batch/v1/frames \
                         --width 640
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

VIDEO_DIR = "/gemini/data-1/videos"


def one(npz_path, out_dir, width=640, quality=80):
    import cv2
    d = np.load(npz_path, allow_pickle=True)
    st = {}
    if "settings" in d:
        try:
            st = json.loads(str(d["settings"]))
        except Exception:
            pass
    vid = st.get("video_id")
    s0, s1 = st.get("start"), st.get("end")
    if vid is None or s0 is None:
        return None
    src = "%s/v%s.mp4" % (VIDEO_DIR, vid)
    if not os.path.exists(src):
        return None
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return None
    mid = int((int(s0) + int(s1)) // 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = img.shape[:2]
    if width and w > width:
        img = cv2.resize(img, (width, int(round(h * width / float(w)))),
                         interpolation=cv2.INTER_AREA)
    name = os.path.basename(npz_path).replace(".npz", "")
    out = os.path.join(out_dir, name + ".jpg")
    cv2.imwrite(out, img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return {"file": out, "frame": mid, "size": [int(img.shape[1]), int(img.shape[0])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--quality", type=int, default=80)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.npz_dir, "frames")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.npz_dir, "**", "*.npz"), recursive=True))
    files = [f for f in files if os.path.basename(f).startswith("hum32_")]
    print("共 %d 个 npz" % len(files))
    ok = 0
    for f in files:
        try:
            r = one(f, out_dir, args.width, args.quality)
            if r:
                ok += 1
                print("  %-44s 帧 %-6d -> %s" %
                      (os.path.basename(f), r["frame"], os.path.basename(r["file"])))
            else:
                print("  跳过 %s（缺 settings 或读不到帧）" % os.path.basename(f))
        except Exception as e:
            print("  失败 %s：%s" % (os.path.basename(f), e))
    print("导出 %d / %d 张，目录 %s" % (ok, len(files), out_dir))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
