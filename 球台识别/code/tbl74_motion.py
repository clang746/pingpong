# -*- coding: utf-8 -*-
"""任务-061：逐帧图像位移（相位相关），给「跟随迟滞」当独立参考。

不碰四角、不碰检测，只看画面本身怎么动：相邻两帧在 320 宽灰度上做相位相关，
得到全局平移 (dx,dy)。输出 {vid: {n, fps, d:[[dx,dy],...]}}（第 i 项 = 帧 i-1→i）。
"""
import argparse
import json
import os

import cv2
import numpy as np

VID = "/gemini/data-1/videos"
D = "/gemini/data-1/tbl50_human"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    out = {}
    for vid in [x.strip() for x in a.vids.split(",") if x.strip()]:
        meta = M[vid]; W0 = float(meta["W"]); fps = float(meta["fps"] or 30)
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        prev = None; ds = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(cv2.resize(fr, (320, int(round(fr.shape[0] * 320.0 / fr.shape[1])))),
                             cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is None:
                ds.append([0.0, 0.0])
            else:
                (dx, dy), _ = cv2.phaseCorrelate(prev, g)
                ds.append([round(float(dx), 2), round(float(dy), 2)])
            prev = g
        cap.release()
        out[vid] = dict(n=len(ds), fps=fps, d=ds)
        print("v%s %d 帧" % (vid, len(ds)), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", a.out)


if __name__ == "__main__":
    main()
