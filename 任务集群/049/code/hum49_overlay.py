# -*- coding: utf-8 -*-
"""任务-049 · 检查 3：把 M2 的 3D 骨架投回**真值帧**的画面上，给人眼过一遍。

只画公开数据的画面（允许看）。每段出一张：骨架线 + 关节点 + 球（黄圈）+ 击球帧号。
用来抓"整体性错误"——翻面、挑错人、整个人飘在空中，这些数字看不出来。

用法（服务器）：
  python hum49_overlay.py --dir /gemini/code/zoo/rv49/out/gvhmr --videos /gemini/data-1/openttgames \
      --ball /tmp/opentt_json --out /gemini/code/zoo/rv49/out/overlay --n 10
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/gemini/code/zoo/rv49/out/gvhmr")
    ap.add_argument("--videos", default="/gemini/data-1/openttgames")
    ap.add_argument("--ball", default="/tmp/opentt_json")
    ap.add_argument("--out", default="/gemini/code/zoo/rv49/out/overlay")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.dir, "M2_*.npz")))
    step = max(1, len(files) // a.n)
    for f in files[::step][:a.n]:
        d = np.load(f, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        J = np.asarray(d["joints_cam"], float)
        K = np.array([[st["focal"], 0, st["width"] / 2.0],
                      [0, st["focal"], st["height"] / 2.0], [0, 0, 1]], float)
        idx = int(st["impact_idx"])
        idx = min(max(idx, 0), len(J) - 1)
        fimp = int(st["impact_frame"])
        cap = cv2.VideoCapture(os.path.join(a.videos, st["video"] + ".mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fimp - 5))
        cur = max(0, fimp - 5)
        while cur < fimp:
            if not cap.grab():
                break
            cur += 1
        ok, img = cap.read()
        cap.release()
        if not ok:
            continue
        uv = (K @ J[idx].T).T
        uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
        for i, j in BONES:
            p1, p2 = tuple(uv[i].astype(int)), tuple(uv[j].astype(int))
            cv2.line(img, p1, p2, (0, 255, 0), 2)
        for p in uv:
            cv2.circle(img, tuple(p.astype(int)), 3, (0, 255, 0), -1)
        # 球
        ball = json.load(open(os.path.join(a.ball, st["video"] + "_ball.json")))
        for dt in (0, 1, -1, 2, -2):
            q = ball.get(str(fimp + dt))
            if q and float(q.get("x", -1)) >= 0:
                cv2.circle(img, (int(float(q["x"])), int(float(q["y"]))), 12, (0, 220, 255), 2)
                break
        tag = "%s f=%d %s/%s" % (st["video"], fimp, st.get("tech"), st.get("hand"))
        cv2.putText(img, tag, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
        cv2.putText(img, tag, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        out = os.path.join(a.out, "%s_%06d.jpg" % (st["video"], fimp))
        cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("写出", os.path.basename(out), flush=True)
    print("OVERLAY_OK")


if __name__ == "__main__":
    main()
