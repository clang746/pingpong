# -*- coding: utf-8 -*-
"""任务-050 第十三轮：把「视频级持续标注」的四角画到视频帧上，用来看可疑段到底给了什么。

不依赖 GPU、不依赖组员标注（组员的线只覆盖 101 帧，这里要看的是**没标过的段**）。
用途：v40 这类「整段没有合格大台子」的段，肉眼确认它是不是硬给了一个远处小台子。

用法（CPU）：
  /gemini/code/envs/zs10/bin/python tbl50_vtrack_vis.py \
      --track /gemini/data-1/tbl50_human/tracks_all.json --videos 40,12,37 --n 4
"""
import argparse
import json
import os

import cv2
import numpy as np

VIDEOS = "/gemini/data-1/videos"
CW, CH = 440, 248


def grab(vp, idxs):
    """顺序读帧（这台机器 seek 很贵）。"""
    out, cur = {}, 0
    cap = cv2.VideoCapture(vp)
    if not cap.isOpened():
        return out, 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for t in sorted(set(int(x) for x in idxs)):
        if t < 0 or t >= n:
            continue
        while cur < t:
            if not cap.grab():
                break
            cur += 1
        ok, fr = cap.read()
        cur += 1
        if ok:
            out[t] = fr
    cap.release()
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="/gemini/data-1/tbl50_human/tracks_all.json")
    ap.add_argument("--videos", default="", help="逗号分隔；空=自动挑锚点最少的 6 段")
    ap.add_argument("--n", type=int, default=4, help="每段画几帧")
    ap.add_argument("--outdir", default="/gemini/data-1/tbl50_human/vis")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    T = json.load(open(a.track, encoding="utf-8"))
    if a.videos:
        want = [x.strip() for x in a.videos.split(",") if x.strip()]
    else:
        have = [(k, v.get("anchors") or 0) for k, v in T.items() if v.get("ok")]
        want = [k for k, _ in sorted(have, key=lambda x: x[1])[:6]]
        want += [k for k, v in T.items() if not v.get("ok")][:2]
    for k in want:
        v = T.get(k)
        if not v:
            print("v%s 还没跑" % k)
            continue
        vp = os.path.join(VIDEOS, "v%s.mp4" % k)
        if not os.path.exists(vp):
            print("v%s 没视频" % k)
            continue
        n = v.get("n") or 0
        step = max(1, n // a.n)
        idxs = [min(n - 1, i * step) for i in range(a.n)]
        frs, _ = grab(vp, idxs)
        cells = []
        for t in idxs:
            if t not in frs:
                continue
            im = cv2.resize(frs[t], (CW, CH), interpolation=cv2.INTER_AREA)
            s = CW / 960.0
            q = v["frames"].get(str(t))
            if q is not None:
                qq = np.round(np.asarray(q, float) * s).astype(np.int32)
                cv2.polylines(im, [qq], True, (40, 40, 245), 2, cv2.LINE_AA)
            area = 0.0
            if q is not None:
                qa = np.asarray(q, float)
                area = abs(0.5 * ((qa[:, 0] * np.roll(qa[:, 1], -1)).sum()
                                  - (np.roll(qa[:, 0], -1) * qa[:, 1]).sum()))
            out = np.zeros((CH + 18, CW, 3), np.uint8)
            out[:CH] = im
            cv2.putText(out, "v%s f%d  area %.1f%%960" % (k, t, 100.0 * area / (960.0 * 540.0)),
                        (5, CH + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
            cells.append(out)
        if not cells:
            continue
        sheet = np.hstack(cells)
        p = os.path.join(a.outdir, "vtrack_v%s.jpg" % k)
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("v%-4s 锚 %s 最大缺口 %s → %s"
              % (k, v.get("anchors"), v.get("max_gap"), p))


if __name__ == "__main__":
    main()
