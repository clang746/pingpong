# -*- coding: utf-8 -*-
"""任务-049 · 把"投票选的人"和"v4 选的人"画在同一帧上，人眼判谁对。

绿框 = v4（side + 只留最大两个人 那套，已逐张叠图确认过 6 张）
红框 = 投票法（球当 anchor，多帧加权）
黄圈 = 击球帧或最近一帧的球
标题写：片段、技术、标注 side、两个 track 号、票型

为什么必须看图：数字上"side 不一致"和"投票挑错人"是两种完全不同的原因，
从票型里分不出来。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

OPENTT = "/gemini/data-1/openttgames"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vote", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ball", default="/tmp/opentt_json")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()

    import cv2

    vote = json.load(open(a.vote, encoding="utf-8"))
    jobs = {("%s_%06d" % (j["video"], int(j["frame"]))): j
            for j in json.load(open(a.jobs, encoding="utf-8"))}
    os.makedirs(a.out, exist_ok=True)

    # 优先挑"投票和 side 不一致"的、以及 ok 级别的
    keys = [k for k in vote if k in jobs]
    # 优先画"和 v4 框完全不重叠"的（真正有分歧的），其次 side 不一致的，最后其余
    dis = [k for k in keys if (vote[k].get("iou_v4") or 0.0) < 0.2]
    bad = [k for k in keys if vote[k].get("side_ok") is False]
    good = [k for k in keys if vote[k].get("side_ok") is True]
    keys = (dis + [k for k in bad if k not in dis] + [k for k in good if k not in dis])[:a.n]
    print("画 %d 张（与 v4 不重叠 %d 张、side 不一致 %d 张）" % (len(keys), len(dis), len(bad)))

    for k in keys:
        v = vote[k]
        j = jobs[k]
        vname, fimp = v["video"], int(v["frame"])
        cap = cv2.VideoCapture(os.path.join(OPENTT, vname + ".mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fimp)
        ok, img = cap.read()
        cap.release()
        if not ok:
            continue
        H, W = img.shape[:2]

        # v4 的框
        bb = None
        p = "/gemini/code/zoo/rv49/out/gvhmr4/M2_%s.npz" % k
        if os.path.exists(p):
            d = np.load(p, allow_pickle=True)
            i = int(np.argmin(np.abs(d["frames"] - fimp)))
            bb = d["bbx_xyxy"][i]
        # 投票法的框（存的是归一化前像素框，见 json 里的 boxes）
        vb = v.get("box")
        if bb is not None:
            cv2.rectangle(img, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 200, 0), 3)
            cv2.putText(img, "v4", (int(bb[0]) + 4, int(bb[1]) + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)
        if vb:
            cv2.rectangle(img, (int(vb[0]), int(vb[1])), (int(vb[2]), int(vb[3])), (0, 0, 255), 3)
            cv2.putText(img, "vote", (int(vb[0]) + 4, max(20, int(vb[1]) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        # 球
        ball = json.load(open(os.path.join(a.ball, "%s_ball.json" % vname), encoding="utf-8"))
        best, bd = None, 10 ** 9
        for kk, q in ball.items():
            if float(q.get("x", -1)) < 0:
                continue
            dd = abs(int(kk) - fimp)
            if dd < bd:
                bd, best = dd, (int(float(q["x"])), int(float(q["y"])))
        if best and bd <= 12:
            cv2.circle(img, best, 16, (0, 255, 255), 2)
            cv2.putText(img, "ball dt=%d" % bd, (min(W - 200, best[0] + 20), max(24, best[1] - 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        tag = "%.2fs  side=%s  track=%s(%s)  votes=%s" % (
            fimp / 120.0, j.get("side"), v.get("track"), v.get("confidence"),
            {kk: round(float(vv), 1) for kk, vv in v.get("votes", {}).items()})
        cv2.rectangle(img, (0, 0), (W, 36), (0, 0, 0), -1)
        cv2.putText(img, tag, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        small = cv2.resize(img, (W // 2, H // 2))
        dst = os.path.join(a.out, "cmp_%s.jpg" % k)
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(dst)
        print("  ", dst, "track", v.get("track"), "side_ok", v.get("side_ok"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
