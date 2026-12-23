# -*- coding: utf-8 -*-
"""任务-051 第 0 步：ok 段叠图抽查（服务器 CPU，不占 GPU）。

每类技术取第一个 ok 段，在击球源帧上画：M2 骨架（K 投影，绿）+ 2D 检测点（红）
+ 投票选中的框（黄）。人工一眼确认骨架在击球者身上。
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

RV49 = "/gemini/code/zoo/rv49/out"
OPENTT = "/gemini/data-1/openttgames"
OUT = "/gemini/code/zoo/rv51/overlay"

BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (5, 7), (7, 9), (6, 8), (8, 10),
         (11, 12), (5, 6), (0, 5), (0, 6), (9, 10)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None,
                    help="指定段（默认每类技术取第一个 ok 段）")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    vote = json.load(open(RV49 + "/vote5.json", encoding="utf-8"))
    ok = [k for k, r in vote.items() if r["confidence"] == "ok"]
    jobs = json.load(open(RV49 + "/jobs_r4.json", encoding="utf-8"))
    jm = {(x["video"], x["frame"]): x for x in jobs}

    if a.tags:
        picked = [(t, jm[(t.rsplit("_", 1)[0], int(t.rsplit("_", 1)[1]))]["tech"])
                  for t in a.tags if t in vote]
    else:
        picked, seen = [], set()
        for tag in ok:
            v, fs = tag.rsplit("_", 1)
            tech = jm[(v, int(fs))]["tech"]
            if tech not in seen:
                seen.add(tech)
                picked.append((tag, tech))

    for tag, tech in picked:
        v, fs = tag.rsplit("_", 1)
        fimp = int(fs)
        z = np.load("%s/gvhmr4/M2_%s.npz" % (RV49, tag), allow_pickle=True)
        st = json.loads(str(z["settings"]))
        J = np.asarray(z["joints_cam"], np.float64)
        kp = np.asarray(z["kp2d"], np.float64)
        fr = np.asarray(z["frames"], int)
        i = int(np.argmin(np.abs(fr - fimp)))
        focal = float(st["focal"])
        W, H = int(st["width"]), int(st["height"])
        K = np.array([[focal, 0, W / 2.0], [0, focal, H / 2.0], [0, 0, 1]])
        x = K @ J[i].T
        pj = (x[:2] / x[2]).T

        cap = cv2.VideoCapture(OPENTT + "/" + v + ".mp4")
        cap.set(cv2.CAP_PROP_POS_FRAMES, fimp)
        okr, img = cap.read()
        cap.release()
        if not okr:
            print("读不到帧 %s" % tag)
            continue
        for a_, b_ in BONES:
            cv2.line(img, tuple(pj[a_].astype(int)), tuple(pj[b_].astype(int)),
                     (0, 255, 0), 2)
        for j in range(17):
            if kp[i, j, 2] > 0.3:
                cv2.circle(img, tuple(kp[i, j, :2].astype(int)), 4, (0, 0, 255), -1)
        box = vote[tag].get("box")
        if box:
            p1 = tuple(int(round(q)) for q in box[:2])
            p2 = tuple(int(round(q)) for q in box[2:])
            cv2.rectangle(img, p1, p2, (0, 255, 255), 3)
            cv2.putText(img, "vote %.2f" % vote[tag].get("conf_v", 0), (p1[0], max(20, p1[1] - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(img, "%s %s f=%d" % (tag, tech, fimp), (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        small = cv2.resize(img, (1280, int(1280 * H / W)))
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(
            os.path.join(OUT, "ov_%s.jpg" % tag))
        print("叠图 %s (%s)" % (tag, tech))

    print("完成 %d 张 -> %s" % (len(picked), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
