# -*- coding: utf-8 -*-
"""v58/v61 指定窗口：链式累计位移 + 两端直接相位相关 + 人工框形状变化。"""
import json
import os
import sys

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
W = 480

PAIRS = {"58": [(192, 595)], "61": [(0, 370), (370, 900)]}


def run(vid, k0, k1, meta):
    W0, H0 = float(meta["W"]), float(meta["H"])
    H = int(round(H0 * W / W0 / 2.0)) * 2
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(k0 - 1, 0))
    ok, f0 = cap.read()
    if not ok:
        return dict(ok=False)
    g0 = cv2.cvtColor(cv2.resize(f0, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    prev = g0.astype(np.float32)
    cdx = cdy = 0.0
    han = cv2.createHanningWindow((W, H), cv2.CV_32F)
    k = k0
    step = max(1, int(meta.get("fps") or 30) // 3)      # 约 0.1 秒
    worst = 0.0
    nlow = 0
    while k < k1:
        k2 = min(k + step, k1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k2 - 1, 0))
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        (dx, dy), resp = cv2.phaseCorrelate(prev, g.astype(np.float32), han)
        cdx += dx
        cdy += dy
        worst = max(worst, float(np.hypot(dx, dy)))
        if resp < 0.10:
            nlow += 1
        prev = g.astype(np.float32)
        k = k2
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(k1 - 1, 0))
    ok, f1 = cap.read()
    cap.release()
    d = dict(k0=k0, k1=k1, sec0=round(k0 / 30.0, 1), sec1=round(k1 / 30.0, 1),
             chain_dx=round(cdx, 1), chain_dy=round(cdy, 1),
             chain_mag=round(float(np.hypot(cdx, cdy)), 1),
             worst_step=round(worst, 1), low_resp_steps=nlow)
    if ok:
        g1 = cv2.cvtColor(cv2.resize(f1, (W, H), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY)
        (dx, dy), resp = cv2.phaseCorrelate(g0.astype(np.float32), g1.astype(np.float32), han)
        d.update(direct_dx=round(float(dx), 1), direct_dy=round(float(dy), 1),
                 direct_resp=round(float(resp), 3))
    return d


def main():
    M = {str(x["video_id"]): x for x in
         json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    out = {}
    for vid, pairs in PAIRS.items():
        rows = []
        for k0, k1 in pairs:
            r = run(vid, k0, k1, M[vid])
            r["fps"] = float(M[vid].get("fps") or 30)
            for k in (k0, k1):
                key = "v%04d_f%07d" % (int(vid), k)
                if key in GT:
                    g = np.asarray(GT[key], float).reshape(4, 2)
                    r["gt_%d" % k] = dict(bbox=[round(float(g[:, 0].min()), 1), round(float(g[:, 1].min()), 1),
                                                round(float(g[:, 0].max()), 1), round(float(g[:, 1].max()), 1)],
                                          w=round(float(g[:, 0].max() - g[:, 0].min()), 1),
                                          h=round(float(g[:, 1].max() - g[:, 1].min()), 1),
                                          c=[round(float(g[:, 0].mean()), 1), round(float(g[:, 1].mean()), 1)])
            if k0 in (k0, k1):
                pass
            rows.append(r)
        out[vid] = rows
        print("v%s" % vid, json.dumps(rows, ensure_ascii=False), flush=True)
    json.dump(out, open(os.path.join(D, "task061", "pair_motion.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
