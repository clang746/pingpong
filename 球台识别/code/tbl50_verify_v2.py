# -*- coding: utf-8 -*-
"""050 v2 复核：用「白线亮脊」这个**独立于掩膜**的证据，检查挂出来的框是不是真在台边上。

为什么需要
----------
v19 被标成「高置信 0.8px」但框跑到人身上了：那个视频的**掩膜自己就偏了**，
框和掩膜一致（edgeScore 低）≠ 框和台面一致。edgeScore 只能查「拟合有没有收敛」，
查不了「掩膜本身对不对」。白线是另一种物理证据（台面白边的高亮脊），
框边压在亮脊上才算真贴。

做法
----
对每段：取 3 帧（均匀），按 tracks_v2 的四角，用 044 的 `white_score`
（沿四条边采样，看边上有没有亮的白线脊）算分；再算「边两侧亮度跳变」。
两个指标都低 → 降级。

输出 /gemini/data-1/tbl50_human/verify_v2.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl44_geom as G  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
OUTW = 960


def contrast_across(gray, q, n_sample=15, off=6.0):
    """沿每条边采样，比较「边内侧 off 像素」和「外侧 off 像素」的亮度差。

    真实台边：一侧是台面（深），另一侧是地板/背景，通常有明显差；
    框飘到人身上/地板上：两侧亮度差不多 → 差小。
    """
    H, W = gray.shape
    vals = []
    q = np.asarray(q, float)
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 10:
            continue
        u = d / L
        nn = np.array([-u[1], u[0]])
        # 判断哪侧是"内"：用四边形质心
        c = q.mean(axis=0)
        mid = (p0 + p1) / 2.0
        sgn = 1.0 if float(nn @ (c - mid)) > 0 else -1.0
        for t in np.linspace(0.15, 0.85, n_sample):
            p = p0 + t * d
            pin = p - sgn * off * nn
            pout = p + sgn * off * nn
            def samp(pp):
                x, y = int(round(pp[0])), int(round(pp[1]))
                if 1 <= x < W - 1 and 1 <= y < H - 1:
                    return float(gray[y, x])
                return None
            a, b = samp(pin), samp(pout)
            if a is not None and b is not None:
                vals.append(abs(a - b))
    return float(np.median(vals)) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_v2.json"))
    ap.add_argument("--report", default=os.path.join(D, "pipeline_v2_report.json"))
    ap.add_argument("--out", default=os.path.join(D, "verify_v2.json"))
    ap.add_argument("--nframe", type=int, default=3)
    ap.add_argument("--vids", default="")
    a = ap.parse_args()
    T = json.load(open(a.tracks, encoding="utf-8"))
    R = json.load(open(a.report, encoding="utf-8"))
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    out = {}
    for vid in sorted(T, key=int):
        if only and vid not in only:
            continue
        t = T[vid]
        r = R.get(vid, {})
        if r.get("conf") != "高":
            continue
        n = int(t["n"])
        ks = [int(x) for x in np.linspace(n * 0.1, n * 0.9, a.nframe)]
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            continue
        W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        W = OUTW
        H = int(round(H0 * W / W0 / 2.0)) * 2
        ws, ct = [], []
        for k in ks:
            q = t["frames"].get(str(k))
            if q is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            q = np.asarray(q, float)
            ws.append(float(G.white_score(g, q, search=4.0)))
            ct.append(contrast_across(g, q))
        cap.release()
        if not ws:
            continue
        wmed, cmed = float(np.median(ws)), float(np.median(ct))
        bad = (wmed < 0.25) or (cmed < 12.0)
        out[vid] = dict(white=round(wmed, 3), contrast=round(cmed, 1),
                        edge_score=r.get("edge_score"), keep=not bad)
        print("v%-3s white=%.2f  contrast=%5.1f  edgeScore=%5s  %s"
              % (vid, wmed, cmed, r.get("edge_score"), "降级" if bad else "保留"), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keep = [k for k, v in out.items() if v["keep"]]
    drop = [k for k, v in out.items() if not v["keep"]]
    print("\n高置信 %d 段 → 复核保留 %d、降级 %d" % (len(out), len(keep), len(drop)))
    print("降级：", ",".join(sorted(drop, key=int)))


if __name__ == "__main__":
    main()
