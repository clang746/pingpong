# -*- coding: utf-8 -*-
"""任务-056 第二步 · 阶段五：同视频一致性 —— 区分「机位动过」和「画线不一致」。

为什么必须分这两类
------------------
v10 两帧（负责人点名）：背景 ORB 位移只有 0.5 px（内点 364/400）→ 机位确实没动，
但两帧解出的 f 差 43%、高度差 0.59 m，而两帧的 σ(f)/f 都只有 5%。
说明 **σ 只衡量随机噪声，量不到「组员这条线画偏了 13 px」这种系统偏差**。
所以「同视频多帧不一致」有两种可能，必须用背景特征把它们分开：
  · 机位动过 → 各帧各管自己那段时间（v1 的 moving 逻辑）；
  · 机位没动但 f 不一致 → 画线不一致，这一整段视频的 f 都不可信（标 line_inconsistent）。

判定
----
背景 ORB + 单应：几何平均位移 > 8 px 或 内点率 < 0.6 → 机位动过。
（8 px 取自实測：v10 固定机位 0.5 px，明显移动的视频通常在几十 px。）

用法：
  /gemini/code/envs/zs10/bin/python tbl56_consist.py
"""
import json
import os
import sys

import cv2
import numpy as np

VID = "/gemini/data-1/videos"
PROF = "/gemini/data-1/tbl56/profile_frames.json"
LBL = "/gemini/data-1/tbl50_human_all/labels.json"
IDENT = "/gemini/data-1/tbl50_human_all/ident.json"
OUT = "/gemini/data-1/tbl56/consistency.json"
BG_SHIFT_THR = 8.0
F_RATIO_THR = 1.15
H_DIFF_THR = 0.20


def bg_shift(vid, fa, fb):
    cap = cv2.VideoCapture(os.path.join(VID, "v%d.mp4" % vid))
    imgs = {}
    for t in (fa, fb):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, im = cap.read()
        if ok:
            imgs[t] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    cap.release()
    if len(imgs) < 2:
        return None
    g0, g1 = imgs[fa], imgs[fb]
    s = 960.0 / g0.shape[1]
    g0 = cv2.resize(g0, None, fx=s, fy=s)
    g1 = cv2.resize(g1, None, fx=s, fy=s)
    orb = cv2.ORB_create(1500)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
        return None
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(ms) < 15:
        return None
    ms = sorted(ms, key=lambda m: m.distance)[:500]
    p0 = np.float32([k0[m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
    p1 = np.float32([k1[m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if H is None:
        return None
    inl = int(mask.sum()) if mask is not None else 0
    h, w = g0.shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]]).reshape(-1, 1, 2)
    pr = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    d = np.linalg.norm(pr - c.reshape(-1, 2), axis=1)
    return dict(shift_mean=float(d.mean()), shift_max=float(d.max()),
                inliers=inl, inlier_rate=inl / max(len(ms), 1), matches=len(ms))


def main():
    prof = json.load(open(PROF, encoding="utf-8"))
    lbl = {r["frame_id"]: r for r in json.load(open(LBL, encoding="utf-8"))}
    ident = json.load(open(IDENT, encoding="utf-8"))
    rows = [r for r in prof["rows"] if r.get("ok")]

    byv = {}
    for r in rows:
        byv.setdefault(r["video_id"], []).append(r)

    out = []
    print("%-6s %3s %8s %7s %7s %8s %s" % ("vid", "n", "bg_shift", "inlier", "f_ratio", "h_diff", "判读"))
    for v, rs in sorted(byv.items(), key=lambda x: int(x[0])):
        rs.sort(key=lambda r: r["frame_id"])
        fs = [r["f_best"] for r in rs]
        hs = [r["h_best"] for r in rs]
        f_ratio = max(fs) / min(fs) if len(fs) > 1 else 1.0
        h_diff = max(hs) - min(hs) if len(hs) > 1 else 0.0
        bg = None
        if len(rs) > 1:
            fa = lbl[rs[0]["frame_id"]]["frame_no"]
            fb = lbl[rs[-1]["frame_id"]]["frame_no"]
            bg = bg_shift(int(v), fa, fb)
        if len(rs) < 2:
            verdict = "单帧"
        elif bg is None:
            verdict = "无法比对背景"
        elif bg["shift_mean"] > BG_SHIFT_THR or bg["inlier_rate"] < 0.6:
            verdict = "机位动过"
        elif f_ratio > F_RATIO_THR or h_diff > H_DIFF_THR:
            verdict = "机位没动但 f 不一致（画线不一致）"
        else:
            verdict = "一致"
        rec = dict(video_id=v, n=len(rs), frames=[r["frame_id"] for r in rs],
                   f=[round(x, 1) for x in fs], h=[round(x, 3) for x in hs],
                   f_ratio=round(f_ratio, 3), h_diff=round(h_diff, 3),
                   bg=bg, verdict=verdict)
        out.append(rec)
        if len(rs) > 1:
            print("v%-5s %3d %8s %7s %7.3f %8.3f  %s"
                  % (v, len(rs),
                     "%.1f" % bg["shift_mean"] if bg else "—",
                     "%.2f" % bg["inlier_rate"] if bg else "—",
                     f_ratio, h_diff, verdict))

    from collections import Counter
    c = Counter(r["verdict"] for r in out)
    print("\n汇总（%d 个视频）：" % len(out))
    for k, n in c.most_common():
        print("  %-28s %d" % (k, n))
    multi = [r for r in out if r["n"] > 1]
    print("  多帧视频 %d 个，其中一致 %d 个"
          % (len(multi), sum(1 for r in multi if r["verdict"] == "一致")))

    json.dump(dict(rows=out, bg_shift_thr=BG_SHIFT_THR,
                   f_ratio_thr=F_RATIO_THR, h_diff_thr=H_DIFF_THR),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("CONSIST_OK -> %s" % OUT)


if __name__ == "__main__":
    main()
