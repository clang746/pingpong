# -*- coding: utf-8 -*-
"""任务-050 第八步：把定稿四角做一次**全局微校正**，并在没参与校正的帧上验收。

问题
----
定稿四角放到没参与求解的帧上量，残差中位集中在 2.3–2.9px（20 场几乎一样）——
这说明不是随机误差，而是**系统性偏差**（尺寸/位置整体差一点点）。
044 精配准报的 `res_med` 只统计"找得到的那部分边"，自带选择偏差，所以它说 0.2px 也不代表贴合。

做法
----
对每个场次，优化一个以台面质心为中心的二维相似变换（缩放 s + 平移 tx,ty），
让**校正帧**上的边缘残差最小；然后到**另一批帧**上验收。
  * 校正帧和验收帧交替取（不相交），避免自己验自己。
  * 目标函数用 `G.edge_residuals`（044 自己的边缘检测器），只信白线本身。
输出每场：校正前/后的残差中位（校正帧 + 验收帧各一份）+ 学到的 (s,tx,ty)。

服务器上跑：
  python tbl50_fixquad.py --tl /gemini/data-1/tbl50_track/final.json --n 10
"""
import argparse
import json
import os

import cv2
import numpy as np

import tbl44_geom as G

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"


def residual_of(gray, quad, search=6.0):
    """→ (|残差| 数组, 权重) —— 只返回找到边缘的点。"""
    d, w, _ = G.edge_residuals(gray, quad, search=search, step=0.5,
                               n_per_edge=28, min_contrast=6.0)
    if len(d) == 0:
        return np.zeros(0)
    m = w > 0
    return np.abs(d[m])


def apply_sim(quad, s, tx, ty):
    q = np.asarray(quad, float)
    c = q.mean(0)
    return c + (q - c) * s + np.array([tx, ty])


def score(frames_quads, s, tx, ty):
    vals = []
    for g, q in frames_quads:
        d = residual_of(g, apply_sim(q, s, tx, ty))
        if len(d):
            vals.append(d)
    if not vals:
        return 99.0
    return float(np.median(np.concatenate(vals)))


def optimize(frames_quads, rounds=((0.012, 3.0, 7), (0.004, 1.0, 5), (0.0015, 0.4, 4))):
    """粗到细网格搜索 (s, tx, ty)。"""
    s0, tx0, ty0 = 1.0, 0.0, 0.0
    best = (score(frames_quads, s0, tx0, ty0), s0, tx0, ty0)
    for ds, dt, n in rounds:
        for a in np.linspace(-ds, ds, n):
            for bx in np.linspace(-dt, dt, n):
                for by in np.linspace(-dt, dt, n):
                    s, tx, ty = best[1] + a, best[2] + bx, best[3] + by
                    if not (0.9 < s < 1.1):
                        continue
                    v = score(frames_quads, s, tx, ty)
                    if v < best[0]:
                        best = (v, s, tx, ty)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tl", default="/gemini/data-1/tbl50_track/final.json")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_track/fixquad.json")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.tl, encoding="utf-8"))
    out = []
    for r in rows:
        if not r.get("ok") or not r.get("timeline"):
            continue
        sk = r["sk"]
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx.get(sk, {}).get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        tl = r["timeline"]
        picks = [tl[int(round(k))] for k in np.linspace(1, len(tl) - 1, a.n)]
        cap = cv2.VideoCapture(vp)
        frames = []
        for e in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(e["f"]))
            ok, fr = cap.read()
            if not ok:
                continue
            frames.append((cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), np.asarray(e["quad"], float)))
        cap.release()
        if len(frames) < 6:
            out.append(dict(sk=sk, ok=False, reason="可用帧不足"))
            continue
        fit = frames[0::2]        # 校正帧
        hold = frames[1::2]       # 验收帧（不相交）
        before_fit = score(fit, 1.0, 0.0, 0.0)
        best, s, tx, ty = optimize(fit)
        after_fit = best
        before_hold = score(hold, 1.0, 0.0, 0.0)
        after_hold = score(hold, s, tx, ty)
        out.append(dict(sk=sk, ok=True, kind=r.get("kind"), n_fit=len(fit), n_hold=len(hold),
                        s=float(s), tx=float(tx), ty=float(ty),
                        before_fit=before_fit, after_fit=after_fit,
                        before_hold=before_hold, after_hold=after_hold))
        print("%-26s %-6s s=%.4f t=(%+.2f,%+.2f)  校正帧 %.2f→%.2f  验收帧 %.2f→%.2f px"
              % (sk, r.get("kind"), s, tx, ty, before_fit, after_fit,
                 before_hold, after_hold), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in out if r.get("ok")]
    if ok:
        imp = [r["before_hold"] - r["after_hold"] for r in ok]
        print()
        print("验收帧残差：校正前中位 %.2f px → 校正后 %.2f px（改善 %d/%d 场）"
              % (np.median([r["before_hold"] for r in ok]),
                 np.median([r["after_hold"] for r in ok]),
                 sum(1 for x in imp if x > 0.2), len(ok)))
        good = [r for r in ok if r["after_hold"] <= 1.5]
        print("校正后验收帧 ≤1.5px：%d/%d 场" % (len(good), len(ok)))
    print("FIXQUAD_OK → %s" % a.out)


if __name__ == "__main__":
    main()
