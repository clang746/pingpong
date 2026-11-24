# -*- coding: utf-8 -*-
"""任务-061：镜头刚动时「框晚了几帧」（H vs T）。

定义（可复现、不看画面）：
  1. 用相位相关的逐帧位移 |Δ| 当画面运动信号 s_img；
  2. 起始判据：s_img 由持续安静（前 15 帧都 < 0.6×阈值）上穿阈值 3×中位 → 一个运动起始点；
  3. 对每个起始点 t0，找该版本框速度 s_box 第一次超过 0.8 px/帧 的帧 t1；
     迟滞 = t1 - t0（帧）；超 60 帧记「未跟上」。
静止段（无运动起始点）不出数，不参与平均。
"""
import argparse
import json

import numpy as np


def box_vel(frames, n):
    ks = sorted(int(k) for k in frames.keys())
    q = np.array([frames[str(k)] for k in ks], float)[:n]
    if len(q) < 2:
        return np.zeros(n)
    d = np.linalg.norm(np.diff(q, axis=1), axis=2).mean(1)
    v = np.concatenate([[0.0], d])
    return np.pad(v, (0, max(0, n - len(v))))[:n]


def smooth(x, w=3):
    if len(x) < w:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def onsets(s, thr, quiet=8):
    out = []
    for t in range(quiet, len(s)):
        if s[t] < thr:
            continue
        if s[t - 1] >= thr:
            continue
        if np.all(s[t - quiet:t] < 0.85 * thr):
            out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--h", required=True)
    ap.add_argument("--t", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    MO = json.load(open(a.motion, encoding="utf-8"))
    H = json.load(open(a.h, encoding="utf-8"))
    T = json.load(open(a.t, encoding="utf-8"))
    rows, allH, allT = {}, [], []
    for vid in MO:
        if vid not in H or vid not in T:
            continue
        mo = MO[vid]; n = int(mo["n"]); fps = float(mo["fps"])
        s_img = smooth(np.array([np.hypot(d[0], d[1]) for d in mo["d"]], float))
        base = float(np.percentile(s_img, 20)) + 1e-6
        med = base
        thr = max(0.7, 2.2 * base)
        on = onsets(s_img, thr)
        vH = smooth(box_vel(H[vid]["frames"], n))
        vT = smooth(box_vel(T[vid]["frames"], n))
        rec, lH, lT = [], [], []
        for t0 in on:
            r = dict(t0=int(t0), sec=round(t0 / fps, 2))
            for tag, v in (("H", vH), ("T", vT)):
                k = None
                for j in range(t0, min(n, t0 + 61)):
                    if v[j] > 0.8:
                        k = j; break
                r[tag] = None if k is None else int(k - t0)
            for tag, v in (("H", vH), ("T", vT)):
                w0, w1 = t0 + 1, min(n, t0 + 11)
                if w1 > w0:
                    si = float(np.median(s_img[w0:w1]))
                    sb = float(np.median(v[w0:w1]))
                    r["g" + tag] = round(sb / max(si, 1e-6), 3)
            if r["H"] is not None:
                lH.append(r["H"])
            if r["T"] is not None:
                lT.append(r["T"])
            rec.append(r)
        gH = [r["gH"] for r in rec if "gH" in r]
        gT = [r["gT"] for r in rec if "gT" in r]
        rows[vid] = dict(fps=fps, n=n, n_onset=len(on), med=round(med, 2), thr=round(thr, 2),
                         gainH=round(float(np.median(gH)), 2) if gH else None,
                         gainT=round(float(np.median(gT)), 2) if gT else None,
                         lagH_med=round(float(np.median(lH)), 1) if lH else None,
                         lagT_med=round(float(np.median(lT)), 1) if lT else None,
                         detail=rec[:20])
        allH += lH; allT += lT
        if on:
            print("v%-3s 起始 %2d 次  跟随增益 H %s / T %s（1.0=完全跟上）" % (
                vid, len(on), rows[vid]["gainH"], rows[vid]["gainT"]), flush=True)
    print("")
    print("全部 %d 次运动起始：H 中位 %s 帧（%.2f 秒）  T 中位 %s 帧（%.2f 秒）" % (
        len(allH), np.median(allH) if allH else "-",
        (np.median(allH) / 30.0) if allH else 0,
        np.median(allT) if allT else "-",
        (np.median(allT) / 30.0) if allT else 0))
    if allH and allT:
        print("H 迟滞 >10 帧的比例 %.0f%%，T %.0f%%" % (
            100.0 * np.mean(np.array(allH) > 10), 100.0 * np.mean(np.array(allT) > 10)))
    if a.out:
        json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("写出", a.out)


if __name__ == "__main__":
    main()
