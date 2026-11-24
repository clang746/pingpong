# -*- coding: utf-8 -*-
"""任务-061 轨迹拟合（离线，只读锚点，不跑 GPU）。

输入 anchors.json（tbl70_h2.py --anchors 产出）：
  {vid: {n, fps, k:[帧号], q:[[4角][2]]}}

做法（局部鲁棒直线，不是全局样条 —— 全局样条在稀疏带噪锚点上会震荡）：
  1. 先做「邻居多数票」清洗：某锚点与前后 ±5 秒内锚点的中位差 > 3% 画面宽 → 判为坏点丢掉；
  2. 每一帧取 ±2 秒窗内的干净锚点，对 8 个坐标各做 Huber 加权直线拟合（2 轮 IRLS），
     在**该帧处**取值 —— 在帧处取值就没有平滑滞后；
  3. 窗内锚点 ≥2 用拟合，=1 用该锚点常值，=0 不出值（该帧不画）；
  4. 拟合值离最近锚点 > 6% 画面宽 → 回退成最近锚点（防跑飞）；
  5. 全段锚点 MAD < 0.8% 画面宽 → 整段冻结成中位（机位没动）。
"""
import argparse
import json
import os

import numpy as np

W = 960.0


def pair_to(q, ref):
    best, bq = None, None
    for rev in (False, True):
        qq = q[::-1] if rev else q
        for s in range(4):
            c = np.roll(qq, s, axis=0)
            d = float(np.sum(np.linalg.norm(c - ref, axis=1)))
            if best is None or d < best:
                best, bq = d, c
    return bq


def clean(kk, Q, fps, thr_frac=0.03, span_sec=3.0):
    """留一法清洗：用 ±span 秒内其它锚点拟合直线，预测该点；预测不中的判坏点。

    不能用「邻居中位数」——摄像头真在动时邻居本来就该差很多（合成测试里会把好点全砍掉）。
    """
    m = len(kk)
    if m < 4:
        return np.ones(m, bool)
    span = span_sec * fps
    Y = Q.reshape(m, -1)
    keep = np.ones(m, bool)
    for i in range(m):
        lo = int(np.searchsorted(kk, kk[i] - span, "left"))
        hi = int(np.searchsorted(kk, kk[i] + span, "right"))
        idx = [j for j in range(lo, hi) if j != i]
        if len(idx) < 3:
            continue
        idx = np.asarray(idx)
        v = robust_line(kk[idx], Y[idx], kk[i], delta=2.5, rounds=2).reshape(4, 2)
        d = float(np.mean(np.linalg.norm(Q[i] - v, axis=1)))
        if d > thr_frac * W:
            keep[i] = False
    return keep


def robust_line(t, Y, t0, delta=3.0, rounds=2):
    """Huber 加权直线 y = a + b*(t-t0)，返回在 t0 处的值 a。Y: (m,8)"""
    x = t - t0
    A = np.stack([np.ones_like(x), x], 1)          # (m,2)
    m = len(x)
    w = np.ones(m)
    coef = np.zeros((2, Y.shape[1]))
    for _ in range(rounds):
        coef, *_ = np.linalg.lstsq(A * w[:, None], Y * w[:, None], rcond=None)
        res = (Y - A @ coef).reshape(m, 4, 2)
        r = np.linalg.norm(res, axis=2).mean(1)     # 每个锚点的平均角位移(px)
        s = 1.4826 * float(np.median(r)) + 1e-6
        w = np.where(r <= delta * s, 1.0, (delta * s) / np.maximum(r, 1e-6))
    return coef[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--win-sec", type=float, default=2.0)
    ap.add_argument("--maxgap", type=float, default=4.0)
    ap.add_argument("--freeze-mad", type=float, default=0.008)
    ap.add_argument("--stab", default="", help="stab_clean.json：用与 M 相同的静止段判据")
    ap.add_argument("--vids", default="")
    a = ap.parse_args()
    AN = json.load(open(a.anchors, encoding="utf-8"))
    ST = {}
    if a.stab and os.path.exists(a.stab):
        ST = {k: bool(v.get("still")) for k, v in json.load(open(a.stab, encoding="utf-8")).items()}
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    T, rep = {}, {}
    for vid in sorted(AN, key=int):
        if only and vid not in only:
            continue
        d = AN[vid]; n = int(d["n"]); fps = float(d["fps"])
        kk = np.asarray(d["k"], float); Q = np.asarray(d["q"], float)
        if len(kk) == 0:
            continue
        ref = Q[0]
        Q = np.array([pair_to(q, ref) for q in Q])
        keep = clean(kk, Q, fps)
        kk, Q = kk[keep], Q[keep]
        if len(kk) == 0:
            continue
        med = np.median(Q, axis=0)
        mad = float(np.median(np.mean(np.linalg.norm(Q - med, axis=2), axis=1))) / W
        dev = np.mean(np.linalg.norm(Q - med, axis=2), axis=1) / W
        maxdev = float(np.percentile(dev, 90))   # 用 p90 不用 max：个别坏锚点不该否决冻结
        # 与 M（060 发布版）完全一致的静止判据：stab_clean 的 still，或最大偏离 <2% 画面宽
        still = ST.get(vid, maxdev < 0.02)
        frames, show = {}, {}
        if still:
            for k in range(n):
                frames[str(k)] = np.round(med, 1).tolist(); show[str(k)] = 1
            mode = "freeze"
        else:
            win = a.win_sec * fps
            maxgap = a.maxgap * fps
            Y = Q.reshape(len(Q), -1)
            last = None
            for k in range(n):
                lo = int(np.searchsorted(kk, k - win, "left"))
                hi = int(np.searchsorted(kk, k + win, "right"))
                if hi - lo >= 2:
                    v = robust_line(kk[lo:hi], Y[lo:hi], float(k))
                elif hi - lo == 1:
                    v = Y[lo].copy()
                else:
                    # 窗外无锚点：取最近锚点常值（如果不太远），否则沿用上一帧
                    j = int(np.argmin(np.abs(kk - k)))
                    if abs(kk[j] - k) <= maxgap:
                        v = Y[j].copy()
                    elif last is not None:
                        v = last
                    else:
                        show[str(k)] = 0
                        continue
                v = v.reshape(4, 2)
                j = int(np.argmin(np.abs(kk - k)))
                if abs(kk[j] - k) <= maxgap:
                    if float(np.mean(np.linalg.norm(v - Q[j], axis=1))) > 0.06 * W:
                        v = Q[j].copy()
                frames[str(k)] = np.round(v, 1).tolist()
                jj = int(np.argmin(np.abs(kk - k)))
                show[str(k)] = 1 if abs(kk[jj] - k) <= maxgap else 0
                last = v.reshape(-1)
            mode = "fit"
        T[vid] = dict(ok=True, n=n, frames=frames, show=show, mode=mode)
        rep[vid] = dict(n_anchor=len(kk), n_raw=len(d["k"]), mad=round(mad, 4),
                        maxdev=round(maxdev, 4), still=bool(still), mode=mode,
                        show_pct=round(100.0 * sum(show.values()) / max(n, 1), 1))
        print("v%-3s %s 锚点 %d/%d MAD %.2f%% 画框 %.0f%%"
              % (vid, mode, len(kk), len(d["k"]), 100 * mad, 100.0 * sum(show.values()) / max(n, 1)),
              flush=True)
    json.dump(T, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    if a.report:
        json.dump(rep, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out, len(T), "段")


if __name__ == "__main__":
    main()
