# -*- coding: utf-8 -*-
"""任务-049 · 横向比较几种"击球时刻代理"，用公开数据的**帧级真值**判谁最准。

## 为什么做这个

047 那套判据（峰、抖动、锚点）全部建立在"击球时刻"上，而我们的锚点建在**腕速峰**，
今天量出来 3D 腕速峰只有 **41%** 落在真击球 ±1 帧内（p10 −6.6 / p90 +6.8）。
这是现在最大的单点误差源，比"保峰"重要（保峰已接近可测上限，见 M1）。

## 比哪几种（都不需要跑新模型，用已有的 M2 + 球标注）

| 代号 | 代理 | 物理依据 |
|---|---|---|
| A | 3D 腕速**最大** | 挥拍加速到顶（现在用的） |
| B | 3D 腕速**减速度最大**（速度下降最快的那一帧） | 触球后急刹、随挥开始 |
| C | **2D** 腕↔球像素距离**最小** | 触球那刻手贴着球 |
| D | **3D** 腕↔球**视线**距离最小 | 同上，但在相机系里算，含深度方向的正交距离 |
| E | A 与 D 相乘归一（速度大 且 贴着球） | 两个证据都要 |

注意 D 只能给"点到射线的垂直距离"——球沿视线方向的深度不可知，
所以它约束的是**横向**一致性，不是全部。

## 判据

对每个片段取 ±36 帧（30 fps 网格，击球在第 36 格），算每种代理给出的帧号与真值的差。
报 **|Δ|≤1 帧**、**≤2 帧** 的比例和中位/分位。**±1 帧 @30fps = ±33 ms**，够 047 用。

用法：
  /gemini/code/envs/rv48/bin/python hum49_impact_proxy.py \
      --m2 /gemini/code/zoo/rv49/out/gvhmr4 --calib .../opentt_calib.json \
      --ball /tmp/opentt_json --out .../proxy.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def ray_dist(P, uv, K):
    """点 P(3,) 到「过相机原点、方向 = K^-1·[u,v,1]」这条射线的垂直距离（米）。"""
    d = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    n = np.linalg.norm(d)
    if n < 1e-9:
        return np.nan
    d = d / n
    return float(np.linalg.norm(np.cross(P, d)))


def med3(v):
    """3 帧中值（30 fps 下 100 ms），压单帧尖峰。"""
    if len(v) < 3:
        return v
    return np.median(np.stack([v[:-2], v[1:-1], v[2:]]), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m2", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--ball", default="/tmp/opentt_json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--near", type=int, default=2)
    a = ap.parse_args()

    calib = json.load(open(a.calib, encoding="utf-8"))
    files = sorted(glob.glob(os.path.join(a.m2, "M2_*.npz")))
    rows = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        v, fimp = st["video"], int(st["impact_frame"])
        frames = np.asarray(d["frames"], int)
        J = np.asarray(d["joints_cam"], float)
        kp = np.asarray(d["kp2d"], float)
        n = min(len(frames), len(J))
        frames, J, kp = frames[:n], J[:n], kp[:n]
        stride = int(np.median(np.diff(frames))) if n > 1 else 4
        imp = int(st.get("impact_idx", np.argmin(np.abs(frames - fimp))))
        if not (0 <= imp < n):
            continue
        W = st.get("width", 1920)
        Hh = st.get("height", 1080)
        c = calib[v]
        K = np.array([[c["focal"], 0, W / 2.0], [0, c["focal"], Hh / 2.0], [0, 0, 1]])

        ball = json.load(open(os.path.join(a.ball, "%s_ball.json" % v), encoding="utf-8"))
        buv = []
        for t in range(n):
            src = int(frames[t])
            best, bd = None, 10 ** 9
            for kk, q in ball.items():
                if float(q.get("x", -1)) < 0:
                    continue
                dd = abs(int(kk) - src)
                if dd <= a.near and dd < bd:
                    bd, best = dd, (float(q["x"]), float(q["y"]))
            buv.append(best)

        # 先定"挥的是哪只手"：击球那一两帧谁快谁是持拍手（左撇子别用右腕）
        v0 = np.stack([np.linalg.norm(np.diff(J[:, w], axis=0), axis=-1) * 30.0
                       for w in (9, 10)])
        lo, hi = max(0, imp - 2), min(n, imp + 3)
        wr = 9 + int(np.argmax(v0[:, lo:hi].max(1)))
        sp = v0[wr - 9]
        sp = np.r_[sp, sp[-1]] if len(sp) else np.zeros(1)
        sps = np.r_[sp[:1], med3(sp), sp[-1:]][:n] if n > 2 else sp
        acc = np.r_[0.0, np.diff(sps)]

        # C：2D 腕↔球像素距离
        d2 = np.full(n, np.nan)
        # D：3D 腕↔球视线距离
        d3 = np.full(n, np.nan)
        for t in range(n):
            if buv[t] is None:
                continue
            # 只用持拍手那只腕：另一只手经常从球附近扫过，取 min 会被它带偏
            if kp[t, wr, 2] > 0.3:
                d2[t] = float(np.hypot(kp[t, wr, 0] - buv[t][0], kp[t, wr, 1] - buv[t][1]))
            d3[t] = ray_dist(J[t, wr], buv[t], K)

        def pick(arr, mode):
            if mode == "min":
                if not np.isfinite(arr).any():
                    return None
                return int(np.nanargmin(arr))
            if not np.isfinite(arr).any():
                return None
            return int(np.nanargmax(arr))

        # A10：只在击球 ±10 帧内找峰（相当于"已经知道大概时刻"的前提下能做到多好）
        w_lo, w_hi = max(0, imp - 10), min(n, imp + 11)
        cand = {
            "A_speed": pick(sps, "max"),
            "A10_speed": w_lo + int(np.argmax(sps[w_lo:w_hi])),
            "B_decel": pick(-acc, "max"),
            "C_d2d": pick(d2, "min"),
            "D_d3d": pick(d3, "min"),
        }
        # E：速度归一 × 视线距离归一，两者都小才好 → 取 argmin(speed_norm + d_norm)
        if np.isfinite(d3).any():
            s_n = (sps - np.nanmin(sps)) / max(np.nanmax(sps) - np.nanmin(sps), 1e-9)
            d_n = (d3 - np.nanmin(d3)) / max(np.nanmax(d3) - np.nanmin(d3), 1e-9)
            e = np.where(np.isfinite(d_n), s_n * 0.5 + d_n * 0.5, np.nan)
            cand["E_mix"] = int(np.nanargmin(e))
        else:
            cand["E_mix"] = None

        row = {"key": os.path.basename(f)[3:-4], "tech": st.get("tech"), "hand": st.get("hand"),
               "wrist": "L" if wr == 9 else "R",
               "imp": imp, "n": n, "stride": stride,
               "n_ball": int(np.isfinite(d2).sum())}
        for k, v2 in cand.items():
            row[k] = None if v2 is None else int(v2 - imp)
        rows.append(row)

    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("片段 %d；平均每段有球 %d 格（共 %d 格）"
          % (len(rows), np.mean([r["n_ball"] for r in rows]), np.mean([r["n"] for r in rows])))
    print()
    print("%-9s %5s %6s %6s %6s %6s" % ("代理", "可用", "±1帧", "±2帧", "中位Δ", "p90|Δ|"))
    for k in ("A_speed", "A10_speed", "B_decel", "C_d2d", "D_d3d", "E_mix"):
        v = [r[k] for r in rows if r[k] is not None]
        if not v:
            print("%-9s %5d" % (k, 0))
            continue
        v = np.array(v)
        print("%-9s %5d %5.0f%% %5.0f%% %6.1f %6.1f"
              % (k, len(v), 100 * (np.abs(v) <= 1).mean(), 100 * (np.abs(v) <= 2).mean(),
                 np.median(v), np.percentile(np.abs(v), 90)))
    print()
    bad = sorted([r for r in rows if r.get("D_d3d") is not None],
                 key=lambda r: -abs(r["D_d3d"]))[:6]
    print("D 最差的 6 段（Δ 单位：30fps 帧）:")
    for r in bad:
        print("  %-18s %-12s 腕%s  Δ=%+d  有球 %d/%d 格"
              % (r["key"], r["tech"], r["wrist"], r["D_d3d"], r["n_ball"], r["n"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
