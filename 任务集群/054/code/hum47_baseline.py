# -*- coding: utf-8 -*-
"""任务-047 第 1 步：量清楚现在 H（相对它的输入 F、相对 2D 检测）丢了多少发力。

三组量（13 段 × 两只手）：
  1. **3D 腕速度峰** H/F —— 峰值速度保留率（米/秒，取整段最大，另报 p99.5 防单帧尖峰）
  2. **2D 腕速度峰** H/kp2d —— 把 H 的腕投回画面，和 kp2d 的腕逐帧位移比；顺带报 F/kp2d（F 自己丢没丢）
  3. **伸展距离转折点保留**：在 F 上找「肩→腕距离」的局部最大/最小
     （显著度 ≥ 3 cm、顶上至少 3 帧宽），看 H 在同一时刻还剩多少：
         retention = (H[t] − 基线) / (F[t] − 基线)，基线 = F 在窗口内去掉峰附近的 30% 分位中位
     另报 H/F 的「伸展幅度比」（整段 max−min）

用法：python analysis/hum47_baseline.py [--fit-json 消融结果.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import find_peaks
from paths import DATA_ROOT

NPZ = DATA_ROOT + "/_wb_040/npz"
SH, EL, WR = 6, 8, 10          # COCO17 右肩/右肘/右腕
L_SH, L_EL, L_WR = 5, 7, 9


def load(name):
    F = np.load(os.path.join(NPZ, "F_%s.npz" % name), allow_pickle=True)
    H = np.load(os.path.join(NPZ, "H_%s.npz" % name), allow_pickle=True)
    st = json.loads(str(F["settings"]))
    focal = float(st["focal"])
    hw = (int(st["height"]), int(st["width"]))
    return F, H, focal, hw, float(F["fps"])


def project(X, focal, hw):
    cx, cy = hw[1] / 2.0, hw[0] / 2.0
    z = np.maximum(X[..., 2], 1e-6)
    return np.stack([cx + focal * X[..., 0] / z, cy + focal * X[..., 1] / z], -1)


def speed_3d(X, k, fps):
    w = X[:, k, :]
    v = np.linalg.norm(np.diff(w, axis=0), axis=1) * fps
    return float(v.max()), float(np.percentile(v, 99.5))


def speed_2d(uv, fps):
    d = np.linalg.norm(np.diff(uv, axis=0), axis=1) * fps
    return float(d.max()), float(np.percentile(d, 99.5))


def turning(s, prom=0.03, width=3):
    """F 上找显著转折点（最大与最小），返回 [(t, '+'), (t, '-')]。"""
    s = np.asarray(s, float)
    idx_p, _ = find_peaks(s, prominence=prom, width=width)
    idx_n, _ = find_peaks(-s, prominence=prom, width=width)
    return [(int(t), "+") for t in idx_p] + [(int(t), "-") for t in idx_n]


def retention(Fs, Hs, anchors, win=8):
    out = []
    for t, kind in anchors:
        lo, hi = max(0, t - win), min(len(Fs), t + win + 1)
        base = float(np.median(np.concatenate([Fs[lo:max(lo, t - 2)], Fs[min(hi, t + 3):hi]]))) \
            if hi - lo > 5 else float(np.median(Fs[lo:hi]))
        den = Fs[t] - base
        if abs(den) < 0.015:                     # 转折点本身太小，比值没意义
            continue
        out.append(float((Hs[t] - base) / den))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DATA_ROOT + "/_wb_047/baseline.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    names = sorted(os.path.basename(p)[2:-4] for p in glob.glob(os.path.join(NPZ, "H_hum40_*.npz")))
    rows = []
    print("%-22s %-3s %-16s %-16s %-18s %-10s %s" % (
        "段", "手", "3D峰 H/F (m/s)", "2D峰 H/kp2d (px/s)", "伸展转折保留", "幅度比H/F", "转折点"))
    for nm in names:
        F, H, focal, hw, fps = load(nm)
        XF = np.asarray(F["joints_cam"], float)
        XH = np.asarray(H["joints_cam"], float)
        kp = np.asarray(F["kp2d"], float)
        for k, (sh, wr) in enumerate(((L_SH, L_WR), (SH, WR))):
            pF, pF99 = speed_3d(XF, wr, fps)
            pH, pH99 = speed_3d(XH, wr, fps)
            uvF = project(XF[:, wr], focal, hw)
            uvH = project(XH[:, wr], focal, hw)
            sF, _ = speed_2d(uvF, fps)
            sH, _ = speed_2d(uvH, fps)
            kp_ok = np.isfinite(kp[:, wr, 0])
            if kp_ok.sum() > 5:
                uy = kp[kp_ok, wr, :2]
                skp, _ = speed_2d(uy, fps)
            else:
                skp = float("nan")
            extF = np.linalg.norm(XF[:, wr] - XF[:, sh], axis=-1)
            extH = np.linalg.norm(XH[:, wr] - XH[:, sh], axis=-1)
            anchors = turning(extF)
            ret = retention(extF, extH, anchors)
            amp = (extH.max() - extH.min()) / max(extF.max() - extF.min(), 1e-9)
            rows.append(dict(seg=nm, hand=k,
                             v3_ratio=pH / max(pF, 1e-9), v3_ratio_p99=pH99 / max(pF99, 1e-9),
                             v2_ratio=sH / max(skp, 1e-9), v2F_ratio=sF / max(skp, 1e-9),
                             ret_med=float(np.median(ret)) if ret else float("nan"),
                             ret_n=len(ret), amp_ratio=float(amp),
                             ext_F_range_cm=float((extF.max() - extF.min()) * 100)))
            print("%-22s %-3d %6.2f/%6.2f (p99 %.2f) %6.2f/%6.2f      %5.1f%% (n=%d)     %.2f      %d" % (
                nm[8:], k, pH, pF, pH99 / max(pF99, 1e-9), sH, skp,
                100 * np.median(ret) if ret else float("nan"), len(ret), amp, len(anchors)),
                flush=True)
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    r = np.array([x["v3_ratio"] for x in rows])
    rp = np.array([x["v3_ratio_p99"] for x in rows])
    ret = np.array([x["ret_med"] for x in rows])
    v2 = np.array([x["v2_ratio"] for x in rows])
    print("\n中位：3D峰 H/F %.2f（p99 %.2f）｜2D峰 H/kp2d %.2f｜伸展转折保留 %.1f%%｜幅度比 %.2f"
          % (np.nanmedian(r), np.nanmedian(rp), np.nanmedian(v2), 100 * np.nanmedian(ret),
             np.nanmedian([x["amp_ratio"] for x in rows])))
    print("最差段（3D 峰）：%s" % ", ".join(
        "%s %.2f" % (x["seg"][8:], x["v3_ratio"]) for x in sorted(rows, key=lambda z: z["v3_ratio"])[:4]))
    print("BASELINE_OK → %s" % a.out)


if __name__ == "__main__":
    main()
