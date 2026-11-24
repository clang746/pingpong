# -*- coding: utf-8 -*-
"""hum45 · 用「同一个人挥拍瞬间的重复性」估噪声并去噪（用户 11-13 提）。

原理：
  同一个人同一技术反复挥拍，动作是可重复的 → 逐拍统计量的**拍间离散**就是噪声估计。
  若噪声是独立同分布，N 拍平均后标准误 = σ/√N；此时
    - 若「同人两段的差」≈ σ/√N 量级 → 那是噪声，平均能救；
    - 若远大于 σ/√N          → 那是系统偏置（不是噪声），平均救不了。

本脚本对每段：
  1. 用 H 骨架右手腕速度找挥拍峰值（最小间隔 0.35 s）；
  2. 每个峰值取 ±win 秒窗口，窗口内对每个量取中位 → 一拍一个值；
  3. 输出：拍间 std（噪声）、拍数 N、标准误 σ/√N、段中位。
再跨段比较：同人两段差 vs 不同人差 vs 标准误，判定"是噪声还是偏置"。

用法：python analysis/hum45_stroke_avg.py
"""
import glob
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
H43 = os.path.join(DATA, "_claude_手部诊断", "out")
HNPZ = os.path.join(DATA, "_wb_040", "npz")
PNP = os.path.join(DATA, "_wb_011", "session_pnp.json")
PALM = [0, 5, 9, 13, 17]


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def find_peaks(x, min_dist, prom):
    """极简峰值：局部极大 + 最小间隔 + 相对突出度。"""
    idx = []
    for i in range(1, len(x) - 1):
        if x[i] >= x[i - 1] and x[i] > x[i + 1] and x[i] >= prom:
            if not idx or i - idx[-1] >= min_dist:
                idx.append(i)
            elif x[i] > x[idx[-1]]:
                idx[-1] = i
    return np.array(idx, int)


def series(name, pnp):
    """一段 → 逐帧量（相机系；有 PnP 时再给人体系 up 分量）。"""
    d = np.load(os.path.join(H43, "hand43_%s.npz" % name), allow_pickle=True)
    h = np.load(os.path.join(HNPZ, "%s.npz" % name), allow_pickle=True)
    J = np.asarray(d["hand3d_cam"], float)[:, 1]
    A = np.asarray(d["angles"], float)[:, 1]
    jc = np.asarray(h["joints_cam"], float)
    fps = float(h["fps"])
    T = min(len(J), len(jc), len(A))
    ok = np.isfinite(J[:T]).all(axis=(1, 2)) & np.isfinite(jc[:T]).all(axis=(1, 2))
    out = {}
    pn = unit(np.cross(J[:T, 5] - J[:T, 0], J[:T, 17] - J[:T, 0]))
    fa = unit(jc[:T, 10] - jc[:T, 8])
    hand = unit(J[:T, 9] - J[:T, 0])
    out["flex"] = A[:T, 1]
    out["dev"] = A[:T, 2]
    out["twist"] = A[:T, 0]
    out["hand_fa"] = np.degrees(np.arccos(np.clip((hand * fa).sum(1), -1, 1)))
    out["palm_w"] = np.degrees(np.arccos(np.clip((pn[1:] * pn[:-1]).sum(1), -1, 1)))
    out["palm_w"] = np.append(out["palm_w"], out["palm_w"][-1])
    e = pnp.get(json.loads(str(h["settings"])).get("session_key"))
    if e is not None:
        R = np.asarray(e["R"], float)
        out["palm_up"] = pn @ R[:, 2]
    sp = np.zeros(T)
    sp[:-1] = np.linalg.norm(np.diff(jc[:T, 10], axis=0), axis=1) * fps
    out["speed"] = sp
    out["ok"] = ok
    return out, fps


def main():
    pnp = json.load(open(PNP, encoding="utf-8"))
    WIN = 0.40
    rows = []
    print("== 逐段：按挥拍峰值切窗，逐拍取中位 ==")
    print("%-22s %-5s %-8s %-10s %-10s %-10s %-10s" %
          ("段", "拍数", "拍速峰值", "flex 拍间std", "flex σ/√N", "palm_up 拍间std", "palm_up σ/√N"))
    for p in sorted(glob.glob(os.path.join(H43, "hand43_H_*.npz"))):
        n = os.path.basename(p)[7:-4]
        s, fps = series(n, pnp)
        ok = s["ok"]
        sp = np.where(ok, s["speed"], 0.0)
        prom = np.percentile(sp[ok], 70) if ok.any() else 0
        pk = find_peaks(sp, int(0.35 * fps), prom)
        if len(pk) < 3:
            continue
        w = int(WIN * fps)
        vals = {k: [] for k in ("flex", "dev", "twist", "hand_fa", "palm_up", "palm_w")}
        for i in pk:
            lo, hi = max(0, i - w), min(len(sp), i + w + 1)
            m = ok[lo:hi]
            if m.sum() < 5:
                continue
            for k in vals:
                if k in s:
                    vals[k].append(float(np.nanmedian(s[k][lo:hi][m])))
        N = len(vals["flex"])
        if N < 3:
            continue
        def st(k):
            v = np.asarray(vals[k], float)
            return float(np.std(v, ddof=1)) if len(v) > 2 else np.nan
        r = dict(name=n, video=n.split("_")[2], N=N, peak=float(np.median(sp[pk])),
                 flex_std=st("flex"), palm_std=st("palm_up") if "palm_up" in vals["flex"][:1] or True else np.nan,
                 means={k: float(np.mean(vals[k])) for k in vals})
        r["flex_se"] = r["flex_std"] / np.sqrt(N)
        # palm_up 只在有 PnP 时有
        if "palm_up" in s:
            v = np.asarray(vals["palm_up"], float)
            r["palm_std"] = float(np.std(v, ddof=1))
            r["palm_se"] = r["palm_std"] / np.sqrt(N)
            r["palm_mean"] = float(np.mean(v))
        rows.append(r)
        print("%-22s %-5d %-8.0f %-10.1f %-10.1f %-10s %-10s" % (
            n[8:], N, r["peak"], r["flex_std"], r["flex_se"],
            "%.3f" % r["palm_std"] if "palm_std" in r else "—",
            "%.3f" % r["palm_se"] if "palm_se" in r else "—"))

    # 跨段：同人 vs 不同人，并和标准误比
    print("\n== 判定：同人两段的差 是噪声还是偏置 ==")
    print("%-10s %-14s %-14s %-14s %s" % ("量", "同人段差", "不同人差", "平均标准误", "结论"))
    for key, se_key in (("flex", "flex_se"), ("palm_up", "palm_se")):
        if key == "palm_up":
            rs = [r for r in rows if "palm_mean" in r]
            get = lambda r: r.get("palm_mean", np.nan)
        else:
            rs = rows
            get = lambda r: r["means"]["flex"]
        w, b, se = [], [], []
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                d = abs(get(rs[i]) - get(rs[j]))
                (w if rs[i]["video"] == rs[j]["video"] else b).append(d)
        se = [r.get(se_key, np.nan) for r in rs]
        if not w or not b:
            continue
        se_med = float(np.nanmedian(se))
        verdict = "噪声为主（可平均掉）" if np.median(w) < 3 * se_med else "**偏置**（平均救不了）"
        print("%-10s %-14.2f %-14.2f %-14.3f %s" % (key, np.median(w), np.median(b), se_med, verdict))
    print("\n（判据：同人两段差 < 3×标准误 → 属于噪声；否则是系统偏置）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
