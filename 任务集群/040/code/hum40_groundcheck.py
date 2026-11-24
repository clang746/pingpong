#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步：核对「脚的最低点是不是在地面上，而且反复规律出现」。

用户 2026-11-09 04:37：
  人的脚虽然会抬高又放下，但是最低点应该在地面上，而且任何一只脚的最低点
  应该是反复规律出现，你看看是不是在你画的地面上，误差多少。

这个检查**不依赖我任何假设**：只看踝点高度随时间的曲线，找局部极小（落地事件），
看这些极小是不是都落在同一个高度上。
  - 散差（p90−p10）小 → 这只脚确实反复落在同一个高度（模型自洽，可以谈地面）
  - 散差大         → 模型的下肢高度本身在漂，那就没有「最低点」可言
然后再把这个高度和**我用的地面 + 踝高**比，差值就是用户要的「误差」。

三个对象都量，别只量自己想量的：
  M2   原样（唯一独立于我的东西）
  F    我的结果（构造上落地就是 a_h，量它是为了证明「不是靠嘴说的」）
  B    v21 那 4 段的 B 档（脚是真观测，做对照）

用法：python analysis/hum40_groundcheck.py [--csv 输出.csv]
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import find_peaks

import hum40_contact as C
from paths import DATA_ROOT

SRC2 = DATA_ROOT + "/_wb_032\npz"
SRC4 = DATA_ROOT + "/_wb_040\npz"
PNP = DATA_ROOT + "/_wb_011\session_pnp.json"


def landings(h, fps, prom_cm=3.0, min_gap=5):
    """h: (N,) 脚踝离地高度（cm）。返回落地事件的帧号与高度。

    落地 = 高度的局部极小。prom_cm 是「往下扎多深才算一次落地」，
    取 3 cm：比测点噪声大，比真实抬脚小。整段不动（没抬过脚）就记 1 次。
    """
    h = np.asarray(h, dtype=np.float64)
    ok = np.isfinite(h)
    if ok.sum() < 5:
        return np.array([], int), np.array([])
    # find_peaks 有个盲点：它**永远不看第一个和最后一个点**。
    # 脚刚好在片段开头/结尾踩地时，那次落地就被漏掉（v74 1034-1103 的「最低 12.6cm」就是这么来的，
    # 而它真正的全局最低其实是贴地的）。所以：先把全局最低补进去，它一定是一次落地。
    gm = int(np.nanargmin(h))
    idx, _ = find_peaks(-h, prominence=prom_cm, distance=min_gap)
    if len(idx) == 0:
        return np.array([gm]), np.array([float(np.nanmin(h))])
    vals = []
    for i in idx:
        a, b = max(0, i - 2), min(len(h), i + 3)
        vals.append(float(np.nanmin(h[a:b])))
    idx = list(int(i) for i in idx)
    if all(abs(gm - i) > 3 for i in idx):
        idx.append(gm)
        vals.append(float(np.nanmin(h)))
    order = np.argsort(idx)
    return np.array(idx, int)[order], np.array(vals)[order]


def stats(h, fps, prom=3.0):
    idx, vals = landings(h, fps, prom)
    out = {"n": int(len(vals))}
    if len(vals) == 0:
        return out
    out["h_p50"] = round(float(np.median(vals)), 2)
    out["h_p10"] = round(float(np.percentile(vals, 10)), 2)
    out["h_p90"] = round(float(np.percentile(vals, 90)), 2)
    out["scatter_cm"] = round(float(np.percentile(vals, 90) - np.percentile(vals, 10)), 2)
    out["h_min"] = round(float(np.min(vals)), 2)
    if len(idx) >= 3:
        d = np.diff(idx) / float(fps)
        out["gap_s_p50"] = round(float(np.median(d)), 2)
        out["gap_cv"] = round(float(np.std(d) / max(np.mean(d), 1e-9)), 2)
    else:
        out["gap_s_p50"] = None
        out["gap_cv"] = None
    out["_idx"] = idx
    out["_vals"] = vals
    return out


def gather(src, tag_skip=("_M3_", "_wrist")):
    out = []
    for p in sorted(glob.glob(os.path.join(src, "*.npz"))):
        b = os.path.basename(p)
        if any(k in b for k in tag_skip):
            continue
        d = np.load(p, allow_pickle=True)
        if "joints_cam" not in d.files:
            continue
        st = json.loads(str(d["settings"])) if "settings" in d.files else {}
        out.append((p, b, st, np.asarray(d["joints_cam"], np.float64), float(d["fps"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DATA_ROOT + "/_wb_040\落地核对.csv")
    args = ap.parse_args()
    cfg = C.load_cfg()
    pnp = json.load(open(PNP, encoding="utf-8"))
    a_h_frac = cfg["anthro"]["a_h_frac"]

    # 场次坐标系：M2 全量拟合（--only 时也要全量，和 hum40_batch_f 一致）
    m2 = gather(SRC2)
    sess = C.build_session_frames(
        [(p, st, Xc, kp[..., 2]) for (p, b, st, Xc, fps) in m2
         for kp in [np.load(p, allow_pickle=True)["kp2d"].astype(np.float64)]],
        pnp, cfg)

    rows = []
    for label, src, want in (("M2", SRC2, None), ("F", SRC4, ("F_",)), ("B", SRC4, ("B_",))):
        for (p, b, st, Xc, fps) in gather(src):
            if want and not b.startswith(want):
                continue
            if not want and not b.startswith(("v1_hum32_", "m0_")):
                continue      # _wb_032 目录里还有 try1_/try2_ 探针稿，不能混进来
            key = C.session_frame_key(st)
            if key not in sess:
                continue
            s = sess[key]
            Xw = C.cam_to_world(Xc, s["R"], s["t"])
            gz = s["ground_z"]
            # 这一版 F/B 自己的地面（存进了 settings）
            own = (st.get("F") or st.get("B") or {}).get("ground_z")
            L1 = float(np.median(np.linalg.norm(Xw[:, [C.L_KN, C.R_KN]] - Xw[:, [C.L_HIP, C.R_HIP]], axis=2)))
            ah = a_h_frac * L1 * 100.0                     # 期望踝高（cm）
            for k, nm in ((0, "左"), (1, "右")):
                h = (Xw[:, (C.L_AN, C.R_AN)[k], 2] - gz) * 100.0
                stt = stats(h, fps)
                if stt["n"] == 0:
                    continue
                rows.append({
                    "方案": label, "片段": "v%s %s-%s" % (st.get("video_id"), st.get("start"), st.get("end")),
                    "脚": nm, "帧": len(h), "地面源": s["source"],
                    "落地次数": stt["n"],
                    "落地高度中位": stt.get("h_p50"),
                    "落地高度p10": stt.get("h_p10"),
                    "落地高度p90": stt.get("h_p90"),
                    "落地散差": stt.get("scatter_cm"),
                    "最低一次": stt.get("h_min"),
                    "期望踝高": round(ah, 2),
                    "与地面差": round(stt.get("h_p50", np.nan) - ah, 2),
                    "间隔秒": stt.get("gap_s_p50"), "间隔CV": stt.get("gap_cv"),
                })
    cols = ["方案", "片段", "脚", "帧", "地面源", "落地次数", "落地高度中位", "落地高度p10",
            "落地高度p90", "落地散差", "最低一次", "期望踝高", "与地面差", "间隔秒", "间隔CV"]
    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # ---- 打印 ----
    def show(label):
        rs = [r for r in rows if r["方案"] == label]
        if not rs:
            return
        print("\n== %s（%d 个脚-段）==" % (label, len(rs)))
        print("%-14s %-3s %4s %7s %7s %7s %7s %6s %7s" % (
            "片段", "脚", "次数", "中位", "p10", "p90", "散差", "最低", "与地面差"))
        for r in rs:
            print("%-14s %-3s %4d %7.1f %7.1f %7.1f %7.1f %6.1f %7.1f" % (
                r["片段"], r["脚"], r["落地次数"], r["落地高度中位"], r["落地高度p10"],
                r["落地高度p90"], r["落地散差"], r["最低一次"], r["与地面差"]))
        sc = [r["落地散差"] for r in rs]
        df = [abs(r["与地面差"]) for r in rs]
        print("  → 散差 中位 %.1f cm（最大 %.1f）；|与地面差| 中位 %.1f cm（最大 %.1f）" % (
            np.median(sc), max(sc), np.median(df), max(df)))

    for lb in ("M2", "B", "F"):
        show(lb)
    print("\nCSV: %s" % args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
