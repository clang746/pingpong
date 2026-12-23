# -*- coding: utf-8 -*-
"""任务-051 指标汇总（本机 CPU）。

输入：E:/pingpong_data/_wb_051/{npz,npz_scaled}/  H/F npz、vote5.json、jobs_r4.json、
      varc_all.json（服务器合并后拉回）。
输出：指标_051.json（每段腕峰/伸展/抖动/IoU 检查）、三件套一致性表、
      曲线 npz（画图用）。
"""
import glob
import json
import os
import sys

import numpy as np

W51 = r"E:/pingpong_data/_wb_051"


def medfilt_time(v, fps, ms=100.0):
    k = max(1, int(round(fps * ms / 1000.0)))
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return np.asarray(v, float)
    pad = k // 2
    vp = np.pad(np.asarray(v, float), pad, mode="edge")
    return np.median(np.stack([vp[i:i + len(v)] for i in range(k)]), axis=0)


def seg_metrics(joints, fps, i_imp=None):
    """joints: (N,17,3) 相机系；返回腕峰/基线/伸展/抖动。
    i_imp: 击球帧索引；给了就额外算 ±0.3 s 窗口内的 100ms 峰（防全窗垃圾帧冒峰）。"""
    sp = {}
    for name, idx in (("Lw", 9), ("Rw", 10), ("hip", 11)):
        d = np.linalg.norm(np.diff(joints[:, idx], axis=0), axis=-1)
        v = np.r_[d, d[-1]] * fps
        sp[name] = v
    peak_raw = float(max(sp["Lw"].max(), sp["Rw"].max()))
    lw100, rw100 = medfilt_time(sp["Lw"], fps), medfilt_time(sp["Rw"], fps)
    peak100 = float(max(lw100.max(), rw100.max()))
    peak100_imp = None
    if i_imp is not None:
        half = int(round(0.3 * fps))
        lo, hi = max(0, i_imp - half), min(len(joints), i_imp + half + 1)
        peak100_imp = float(max(lw100[lo:hi].max(), rw100[lo:hi].max()))
    hip_p50 = float(np.percentile(sp["hip"], 50))
    hip, knee, ank = joints[:, 11:13], joints[:, 13:15], joints[:, 15:17]
    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1)
    leg = dist(hip[:, 0], knee[:, 0]) + dist(knee[:, 0], ank[:, 0])
    ha = dist(hip[:, 0], ank[:, 0])
    leg2 = dist(hip[:, 1], knee[:, 1]) + dist(knee[:, 1], ank[:, 1])
    ha2 = dist(hip[:, 1], ank[:, 1])
    ext_r = float(max((ha / np.maximum(leg, 1e-6)).max(),
                      (ha2 / np.maximum(leg2, 1e-6)).max()))
    over_cm = float(max(0.0, max((ha - leg).max(), (ha2 - leg2).max())) * 100)
    jitter_cms = float(np.median(np.r_[np.linalg.norm(np.diff(joints[:, 10], axis=0), axis=-1),
                                       np.linalg.norm(np.diff(joints[:, 9], axis=0), axis=-1)]
                                  ) * fps * 100)
    return {"peak_raw": peak_raw, "peak_100ms": peak100, "peak_100ms_impact": peak100_imp,
            "hip_p50": hip_p50,
            "stretch_ratio_max": ext_r, "overstretch_cm": over_cm,
            "jitter_cm_s": jitter_cms, "n": int(len(joints))}


def proj_bbox(J, focal, w, h):
    K = np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]])
    x = K @ J.T
    pj = (x[:2] / x[2]).T
    return np.array([pj[:, 0].min(), pj[:, 1].min(), pj[:, 0].max(), pj[:, 1].max()])


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def load_one(path, vote, techmap, fmap):
    d = np.load(path, allow_pickle=True)
    st = json.loads(str(d["settings"]))
    J = np.asarray(d["joints_cam"], np.float64)
    fps = float(d["fps"])
    tag = st.get("video_id")
    # F/H 的 npz 'frames' 是合成的 start+i（生产输入帧是连续的，没错）；本实验的
    # opentt 输入真实源帧是步长 4/2/1，须从 settings 的 start/end 重建真实源帧。
    n = len(J)
    if n > 1 and st.get("end") is not None and st.get("start") is not None:
        stride = max(1.0, (st["end"] - st["start"]) / (n - 1))
        real_fr = np.round(np.asarray(st["start"]) + np.arange(n) * stride).astype(int)
    else:
        real_fr = np.asarray(d["frames"], int)
    i_imp = int(np.argmin(np.abs(real_fr - fmap[tag]))) if tag in fmap else None
    m = seg_metrics(J, fps, i_imp)
    m["fps"] = fps
    m["i_imp"] = i_imp
    m["tech"] = techmap.get(tag, st.get("tech", "?"))
    if tag in vote and i_imp is not None:
        pb = proj_bbox(J[i_imp], st.get("focal", 1450.0), st.get("width", 1920),
                       st.get("height", 1080))
        m["iou_vote"] = round(iou(pb, np.asarray(vote[tag]["box"], float)), 3)
    else:
        m["iou_vote"] = None
    m["src_H"] = os.path.basename(path)
    return m


def main():
    vote = json.load(open(os.path.join(W51, "vote5.json"), encoding="utf-8"))
    jobs = json.load(open(os.path.join(W51, "jobs_r4.json"), encoding="utf-8"))
    techmap, fmap = {}, {}
    for x in jobs:
        tag = "%s_%06d" % (x["video"], x["frame"])
        techmap[tag] = x["tech"]
        fmap[tag] = x["frame"]
        techmap["g1s1"] = techmap["g1s2"] = techmap["g1s4"] = "trio"
        fmap["g1s1"] = fmap["g1s2"] = fmap["g1s4"] = 12314

    out = {"segments": {}, "scaled_trio": {}}
    # ---- H（主，_wb_051/npz）----
    for f in sorted(glob.glob(os.path.join(W51, "npz", "H_hum40_*.npz"))):
        d = np.load(f, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        tag = st.get("video_id")
        out["segments"][tag] = load_one(f, vote, techmap, fmap)
    # ---- F 同段（处理损失要用 F 峰）----
    for f in sorted(glob.glob(os.path.join(W51, "npz", "F_hum40_*.npz"))):
        d = np.load(f, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        tag = st.get("video_id")
        if tag in out["segments"]:
            out["segments"][tag]["F"] = {
                k: v for k, v in load_one(f, vote, techmap, fmap).items()
                if k in ("peak_raw", "peak_100ms", "peak_100ms_impact", "hip_p50",
                         "stretch_ratio_max", "overstretch_cm", "jitter_cm_s")}
    # ---- scaled 三件套 ----
    for f in sorted(glob.glob(os.path.join(W51, "npz_scaled", "H_hum40_*.npz"))):
        d = np.load(f, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        tag = st.get("video_id")
        out["scaled_trio"][tag] = load_one(f, {}, techmap, fmap)

    # ---- 曲线 npz：H vs F（game_1_014383）+ 三件套 ----
    def series(path):
        d = np.load(path, allow_pickle=True)
        J = np.asarray(d["joints_cam"], np.float64)
        fps = float(d["fps"])
        dt = 1.0 / fps
        v = np.linalg.norm(np.diff(J[:, 10], axis=0), axis=-1) / dt
        return np.r_[v, v[-1]], fps

    tag0 = "game_1_014383"
    for pre in ("H_hum40_v", "F_hum40_v"):
        f = os.path.join(W51, "npz", "%sgame_1_014383_*.npz" % pre)
        hit = glob.glob(f)
        if hit:
            v, fps = series(hit[0])
            np.savez(os.path.join(W51, "series_%s_%s.npz" % (pre[:1], tag0)), v=v, fps=fps)
    for name in ("g1s4", "g1s2", "g1s1"):
        hit = glob.glob(os.path.join(W51, "npz", "H_hum40_v%s_*.npz" % name))
        if hit:
            v, fps = series(hit[0])
            np.savez(os.path.join(W51, "series_H_%s.npz" % name), v=v, fps=fps)

    # ---- 一致性判定（第 3 步口径）----
    trio = {}
    for name in ("g1s4", "g1s2", "g1s1"):
        if name in out["segments"]:
            trio[name] = out["segments"][name]
    trio_s = out["scaled_trio"]
    cons = {}
    if {"g1s4", "g1s2", "g1s1"} <= set(trio):
        b = trio["g1s4"]
        for nm, ref in (("g1s2", trio["g1s2"]), ("g1s1", trio["g1s1"])):
            cons[nm + "_prod"] = {
                "peak_diff_pct": round(100 * (ref["peak_100ms_impact"] - b["peak_100ms_impact"])
                                       / max(b["peak_100ms_impact"], 1e-9), 1),
                "over_cm_diff": round(ref["overstretch_cm"] - b["overstretch_cm"], 2),
                "jitter_diff_pct": round(100 * (ref["jitter_cm_s"] - b["jitter_cm_s"])
                                         / max(b["jitter_cm_s"], 1e-9), 1)}
        for nm, ref in (("g1s2", trio_s.get("g1s2")), ("g1s1", trio_s.get("g1s1"))):
            if ref:
                cons[nm + "_scaled"] = {
                    "peak_diff_pct": round(100 * (ref["peak_100ms"] - b["peak_100ms"])
                                           / max(b["peak_100ms"], 1e-9), 1),
                    "over_cm_diff": round(ref["overstretch_cm"] - b["overstretch_cm"], 2),
                    "jitter_diff_pct": round(100 * (ref["jitter_cm_s"] - b["jitter_cm_s"])
                                             / max(b["jitter_cm_s"], 1e-9), 1)}
    out["consistency"] = cons

    # ---- IoU 筛查（骨架 vs 投票框）----
    out["iou_flag"] = {k: v["iou_vote"] for k, v in sorted(out["segments"].items())
                       if v.get("iou_vote") is not None and v["iou_vote"] < 0.3}

    json.dump(out, open(os.path.join(W51, "指标_051.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("段数", len(out["segments"]), " scaled", len(out["scaled_trio"]))
    print("IoU<0.3 可疑段:", json.dumps(out["iou_flag"], ensure_ascii=False))
    print("一致性:", json.dumps(cons, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
