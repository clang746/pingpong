# -*- coding: utf-8 -*-
"""任务-054 · 评估：我们的 3D 骨架 vs EMDB 的 SMPL 真值（相机系 C，12 个对应关节）。

关节对应（COCO17 → SMPL24）：
  肩 5,6→16,17；肘 7,8→18,19；腕 9,10→20,21；髋 11,12→1,2；膝 13,14→4,5；踝 15,16→7,8。
根 = 髋中点。误差一律先做根对齐（MPJPE 口径）；PA-MPJPE 再做刚体 Procrustes。

输出一行一 JSON（便于拼表），字段：mpjpe/pa/axis_med/axis_p90/per_joint/vel/chain/phys。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

COCO2SMPL = [(5, 16), (6, 17), (7, 18), (8, 19), (9, 20), (10, 21),
             (11, 1), (12, 2), (13, 4), (14, 5), (15, 7), (16, 8)]
NAMES = ["L肩", "R肩", "L肘", "R肘", "L腕", "R腕", "L髋", "R髋", "L膝", "R膝", "L踝", "R踝"]


def procrustes(A, B):
    """把 A 刚体对齐到 B（无缩放），返回对齐后的 A。"""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return (A - ca) @ R.T + cb


def ang_speed(p, q, fps):
    """段 p→q 的角速度（度/秒）：相邻帧单位向量夹角。"""
    v = q - p
    v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    d = np.degrees(np.arccos(np.clip(np.sum(v[1:] * v[:-1], axis=1), -1, 1))) * fps
    return np.r_[d[0], d]


def peaks(x, thr_pct=92, min_gap=8):
    thr = np.percentile(x, thr_pct)
    idx = []
    for t in range(1, len(x) - 1):
        if x[t] >= thr and x[t] >= x[t - 1] and x[t] > x[t + 1]:
            if not idx or t - idx[-1] >= min_gap:
                idx.append(t)
    return np.array(idx, int)


def eval_one(our_path, gt_path):
    d = np.load(our_path, allow_pickle=True)
    g = np.load(gt_path, allow_pickle=True)
    O = np.asarray(d["joints_cam"], np.float64)          # (T,17,3)
    G = np.asarray(g["joints_cam"], np.float64)          # (N,24,3)
    good = np.asarray(g["good"], bool)
    fps = float(d["fps"])
    n = min(len(O), len(G))
    O, G, good = O[:n], G[:n], good[:n]
    ok = good.copy()
    # 关节对应
    Po = np.stack([O[:, a] for a, _ in COCO2SMPL], axis=1)      # (T,12,3)
    Pg = np.stack([G[:, b] for _, b in COCO2SMPL], axis=1)
    # 根（髋中点）
    ro = 0.5 * (O[:, 11] + O[:, 12])
    rg = 0.5 * (G[:, 1] + G[:, 2])
    Ao, Ag = Po - ro[:, None], Pg - rg[:, None]
    dist = np.linalg.norm(Ao - Ag, axis=2) * 1000.0            # mm
    mpjpe = float(np.median(dist[ok]))
    pa = []
    for t in np.where(ok)[0]:
        pa.append(np.linalg.norm(procrustes(Ao[t], Ag[t]) - Ag[t], axis=1).mean() * 1000.0)
    pa = float(np.median(pa)) if pa else float("nan")
    dd = Ao - Ag                                               # (T,12,3) 根对齐后的分量差
    axis_med = [float(np.median(np.abs(dd[ok, :, k])) * 1000) for k in range(3)]
    axis_p90 = [float(np.percentile(np.abs(dd[ok, :, k]), 90) * 1000) for k in range(3)]
    per_joint = [float(np.median(dist[ok][:, j])) for j in range(12)]
    # 速度（腕、肘）：m/s
    vel = {}
    for nm, j in (("腕", 4), ("肘", 2)):
        so = np.linalg.norm(np.diff(Po[:, j], axis=0), axis=1) * fps
        sg = np.linalg.norm(np.diff(Pg[:, j], axis=0), axis=1) * fps
        m = ok[1:] & ok[:-1]
        if m.sum() > 5:
            vel[nm] = dict(gt_med=float(np.median(sg[m])), our_med=float(np.median(so[m])),
                           gt_peak=float(np.percentile(sg[m], 98)), our_peak=float(np.percentile(so[m], 98)),
                           ratio=float(np.percentile(so[m], 98) / max(np.percentile(sg[m], 98), 1e-6)),
                           fast_ratio=float(np.median(so[m][sg[m] >= np.percentile(sg[m], 80)]) /
                                            max(np.median(sg[m][sg[m] >= np.percentile(sg[m], 80)]), 1e-6)))
    # 发力链：躯干（髋中→肩中）/上臂/前臂 角速度峰的时刻差（ms）
    chain = {}
    for nm, (p_o, q_o, p_g, q_g) in (
            ("躯干", (ro, 0.5 * (O[:, 5] + O[:, 6]), rg, 0.5 * (G[:, 16] + G[:, 17]))),
            ("上臂", (O[:, 5], O[:, 7], G[:, 16], G[:, 18])),
            ("前臂", (O[:, 7], O[:, 9], G[:, 18], G[:, 20]))):
        ao, ag = ang_speed(p_o, q_o, fps), ang_speed(p_g, q_g, fps)
        po, pg = peaks(ao), peaks(ag)
        lags = []
        for t in pg:
            if len(po) == 0:
                break
            dt = (po[np.argmin(np.abs(po - t))] - t) * 1000.0 / fps
            if abs(dt) <= 200:
                lags.append(dt)
        chain[nm] = dict(n=len(lags), lag_med=float(np.median(lags)) if lags else None,
                         lag_abs=float(np.median(np.abs(lags))) if lags else None)
    # 物理合理性（我们这边）
    bones = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
    bl = np.array([np.linalg.norm(O[:, b] - O[:, a], axis=1) for a, b in bones])
    bone_std = float(np.median(bl.std(1)) * 1000)
    acc = np.linalg.norm(np.diff(O, n=2, axis=0), axis=2) * fps * fps
    jit = float(np.percentile(acc[ok[2:] & ok[1:-1] & ok[:-2]], 95))
    # 穿地：踝低于 GT 脚高的 2% 分位（用 GT 关节做地面参照）
    gz = float(np.percentile(np.minimum(G[:, 7, 2], G[:, 8, 2]), 2))
    below = int(((O[:, [15, 16], 2] - gz) < -0.01).sum())
    return dict(seq=os.path.basename(gt_path)[len("GT_"):-4], n=int(n), frames_ok=int(ok.sum()),
                fps=fps, mpjpe_mm=mpjpe, pa_mm=pa, axis_med_mm=axis_med, axis_p90_mm=axis_p90,
                per_joint_mm=dict(zip(NAMES, per_joint)), vel=vel, chain=chain,
                phys=dict(bone_std_mm=bone_std, acc_p95=round(jit, 2), below_floor=below), src=os.path.basename(our_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="放 *.npz（我们的结果）的目录")
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--who", default="P5")
    ap.add_argument("--pattern", default="*.npz")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, a.pattern))):
        nm = os.path.basename(p)
        if "__" in nm:
            seq = nm.split("__")[-1][:-4]
        else:
            base = nm[:-4]
            seq = base.split("_", 2)[2] if base.startswith("M2_") else base
        gtp = os.path.join(a.gt_dir, "GT_%s_%s.npz" % (a.who, seq))
        if not os.path.exists(gtp):
            continue
        try:
            r = eval_one(p, gtp)
        except Exception as e:
            print("ERR", nm, type(e).__name__, e)
            continue
        r["variant"] = nm.split("__")[0] if "__" in nm else "M2"
        rows.append(r)
        print("%-10s %-28s MPJPE %6.1f mm  PA %6.1f  轴(x,y,z) %5.1f/%5.1f/%5.1f  腕速峰比 %.2f" % (
            r["variant"], r["seq"][:28], r["mpjpe_mm"], r["pa_mm"], *r["axis_med_mm"],
            r["vel"].get("腕", {}).get("ratio", float("nan"))), flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("写", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
