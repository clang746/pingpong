#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 导出「2D 保真 3D 提升」训练包（纯数值，无任何图像/视频）。

上一版教训（已量化）：把整只手当「冻结模板 + 一个旋转」会让 2D 骨架相对
HaMeR 观测漂移 0.444 个手长，模型只约束了掌方向的 2D 余弦，没约束 21 点 xy。

这一版把 2D 观测设为**硬约束**：网络只预测每点深度 z，xy 直接取观测。
输入特征 = 观测 xy(42) + 观测 z(21) + 前臂方向(3) + 发力链条件(ω、链峰、
旋前旋后/腕屈伸力矩、检出掩码) ≈ 71 维；输出 (T,21) 的 z。

输出 _wb_040/train/hand_lift_pack.npz（object 数组，allow_pickle）：
  names, OBSXY (T,2,21,2), OBSZ (T,2,21), ZOBS (T,2,21),
  WRIST (T,2,3), FORE (T,2,3), FEAT (T,2,C), DET (T,2), LENS
只用已有 hand3d_rel / joints_cam / kp2d / settings 的 W 与 T，零额外输入。
"""
import glob
import json
import os

import numpy as np
from paths import DATA_ROOT

BASE = DATA_ROOT + "/_wb_040"
RAW = os.path.join(BASE, "hands_hamer_raw")
NPZ = os.path.join(BASE, "npz")
OUT = os.path.join(BASE, "train", "hand_lift_pack.npz")


def unit(V):
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)


def fill_nan(A):
    A = np.array(A, np.float32, copy=True)
    T = A.shape[0]
    flat = A.reshape(T, -1)
    idx = np.arange(T)
    for j in range(flat.shape[1]):
        v = flat[:, j]
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            v[~ok] = np.interp(idx[~ok], idx[ok], v[ok])
        elif ok.sum() == 1:
            v[~ok] = v[ok][0]
        else:
            v[:] = 0.0
    return np.nan_to_num(flat.reshape(A.shape), nan=0.0, posinf=0.0, neginf=0.0)


def main():
    names, OBSXY, OBSZ, WRIST, FORE, FEAT, DET, LENS = [], [], [], [], [], [], [], []
    for hp in sorted(glob.glob(os.path.join(RAW, "hand_H_hum40_*.npz"))):
        nm = os.path.basename(hp).replace(".npz", "")[5:]
        seg = nm.replace("H_hum40_", "")
        raw = dict(np.load(hp, allow_pickle=True))
        X = fill_nan(np.asarray(raw["hand3d_rel"], np.float64))
        det = np.asarray(raw["detected"], bool)
        d = np.load(os.path.join(NPZ, nm + ".npz"), allow_pickle=True)
        Xc = np.asarray(d["joints_cam"], np.float64)
        st = json.loads(str(d["settings"]))
        W = st.get("W", {})
        TS = (st.get("T") or {}).get("series", {})
        fps = float(d["fps"]) if "fps" in d.files else 30.0
        T = X.shape[0]

        om = np.asarray(W.get("omega2d", np.zeros(T)), np.float64)
        om = om / (float(np.nanmax(om)) + 1e-6)                    # 0..1
        chain = W.get("chain", {})
        peaks = np.array([chain.get(n, {}).get("t", 0.0) for n in ("躯干", "上臂", "前臂", "手")], float)
        tt = np.arange(T) / fps
        # 到四个链峰的最小时间距离（发力时序条件）
        tc = np.exp(-np.min(np.abs(tt[:, None] - peaks[None, :]), axis=1) * 2.0)
        side = "r" if W.get("dom_arm") == "右" else "l"
        ps = np.asarray(TS.get("pro_sup_%s_moment" % side, np.zeros(T)), np.float64)
        wf = np.asarray(TS.get("wrist_flex_%s_moment" % side, np.zeros(T)), np.float64)
        def pad(v):
            v = np.asarray(v, np.float64)
            return np.pad(v, (0, max(0, T - len(v))), mode="edge")[:T]
        ps, wf = pad(ps), pad(wf)
        ps = ps / (np.percentile(np.abs(ps), 90) + 1e-6)
        wf = wf / (np.percentile(np.abs(wf), 90) + 1e-6)

        obsxy, obsz, fore, feat = [], [], [], []
        for k in (0, 1):
            WR = 9 if k == 0 else 10
            EL = 7 if k == 0 else 8
            rel = X[:, k] - X[:, k, 0:1, :]                       # 腕原点
            xy = rel[:, :, :2].astype(np.float32)
            z = rel[:, :, 2].astype(np.float32)
            f = unit(Xc[:, WR, :] - Xc[:, EL, :]).astype(np.float32)
            extra = np.stack([om, tc, ps, wf, det[:, k].astype(float)], axis=1).astype(np.float32)
            ft = np.concatenate([xy.reshape(T, 42), z, f, extra], axis=1)   # 71 维
            obsxy.append(xy); obsz.append(z); fore.append(f); feat.append(ft)
        names.append(seg)
        OBSXY.append(np.stack(obsxy, axis=1))
        OBSZ.append(np.stack(obsz, axis=1))
        WRIST.append(np.stack([Xc[:, 9, :], Xc[:, 10, :]], axis=1).astype(np.float32))
        FORE.append(np.stack(fore, axis=1))
        FEAT.append(np.stack(feat, axis=1))
        DET.append(det.astype(np.float32))
        LENS.append(T)
        print("  %-20s T=%3d feat=%s" % (seg, T, FEAT[-1].shape))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, names=np.array(names),
                        OBSXY=np.array(OBSXY, dtype=object),
                        OBSZ=np.array(OBSZ, dtype=object),
                        WRIST=np.array(WRIST, dtype=object),
                        FORE=np.array(FORE, dtype=object),
                        FEAT=np.array(FEAT, dtype=object),
                        DET=np.array(DET, dtype=object),
                        LENS=np.array(LENS))
    print("训练包 ->", OUT)
    print("%d 段 / %d 帧 / %d 手帧；仅数值坐标，无图像" %
          (len(names), sum(LENS), sum(LENS) * 2))


if __name__ == "__main__":
    main()
