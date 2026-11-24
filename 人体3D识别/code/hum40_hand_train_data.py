#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 导出手部朝向精修训练包（**纯数值，不含任何图像/视频/学生影像**）。

零额外输入：只用项目已有的
  - hands_hamer_raw/hand_H_*.npz 的 hand3d_rel（HaMeR 原始 21 点，腕原点）
  - npz/H_hum40_*.npz 的 joints_cam（骨架腕/肘 → 前臂方向）、detected 掩码、settings.focal
  - 从原始观测算出的段中位指形模板 T（与 hum40_hand_steady.py 同一口径）

输出 <DATA_ROOT>/_wb_040\\train\\hand_train_pack.npz（object 数组，allow_pickle 读）：
  names  (S,)        段名
  X      (S,) of (T,2,21,3)  原始观测 21 点相对腕坐标
  TPL    (S,) of (2,21,3)    每手段中位冻结指形模板
  WRIST  (S,) of (T,2,3)     骨架腕（相机系，最终锚点）
  FORE   (S,) of (T,2,3)     前臂单位方向（相机系）
  FOCAL  (S,)        焦距（备用）
  DET    (S,) of (T,2)       检出掩码（推测帧可降权）

隐私红线：只上传坐标数值，不传裁剪图、不传原视频。
"""
import glob
import json
import os

import numpy as np

import hum40_contact as C
from paths import DATA_ROOT

BASE = DATA_ROOT + "/_wb_040"
RAW = os.path.join(BASE, "hands_hamer_raw")
NPZ = os.path.join(BASE, "npz")
OUT = os.path.join(BASE, "train", "hand_train_pack.npz")


def unit(V):
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)


def main():
    files = sorted(glob.glob(os.path.join(RAW, "hand_H_*.npz")))
    names, X, TPL, WRIST, FORE, FOCAL, DET = [], [], [], [], [], [], []
    for hp in files:
        nm = os.path.basename(hp).replace(".npz", "")[5:]      # hand_H_... → H_...
        seg = nm.replace("H_hum40_", "")
        raw = dict(np.load(hp, allow_pickle=True))
        rel = np.asarray(raw["hand3d_rel"], np.float64)
        det = np.asarray(raw["detected"], bool)
        d = np.load(os.path.join(NPZ, nm + ".npz"), allow_pickle=True)
        Xc = np.asarray(d["joints_cam"], np.float64)
        st = json.loads(str(d["settings"]))
        N = rel.shape[0]

        tpl = np.zeros((2, 21, 3), np.float64)
        wrist = np.zeros((N, 2, 3), np.float64)
        fore = np.zeros((N, 2, 3), np.float64)
        for k in range(2):
            WR = C.L_WR if k == 0 else C.R_WR
            EL = C.L_EL if k == 0 else C.R_EL
            idx = np.where(det[:, k] & np.isfinite(rel[:, k]).all(axis=(1, 2)))[0]
            tpl[k] = np.median(rel[idx, k] - rel[idx, k, 0:1, :], axis=0)
            wrist[:, k] = Xc[:, WR, :]
            fore[:, k] = unit(Xc[:, WR, :] - Xc[:, EL, :])

        names.append(seg)
        X.append(rel.astype(np.float32))
        TPL.append(tpl.astype(np.float32))
        WRIST.append(wrist.astype(np.float32))
        FORE.append(fore.astype(np.float32))
        FOCAL.append(float(st.get("focal") or 0.0))
        DET.append(det.astype(np.float32))
        print("  %-20s 帧 %3d  模板指长 %.3fm" %
              (seg, N, np.linalg.norm(tpl[0, 12])))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(
        OUT,
        names=np.array(names),
        X=np.array(X, dtype=object), TPL=np.array(TPL, dtype=object),
        WRIST=np.array(WRIST, dtype=object), FORE=np.array(FORE, dtype=object),
        FOCAL=np.array(FOCAL, np.float32), DET=np.array(DET, dtype=object))
    total = sum(x.shape[0] for x in X)
    print("训练包 ->", OUT)
    print("%d 段 / %d 帧 / %d 手帧样本；仅数值坐标，无图像" % (len(X), total, total * 2))


if __name__ == "__main__":
    main()
