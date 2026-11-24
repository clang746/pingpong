#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 手部「刚体化」：指形冻结为段中位模板 + 实测朝向（平滑）。

依据（用户 2026-11-10 06:57：非握拍手别乱跳定性即可；握拍手默认不松开；
腕发力分析需要结构清楚而不是手指乱跳）：

- **生物力学惯例**：乒乓运动学论文（JSSM 2020 横拍 vs 直拍）在球拍上贴 3 个标记，
  把「手+拍」当一个刚体，腕角 = 前臂↔(手+拍) 的 Cardan 角——逐指追踪从来不是
  腕发力分析的需求（Sprigings 1994 网球、NTU 乒乓正手论文同理）。
- **手段**：每手取检出帧的**中位手形 T**（握拍手的中位=握拍姿，非握拍手=放松姿）；
  每帧朝向 = 实测掌方向（腕→中指根）**滑动平均（窗口 9）**，缺帧 smoothstep 补；
  T 绕腕最小旋转对齐到该朝向。骨长由此恒定——手指不会乱跳，
  腕的屈伸/偏转仍由朝向随时间的变化如实呈现（2D 部分真观测 + 深度前臂先验）。

运行前置：hands/ 里已是 HaMeR 版（hum40_hamer.py --attach 之后）。
备份：首次运行把原文件拷到 hands_hamer_raw/。
"""
import glob
import json
import os
import shutil

import numpy as np

import hum40_contact as C
import hum40_hand_attach as HA
from paths import DATA_ROOT

HANDS = DATA_ROOT + "/_wb_040\hands"
RAW = DATA_ROOT + "/_wb_040\hands_hamer_raw"
NPZ_DIR = DATA_ROOT + "/_wb_040\npz"
WIN = 9  # 朝向滑动平均窗口（帧）；30fps 下 ≈0.3s，够稳又不失真


def smoothstep(w):
    w = np.clip(np.asarray(w, np.float64), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def steady_one(hand_path, h_npz_path):
    hd = dict(np.load(hand_path, allow_pickle=True))
    hc = np.asarray(hd["hand3d_cam"], np.float64).copy()
    N = hc.shape[0]
    d = np.load(h_npz_path, allow_pickle=True)
    Xc = np.asarray(d["joints_cam"], np.float64)
    wrist_c = Xc[:, [C.L_WR, C.R_WR], :]               # (N,2,3) H 的腕（相机系）
    out = np.full_like(hc, np.nan)
    note = {"bone_jitter_mm": 0.0}
    for k in range(2):
        has = np.isfinite(hc[:, k]).all(axis=(1, 2))
        idx = np.where(has)[0]
        if len(idx) == 0:
            continue
        rels = hc[idx, k] - hc[idx, k, 0:1, :]         # 腕原点（米）
        T = np.median(rels, axis=0)                    # 段中位模板（冻结的指形）
        T_dir = T[9] / (np.linalg.norm(T[9]) + 1e-9)
        # 观测掌方向：有值帧的 腕→中指根 单位向量
        D = np.full((N, 3), np.nan)
        for n_i, t in enumerate(idx):
            D[t] = rels[n_i, 9] / (np.linalg.norm(rels[n_i, 9]) + 1e-9)
        # 缺帧 smoothstep 补（向量线性过渡后归一）
        miss = np.where(~has)[0]
        for t in miss:
            la = idx[idx < t]
            ra = idx[idx > t]
            if len(la) and len(ra):
                a, b = la[-1], ra[0]
                wgt = smoothstep((t - a) / float(b - a))
                D[t] = (1 - wgt) * D[a] + wgt * D[b]
            elif len(la):
                D[t] = D[la[-1]]
            elif len(ra):
                D[t] = D[ra[0]]
            else:
                continue
        # 滑动平均（窗口 WIN，半窗边界），向量平均后归一
        half = WIN // 2
        Ds = D.copy()
        for t in range(N):
            lo, hi = max(0, t - half), min(N, t + half + 1)
            seg = D[lo:hi]
            m = np.isfinite(seg).all(axis=1)
            if m.any():
                v = seg[m].mean(axis=0)
                nv = np.linalg.norm(v)
                if nv > 1e-9:
                    Ds[t] = v / nv
        # 每帧：T 绕腕最小旋转对齐到 Ds[t]，再锚到 H 腕
        for t in range(N):
            if not np.isfinite(Ds[t]).all():
                continue
            Rm = HA._rot_between(T_dir, Ds[t])
            out[t, k] = wrist_c[t, k] + T @ Rm.T
        # 冻结核验：骨长（腕→中指尖）跨帧变化
        bl = np.linalg.norm(out[idx, k, 12] - out[idx, k, 0], axis=1)
        note["bone_jitter_mm"] = max(note["bone_jitter_mm"],
                                     float((bl.max() - bl.min()) * 1000))
    hd["hand3d_cam"] = out.astype(np.float32)
    try:
        oi = json.loads(str(hd["attach_info"]))
        oi["steady"] = ("指形冻结=段中位模板(握拍手=握姿,非握拍手=放松姿)；"
                        "朝向=实测掌方向滑动平均(窗口9帧)+缺帧smoothstep；"
                        "骨长恒定——生物力学惯例：手+拍当一个刚体量腕角，逐指不参与腕发力")
        hd["attach_info"] = np.str_(json.dumps(oi, ensure_ascii=False))
    except Exception:
        pass
    np.savez_compressed(hand_path, **hd)
    return note


def main():
    files = sorted(glob.glob(os.path.join(HANDS, "hand_H_*.npz")))
    print("共 %d 段" % len(files))
    os.makedirs(RAW, exist_ok=True)
    for hp in files:
        base = os.path.basename(hp).replace(".npz", "")
        name = base[5:] if base.startswith("hand_") else base   # hand_H_... → H_...
        bak = os.path.join(RAW, os.path.basename(hp))
        if not os.path.exists(bak):
            shutil.copy2(hp, bak)
        h_npz = os.path.join(NPZ_DIR, name + ".npz")
        note = steady_one(hp, h_npz)
        print("  %-28s 冻结后骨长抖动 %.3f mm" % (name, note["bone_jitter_mm"]))
    print("完成；原始 HaMeR 版备份在 %s" % RAW)


if __name__ == "__main__":
    main()
