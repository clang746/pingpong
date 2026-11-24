#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 把 ks2 的「2D 保真 3D 提升」结果接回 hands/（本机纯 numpy）。

输入 train/hand_lift_out.npz（每段 H_<seg> = (T,2,21,3) 相机系手 21 点）。
与上一版不同：xy 直接来自 HaMeR 观测（网络只改 z），所以 2D 偏差应≈0；
指形逐帧保留，骨长不再硬冻结（用 5mm 软上限防乱跳）。

全 13 段都通过才统一写回；先备份。接回后按固定链路：
    hum40_mesh_export.py --align → hum40_wrist_metrics.py → hum40_rebuild_page.py
"""
import glob
import json
import os
import shutil
import time

import numpy as np
from paths import DATA_ROOT

BASE = DATA_ROOT + "/_wb_040"
HANDS = os.path.join(BASE, "hands")
RAW = os.path.join(BASE, "hands_hamer_raw")
NPZ = os.path.join(BASE, "npz")
OUT = os.path.join(BASE, "train", "hand_lift_out.npz")


def unit(V):
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)


def angle(a, b):
    c = np.clip(np.einsum("ij,ij->i", unit(a), unit(b)), -1, 1)
    return np.degrees(np.arccos(c))


def check(H, wrist, fore, obsxy, obsz):
    rel = H - wrist[:, None, :]
    # 2D 保真：输出 xy 与观测 xy 的偏差（归一化到手长）
    L = np.linalg.norm(rel[:, 12], axis=1) + 1e-9
    d2 = np.linalg.norm(rel[..., :2] - obsxy, axis=2) / L[:, None]
    two_d = float(np.median(d2))
    dz = float(np.median(np.abs(rel[..., 2] - obsz)))
    d_wrist = float(np.linalg.norm(H[:, :, 0, :] - wrist, axis=2).max())
    bone = np.linalg.norm(H[:, :, 12, :] - H[:, :, 0, :], axis=2)
    jitter = float((bone.max(axis=0) - bone.min(axis=0)).max() * 1000)   # mm
    e1 = unit(rel[:, :, 9])
    q = unit(rel[:, :, 5] - rel[:, :, 17])
    n = np.cross(q, e1)
    a = np.concatenate([angle(e1[:, k], fore[:, k]) for k in (0, 1)])
    ns = max(angle(n[:-1, k], n[1:, k]).max() for k in (0, 1))
    nall = n.reshape(-1, 3)
    span = float(angle(nall, nall[:1]).max())
    chi = np.sign(np.linalg.det(np.stack(
        [rel[:, :, 5], rel[:, :, 17], rel[:, :, 4]], axis=-2)))
    chip = float(max(np.mean(chi[:, k] != np.sign(np.median(chi[:, k]))) for k in (0, 1)))
    med, p90 = float(np.median(a)), float(np.percentile(a, 90))
    ok = (two_d < 0.02 and d_wrist < 1e-4 and jitter < 5.0 and ns < 30
          and med < 45 and p90 >= 25 and span >= 25 and chip < 0.10)
    return dict(ok=ok, d2=two_d, dz=dz, d=d_wrist, jit=jitter, ns=ns,
                med=med, p90=p90, span=span, chi=chip)


def main():
    z = np.load(OUT, allow_pickle=True)
    keys = sorted(k for k in z.files if k.startswith("H_"))
    print("lifting 输出 %d 段" % len(keys))
    items, all_ok = [], True
    for key in keys:
        seg = key[2:]
        hp = os.path.join(HANDS, "hand_H_hum40_" + seg + ".npz")
        rp = os.path.join(RAW, "hand_H_hum40_" + seg + ".npz")
        npz = os.path.join(NPZ, "H_hum40_" + seg + ".npz")
        H = np.asarray(z[key], np.float32)
        hd = dict(np.load(hp, allow_pickle=True))
        assert H.shape == np.asarray(hd["hand3d_cam"]).shape, seg
        raw = np.load(rp, allow_pickle=True)
        R = np.asarray(raw["hand3d_rel"], np.float64)
        R = R - R[:, :, 0:1, :]
        obsxy = np.nan_to_num(R[..., :2], nan=0.0).astype(np.float32)
        obsz = np.nan_to_num(R[..., 2], nan=0.0).astype(np.float32)
        Xc = np.asarray(np.load(npz, allow_pickle=True)["joints_cam"], np.float64)
        wrist = Xc[:, [9, 10], :]
        fore = unit(wrist - Xc[:, [7, 8], :])
        r = check(H, wrist, fore, obsxy, obsz)
        all_ok &= r["ok"]
        items.append((seg, hp, H, hd))
        print("  %-20s 2D偏差 %.4f 深度改动 %.3f 骨长 %.2fmm 法向跳变 %.1f° 中位 %.1f° p90 %.1f° 跨度 %.1f° χ翻转 %.2f %s" %
              (seg, r["d2"], r["dz"], r["jit"], r["ns"], r["med"], r["p90"],
               r["span"], r["chi"], "OK" if r["ok"] else "★不过"))
    if not all_ok:
        raise SystemExit("有段验收未过 → 整批不写回（避免新旧混合）")

    bak = os.path.join(HANDS, "hand_bak_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(bak, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(HANDS, "hand_H_hum40_*.npz"))):
        shutil.copy2(f, os.path.join(bak, os.path.basename(f)))
    print("备份 ->", bak)
    for seg, hp, H, hd in items:
        hd["hand3d_cam"] = H
        try:
            oi = json.loads(str(hd["attach_info"]))
        except Exception:
            oi = {}
        oi["lift_net"] = ("2D 观测硬保真 + ks2 时序网络只预测深度 z（发力链/力矩作条件，"
                          "加速度按 ω 自适应、骨长/手性/前臂几何自监督）；指形逐帧保留、"
                          "腕点锚骨架腕。替换 6D 旋转冻结模板版")
        hd["attach_info"] = np.str_(json.dumps(oi, ensure_ascii=False))
        np.savez_compressed(hp, **hd)
    print("完成：%d 段全部换成 2D 保真 lifting 结果" % len(items))


if __name__ == "__main__":
    main()
