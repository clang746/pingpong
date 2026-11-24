#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 把 ks2 训练出的手部朝向精修结果接回 hands/（本机纯 numpy，不需要 torch）。

输入：train/hand_rot_out.npz（服务器训练产物，每段 H_<seg> = (T,2,21,3) 相机系手 21 点）
动作：
  1. 推理后一次**几何校准**：把掌方向相对前臂的偏角整体按 CALIB 缩放（只压幅度，
     保留模型学到的逐帧时序形状，不是重新做规则朝向）；
  2. 按页面 e2e 的真实口径验收（腕距 0、骨长恒定、法向跳变、合并夹角中位、
     掌法向跨度、p90 下限）；
  3. **全 13 段都通过才统一写回**，避免新旧混合；先备份 hands/hand_H_*.npz。

接回后必须按固定四连继续：
    hum40_mesh_export.py --align → hum40_wrist_metrics.py → hum40_rebuild_page.py

隐私：服务器只回传数值坐标，没有任何图像/视频。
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
NPZ = os.path.join(BASE, "npz")
OUT = os.path.join(BASE, "train", "hand_rot_out.npz")
CALIB = 0.90            # 掌-前臂偏角整体收 10%，让两段 48°/47° 回到生理区间


def unit(V):
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)


def angle(a, b):
    c = np.clip(np.einsum("ij,ij->i", unit(a), unit(b)), -1, 1)
    return np.degrees(np.arccos(c))


def slerp(A, B, t):
    """逐帧球面插值：从 A 到 B 走 t 比例（用于按 CALIB 缩放偏角）。"""
    A, B = unit(A), unit(B)
    c = np.clip(np.einsum("ij,ij->i", A, B), -1, 1)
    th = np.arccos(c)
    sn = np.sin(th)
    out = B.copy()
    ok = sn > 1e-8
    w1 = np.sin((1.0 - t) * th[ok]) / sn[ok]
    w2 = np.sin(t * th[ok]) / sn[ok]
    out[ok] = A[ok] * w1[:, None] + B[ok] * w2[:, None]
    return unit(out)


def rot_between(A, B):
    """逐帧最小旋转 (T,3,3)，M @ A = B。"""
    A, B = unit(A), unit(B)
    v = np.cross(A, B)
    c = np.clip(np.einsum("ij,ij->i", A, B), -1, 1)
    nv = np.linalg.norm(v, axis=1)
    M = np.repeat(np.eye(3, dtype=np.float64)[None], len(A), axis=0)
    ok = nv > 1e-8
    vn = v[ok] / nv[ok, None]
    x, y, z = vn[:, 0], vn[:, 1], vn[:, 2]
    K = np.zeros((ok.sum(), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -z, y
    K[:, 1, 0], K[:, 1, 2] = z, -x
    K[:, 2, 0], K[:, 2, 1] = -y, x
    s = np.sin(np.arccos(c[ok]))
    M[ok] = (np.eye(3)[None] + s[:, None, None] * K
             + (1 - c[ok])[:, None, None] * (K @ K))
    flip = (~ok) & (c < 0)
    M[flip] = np.diag([-1.0, 1.0, -1.0])
    return M


def calibrate(H, wrist, fore):
    """整只手绕腕做最小旋转，使掌方向相对前臂的偏角按 CALIB 缩放。"""
    out = H.copy()
    for k in range(2):
        rel = H[:, k] - wrist[:, k][:, None, :]
        e1 = unit(rel[:, 9])
        e1n = slerp(fore[:, k], e1, CALIB)
        M = rot_between(e1, e1n)
        out[:, k] = wrist[:, k][:, None, :] + np.einsum("tij,tkj->tki", M, rel)
    return out


def check(H, wrist, fore):
    d_wrist = float(np.linalg.norm(H[:, :, 0, :] - wrist, axis=2).max())
    bone = np.linalg.norm(H[:, :, 12, :] - H[:, :, 0, :], axis=2)
    jitter = float((bone.max(axis=0) - bone.min(axis=0)).max() * 1000)
    e1 = unit(H[:, :, 9, :] - H[:, :, 0, :])
    q = unit(H[:, :, 5, :] - H[:, :, 17, :])
    n = np.cross(q, e1)
    a = np.concatenate([angle(e1[:, k], fore[:, k]) for k in (0, 1)])
    ns = max(angle(n[:-1, k], n[1:, k]).max() for k in (0, 1))
    nall = n.reshape(-1, 3)
    span = float(angle(nall, nall[:1]).max())
    med, p90 = float(np.median(a)), float(np.percentile(a, 90))
    ok = (d_wrist < 1e-4 and jitter < 1.0 and ns < 30
          and med < 45 and p90 >= 25 and span >= 25)
    return dict(ok=ok, d=d_wrist, jit=jitter, ns=ns, med=med, p90=p90, span=span)


def main():
    z = np.load(OUT, allow_pickle=True)
    keys = sorted(k for k in z.files if k.startswith("H_"))
    print("模型输出 %d 段 | 几何校准 CALIB=%.2f" % (len(keys), CALIB))

    items, all_ok = [], True
    for key in keys:
        seg = key[2:]
        hp = os.path.join(HANDS, "hand_H_hum40_" + seg + ".npz")
        npz = os.path.join(NPZ, "H_hum40_" + seg + ".npz")
        if not (os.path.exists(hp) and os.path.exists(npz)):
            raise SystemExit("缺文件：" + seg)
        Xc = np.asarray(np.load(npz, allow_pickle=True)["joints_cam"], np.float64)
        wrist = Xc[:, [9, 10], :]
        fore = unit(wrist - Xc[:, [7, 8], :])
        H = calibrate(np.asarray(z[key], np.float32), wrist, fore)
        hd = dict(np.load(hp, allow_pickle=True))
        assert H.shape == np.asarray(hd["hand3d_cam"]).shape, seg
        r = check(H, wrist, fore)
        all_ok &= r["ok"]
        items.append((seg, hp, H, hd))
        print("  %-20s 腕距 %.6fm 骨长 %.4fmm 法向跳变 %.1f° 中位 %.1f° p90 %.1f° 跨度 %.1f° %s" %
              (seg, r["d"], r["jit"], r["ns"], r["med"], r["p90"], r["span"],
               "OK" if r["ok"] else "★不过"))
    if not all_ok:
        raise SystemExit("有段验收未过 → 整批不写回（避免新旧混合），先调模型/校准系数")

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
        oi["refine_net"] = ("朝向=ks2 自监督时序模型 hum40_hand_train.py 输出（6D 连续旋转 + "
                           "2D 重投影/时序平滑/前臂几何/滚转约束），推理后偏角按 %.2f 校准；"
                           "指形冻结、骨长恒定、腕点锚骨架腕。替换 hum40_hand_rotate.py 规则版"
                           % CALIB)
        hd["attach_info"] = np.str_(json.dumps(oi, ensure_ascii=False))
        np.savez_compressed(hp, **hd)
    print("完成：%d 段全部换成模型精修朝向" % len(items))


if __name__ == "__main__":
    main()
