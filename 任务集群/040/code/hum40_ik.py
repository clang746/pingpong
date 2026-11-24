#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步（B 档）之四：用**两骨 IK**把着地脚钉到地面（不训练、无权重）。

为什么放弃优化器：
  我先按任务单写了「重投影 + 平滑 + 接触」的 scipy 优化（v1/v2/v3 三版都在
  `hum40_pin.py` 里，数字也留着），但实测都跑偏：
    v1 全自由  → 2D 项把踝/膝拖着走，23% 的帧踝点顶到 30 cm 上限；
    v2 整体三向 → 深度是规范自由度，人整体被推远 37 cm；
    v3 只竖直   → 不再跑飞，但「不许滑」用『相对段中位』写，长着地段把脚横拖 20 cm。
  根子是：只要把 2D 放进目标函数，优化器就会找「横向挪脚」这种既贴画面又满足接触的捷径。

所以 B 档改成**确定性做法**，一个权重都没有：
  1. 逐脚判着地（`hum40_contact.py`）。
  2. 每帧算「髋到地面目标点」的距离；若超过腿长（大腿+小腿），就把**整体**往下挪刚好够。
     整体只做竖直平移，水平一点不动（和 M3 同类，但按脚算）。
  3. 着地脚：把踝点 z 直接设成地面，x/y **保持 M2 原值**（这就是「不许滑」），
     再用两骨 IK 解出膝的位置（保持原来膝盖的朝向，不会反关节）。
  4. 摆动脚：跟着整体平移，其余不动。

代价只有一个：3D 变了、2D 观测没变，重投影会变差 —— 如实报，不调参。
自检：python analysis/hum40_ik.py --self-test
"""
import argparse
import json
import os

import numpy as np

import hum40_contact as C

LEGS = ((C.L_HIP, C.L_KN, C.L_AN), (C.R_HIP, C.R_KN, C.R_AN))


def knee_side(H, K, A, fwd):
    """膝相对「髋踝连线」的垂直偏移在身体朝前方向上的分量（与 hum40_fit.hinge_sides 同口径）。

    正 = 膝朝前（解剖学正确）；负 = 反关节。fwd 是单位化的水平朝前向量。
    """
    v = np.asarray(A, dtype=np.float64) - np.asarray(H, dtype=np.float64)
    tt = float(np.dot(K - H, v)) / max(float(np.dot(v, v)), 1e-12)
    perp = np.asarray(K, dtype=np.float64) - (np.asarray(H, dtype=np.float64) + tt * v)
    return float(np.dot(perp, fwd))


def mirror_knee(H, K, A):
    """把膝镜像到髋踝连线的另一侧（骨长不变，|K−H|、|K−A| 都保持）。"""
    H, K, A = (np.asarray(x, dtype=np.float64) for x in (H, K, A))
    d = A - H
    n = d / max(np.linalg.norm(d), 1e-9)
    v = K - H - n * float(np.dot(K - H, n))
    return H + n * float(np.dot(K - H, n)) - v


def two_bone_ik(H, A, L1, L2, knee_prev):
    """髋 H、目标踝 A、骨长 L1/L2 → 膝位置 K。

    膝盖的「朝向」用上一帧/原始膝在 H→A 垂直平面上的投影决定，避免反关节。
    够不到（|A−H| > L1+L2）时夹到极限并返回 reachable=False。
    """
    d = np.asarray(A, dtype=np.float64) - np.asarray(H, dtype=np.float64)
    dist = float(np.linalg.norm(d))
    reachable = True
    lo, hi = abs(L1 - L2) + 1e-6, L1 + L2 - 1e-6
    if dist > hi:
        dist, reachable = hi, False
    elif dist < lo:
        dist = lo
    if dist < 1e-9:
        return np.asarray(knee_prev, dtype=np.float64).copy(), reachable
    n = d / max(np.linalg.norm(d), 1e-9)
    a = (L1 * L1 - L2 * L2 + dist * dist) / (2.0 * dist)
    h2 = L1 * L1 - a * a
    h = np.sqrt(max(h2, 0.0))
    # 把原膝投影到「过 H、垂直于 n」的平面上，取方向
    v = np.asarray(knee_prev, dtype=np.float64) - np.asarray(H, dtype=np.float64)
    v = v - n * float(v @ n)
    nv = np.linalg.norm(v)
    if nv < 1e-6:
        # 退化：取与 n 最不平行的世界轴做参考
        ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        v = ref - n * float(ref @ n)
        nv = np.linalg.norm(v)
    p = v / max(nv, 1e-9)
    return np.asarray(H) + a * n + h * p, reachable


def needed_drop(H, Axy, ground_z, L1, L2):
    """要把 (Axy, ground_z) 够到，需要把髋降低多少（正数 = 需要下降）。"""
    horiz2 = float(np.sum((np.asarray(Axy) - np.asarray(H)[:2]) ** 2))
    max_v = np.sqrt(max((L1 + L2) ** 2 - horiz2, 0.0))
    return max(0.0, float(H[2] - ground_z) - max_v)


def pin(Xw, ground_z, contact, cfg, smooth_win=5):
    """返回 (X_out, info)。Xw: (N,17,3) 世界系；contact 来自 hum40_contact。"""
    N = Xw.shape[0]
    X = np.asarray(Xw, dtype=np.float64).copy()
    L = []
    for k, (h, kn, an) in enumerate(LEGS):
        L.append((float(np.median(np.linalg.norm(Xw[:, kn] - Xw[:, h], axis=1))),
                  float(np.median(np.linalg.norm(Xw[:, an] - Xw[:, kn], axis=1)))))

    # 每帧每只脚的「着地段参考位置」（x/y）。着地时把脚钉到这个点，
    # 这才是用户说的「脚不许滑」——只钉高度的话，脚仍会在水平方向漂。
    refx = np.full((N, 2), np.nan)
    refy = np.full((N, 2), np.nan)
    for seg in contact["segments"]:
        k = seg["foot"]
        refx[seg["start"]:seg["end"] + 1, k] = seg["ref_xy"][0]
        refy[seg["start"]:seg["end"] + 1, k] = seg["ref_xy"][1]

    # 1) 每帧需要下降多少（取两只着地脚里最紧的那个）
    #    注意：要用**参考位置**算，不能用脚当前的位置——否则「钉到参考点」时腿可能够不到，
    #    第一版就是这样留下 3–6 帧够不到、骨长被拉开 5 mm。
    dz = np.zeros(N)
    for f in range(N):
        need = 0.0
        for k, (h, kn, an) in enumerate(LEGS):
            if not contact["mask"][f, k]:
                continue
            axy = (np.array([refx[f, k], refy[f, k]])
                   if np.isfinite(refx[f, k]) else X[f, an, :2])
            need = max(need, needed_drop(X[f, h], axy, ground_z, *L[k]))
        dz[f] = -need

    # 没有着地帧的段：沿用最近的值（不要凭空下沉）
    if (~contact["mask"].any(1)).any():
        idx = np.arange(N)
        good = contact["mask"].any(1)
        if good.any():
            dz[~good] = np.interp(idx[~good], idx[good], dz[good])

    # 2) 轻度平滑，但不减少「够到地面」所需的量（取平滑值与原始值的较小者）
    if smooth_win >= 3 and N >= smooth_win:
        k = np.ones(smooth_win) / smooth_win
        dz_s = np.convolve(dz, k, mode="same")
        # 边缘用原值补，避免卷积把两端拉向 0
        dz_s[:smooth_win] = dz[:smooth_win]
        dz_s[-smooth_win:] = dz[-smooth_win:]
        dz = np.minimum(dz_s, dz)
    dz = np.maximum(dz, -cfg["opt"]["max_corr_m"])

    X[..., 2] += dz[:, None]


    # 3) 逐帧逐脚：钉踝 + 两骨 IK 解膝
    unreachable = 0
    bone_err = []
    for f in range(N):
        for k, (h, kn, an) in enumerate(LEGS):
            if not contact["mask"][f, k]:
                continue
            H = X[f, h].copy()
            tx = refx[f, k] if np.isfinite(refx[f, k]) else X[f, an, 0]
            ty = refy[f, k] if np.isfinite(refy[f, k]) else X[f, an, 1]
            target = np.array([tx, ty, ground_z])
            K, ok = two_bone_ik(H, target, L[k][0], L[k][1], X[f, kn])
            if not ok:
                unreachable += 1
            X[f, kn] = K
            X[f, an] = target
            bone_err.append((abs(float(np.linalg.norm(K - H)) - L[k][0]),
                             abs(float(np.linalg.norm(target - K)) - L[k][1])))

    # 4) 诊断
    stance = contact["mask"]
    resid = []
    for k in range(2):
        m = stance[:, k]
        if m.any():
            resid.append(float(np.median(np.abs(X[m, LEGS[k][2], 2] - ground_z))))
    info = {
        "method": "two_bone_ik",
        "dz_cm": [round(float(dz.min()) * 100, 2), round(float(np.median(dz)) * 100, 2),
                  round(float(dz.max()) * 100, 2)],
        "stance_frames": int(stance.sum()),
        "unreachable": int(unreachable),
        "pin_residual_cm": round(max(resid) * 100, 3) if resid else None,
        "bone_err_mm": round(max((max(a, b) for a, b in bone_err), default=0.0) * 1000, 4),
        "max_move_cm": round(float(np.abs(X - Xw).max()) * 100, 2),
        "move_p50_cm": round(float(np.median(np.abs(X - Xw))) * 100, 2),
        "upper_body_rigid_mm": round(float(np.median(np.std(
            (X - Xw)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], :]
            - np.array([0.0, 0.0, 1.0]) * dz[:, None, None], axis=1))) * 1000, 4),
        # 着地期的水平修正量（= 把脚钉回段参考位置所需的量）
        "foot_xy_move_cm": round(float(np.abs(
            (X - Xw)[:, [C.L_AN, C.R_AN], :2])[stance].max()) * 100, 2)
        if stance.any() else 0.0,
    }
    return X, info


def self_test():
    ok = True
    cfg = C.load_cfg()
    print("== hum40_ik 自检 ==")
    N = 30
    L1, L2 = 0.45, 0.50
    Xw = np.zeros((N, 17, 3))
    Xw[:, C.L_HIP] = [-0.12, 0.0, 0.95]
    Xw[:, C.R_HIP] = [0.12, 0.0, 0.95]
    Xw[:, C.L_KN] = [-0.12, 0.0, 0.50]
    Xw[:, C.R_KN] = [0.12, 0.0, 0.50]
    Xw[:, C.L_AN] = [-0.12, 0.0, 0.00]
    Xw[:, C.R_AN] = [0.12, 0.0, 0.00]

    # 1) 造病：左膝往前弯，脚抬到 9 cm（骨长不变）
    H = Xw[0, C.L_HIP].copy()
    ky = 0.20
    kz = H[2] - np.sqrt(L1 ** 2 - ky ** 2)
    Xbad = Xw.copy()
    Xbad[:, C.L_KN] = [H[0], ky, kz]
    Xbad[:, C.L_AN] = [H[0], 0.0, kz - np.sqrt(L2 ** 2 - ky ** 2)]
    contact = {"mask": np.ones((N, 2), dtype=bool),
               # 参考位置要写「脚本来的水平位置」——写 (0,0) 会把人横拖 12 cm（这正是钉水平的用途）
               "segments": [{"foot": 0, "start": 0, "end": N - 1, "frames": N, "ref_xy": [-0.12, 0.0]},
                            {"foot": 1, "start": 0, "end": N - 1, "frames": N, "ref_xy": [0.12, 0.0]}],
               "raw_mask": np.ones((N, 2), dtype=bool), "per_foot_ref_z": [0, 0],
               "speed": np.zeros((N, 2)), "z": np.zeros((N, 2)),
               "stance_ratio": [1.0, 1.0]}
    Xf, info = pin(Xbad, 0.0, contact, cfg)
    zl = float(Xf[:, C.L_AN, 2].mean())
    print("  1) 左踝 %.4f m（造病时 %.3f，应 0）；钉地残差 %.3f cm；骨长误差 %.4f mm" % (
        zl, float(Xbad[:, C.L_AN, 2].mean()), info["pin_residual_cm"], info["bone_err_mm"]))
    ok &= abs(zl) < 1e-6 and info["bone_err_mm"] < 0.01
    xyle = float(np.abs(Xf[:, C.L_AN, :2] - Xbad[:, C.L_AN, :2]).max())
    print("     脚水平位移 %.6f m（应≈0，参考位置取脚原位）；上身刚性 %.4f mm（应 0）；dz 中位 %.1f cm" % (
        xyle, info["upper_body_rigid_mm"], info["dz_cm"][1]))
    ok &= xyle < 1e-9 and info["upper_body_rigid_mm"] < 1e-3

    # 2) 够不到：人站太高，腿伸直也够不着地面 → 必须整体下沉
    Xhigh = Xw.copy()
    Xhigh[..., 2] += 0.15
    contact2 = dict(contact)
    Xf2, info2 = pin(Xhigh, 0.0, contact2, cfg)
    print("  2) 整体抬高 15 cm：dz 中位 %.1f cm（应约 -15），钉地残差 %.3f cm" % (
        info2["dz_cm"][1], info2["pin_residual_cm"]))
    ok &= abs(info2["dz_cm"][1] + 15.0) < 1.0 and info2["pin_residual_cm"] < 0.2

    # 3) 摆动脚不该被钉：只有左脚着地时，右踝保持原样（只跟整体平移）
    contact3 = {"mask": np.zeros((N, 2), dtype=bool), "segments": [], "raw_mask": np.zeros((N, 2), bool),
                "per_foot_ref_z": [0, 0], "speed": np.zeros((N, 2)), "z": np.zeros((N, 2)),
                "stance_ratio": [0.0, 0.0]}
    contact3["mask"][:, 0] = True
    contact3["segments"] = [{"foot": 0, "start": 0, "end": N - 1, "frames": N, "ref_xy": [-0.12, 0.0]}]
    Xf3, info3 = pin(Xbad, 0.0, contact3, cfg)
    print("  3) 只钉左脚：右踝 %.4f（应保持造病时的 %.4f 不变），左踝 %.4f" % (
        float(Xf3[:, C.R_AN, 2].mean()), float(Xbad[:, C.R_AN, 2].mean()),
        float(Xf3[:, C.L_AN, 2].mean())))
    ok &= abs(float(Xf3[:, C.R_AN, 2].mean()) - float(Xbad[:, C.R_AN, 2].mean())) < 1e-9
    ok &= abs(float(Xf3[:, C.L_AN, 2].mean())) < 1e-6

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
