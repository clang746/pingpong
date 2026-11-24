# -*- coding: utf-8 -*-
"""hum45 · 暴力特征枚举 + 特征筛选（用户 11-13 提的方法）。

思路（用户原话要点）：
  把「手面上所有夹角、腕的旋转角、这些量与小臂/大臂的数值关系、以及这些关系的
  变化趋势」全部列出来 → 特征数暴增 → 做特征分析，筛出能区分场次的量，
  并看哪些量在筛选过程中权重逐步掉下去。

本脚本实现这条流水线，但加两条**不依赖握法标签**的筛子（关键）：
  A. 同人一致性：握法是「人」的属性，同一个人两段应该像（手指弯曲角在这条上是 0.93≈没有信息）
  B. 换裁剪稳定性：换个裁剪框就变 20–30° 的量不可能是握法特征
  （「能区分场次」单独统计，用来证明它是个陷阱：6 个人 6 个机位，谁都能分开）

特征族（每段一个向量）：
  1. 21 点全部三点夹角角 C(21,3)=1330 → 中位 + 逐帧 std
  2. 20 根骨长两两比 190
  3. 20 根骨方向在「前臂系」下的三分量 60
  4. 腕三自由度（屈伸/桡尺偏/旋前旋后）中位/std/p10/p90/斜率 15
  5. 手-前臂-大臂几何 6 个角 × 5 统计 30
  6. 角速度/线速度 5 条 × 5 统计 25
合计约 3000+ 维。

用法：
  python analysis/hum45_feat_explode.py            # 全量
  python analysis/hum45_feat_explode.py --top 30
"""
import argparse
import glob
import itertools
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
TIGHT = os.path.join(DATA, "_wb_040", "h43_tight", "hamer")
RAW = os.path.join(DATA, "_wb_040", "_hamer_result")

BONES = [(0, 1), (1, 2), (2, 3), (3, 4),
         (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20)]
TRI = list(itertools.combinations(range(21), 3))
TRI_I = np.array([t[0] for t in TRI])
TRI_J = np.array([t[1] for t in TRI])
TRI_K = np.array([t[2] for t in TRI])


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def stats(x):
    """一条时间序列 → 5 个统计量（趋势类也算进来）。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return [np.nan] * 5
    t = np.arange(len(x), dtype=float)
    slope = float(np.polyfit(t, x, 1)[0]) if np.ptp(t) > 0 else 0.0
    return [float(np.median(x)), float(np.std(x)), float(np.percentile(x, 10)),
            float(np.percentile(x, 90)), slope]


def tri_angles(P):
    """P (T,21,3) → (T,1330) 每个三点组合在中间点处的夹角（度）。"""
    v1 = P[:, TRI_I, :] - P[:, TRI_J, :]
    v2 = P[:, TRI_K, :] - P[:, TRI_J, :]
    c = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def bone_lengths(P):
    return np.stack([np.linalg.norm(P[:, b] - P[:, a], axis=-1) for a, b in BONES], -1)


def arm_frame(fa, pn):
    """前臂系：e1=前臂轴、e2=掌面法向正交化、e3=叉积。"""
    e1 = unit(fa)
    e2 = pn - (pn * e1).sum(-1, keepdims=True) * e1
    e2 = unit(e2)
    e3 = np.cross(e1, e2)
    return e1, e2, e3


def features(name, joints, jc, angles=None, fps=30.0, R0=None):
    """joints (T,21,3) 手；jc (T,17,3) 人体；angles (T,3) 腕角 或 None。"""
    T = min(len(joints), len(jc))
    P = np.asarray(joints[:T], float)
    A = np.asarray(jc[:T], float)
    ok = np.isfinite(P).all(axis=(1, 2))
    if ok.sum() < 10:
        return {}
    P = P[ok]
    A = A[ok]
    f = {}

    # 1) 三点夹角
    ta = tri_angles(P)
    f.update({("tri_med", i): float(np.median(ta[:, i])) for i in range(len(TRI))})
    f.update({("tri_std", i): float(np.std(ta[:, i])) for i in range(len(TRI))})

    # 2) 骨长比
    bl = np.median(bone_lengths(P), 0)
    for i, j in itertools.combinations(range(len(BONES)), 2):
        f[("bone_ratio", i, j)] = float(bl[i] / max(bl[j], 1e-9))

    # 3) 骨方向在前臂系
    palm = [0, 5, 9, 13, 17]
    pn = unit(np.cross(P[:, 5] - P[:, 0], P[:, 17] - P[:, 0]))
    el = A[:, 8]
    wr = A[:, 10]
    fa = wr - el
    e1, e2, e3 = arm_frame(fa, pn)
    for bi, (a, b) in enumerate(BONES):
        d = unit(P[:, b] - P[:, a])
        f[("bonedir", bi, 0)] = float(np.median((d * e1).sum(-1)))
        f[("bonedir", bi, 1)] = float(np.median((d * e2).sum(-1)))
        f[("bonedir", bi, 2)] = float(np.median((d * e3).sum(-1)))

    # 4) 腕三自由度（有 angles 才算）
    if angles is not None:
        W = np.asarray(angles[:T], float)[ok]
        for k, nm in enumerate(("w_twist", "w_flex", "w_dev")):
            if np.isfinite(W[:, k]).any():
                for si, v in enumerate(stats(W[:, k])):
                    f[("wrist", nm, si)] = v

    # 5) 手-前臂-大臂几何
    hand = P[:, 9] - P[:, 0]
    ua = A[:, 8] - A[:, 6]                     # 肩6 → 肘8
    geo = {
        "elbow": np.degrees(np.arccos(np.clip((unit(A[:, 8] - A[:, 6]) *
                                               unit(A[:, 10] - A[:, 8])).sum(-1), -1, 1))),
        "hand_fa": np.degrees(np.arccos(np.clip((unit(hand) * unit(fa)).sum(-1), -1, 1))),
        "hand_ua": np.degrees(np.arccos(np.clip((unit(hand) * unit(ua)).sum(-1), -1, 1))),
        "palm_fa": np.degrees(np.arccos(np.clip((pn * unit(fa)).sum(-1), -1, 1))),
        "palm_ua": np.degrees(np.arccos(np.clip((pn * unit(ua)).sum(-1), -1, 1))),
        "fa_ua": np.degrees(np.arccos(np.clip((unit(fa) * unit(ua)).sum(-1), -1, 1))),
    }
    for k, v in geo.items():
        for si, s in enumerate(stats(v)):
            f[("geo", k, si)] = s

    # 6) 角速度 / 线速度
    vel = {
        "hand_speed": np.linalg.norm(np.diff(P[:, 9], axis=0), axis=1) * fps,
        "forearm_w": np.degrees(np.arccos(np.clip((unit(fa)[1:] * unit(fa)[:-1]).sum(-1), -1, 1))) * fps,
        "upperarm_w": np.degrees(np.arccos(np.clip((unit(ua)[1:] * unit(ua)[:-1]).sum(-1), -1, 1))) * fps,
        "palm_w": np.degrees(np.arccos(np.clip((pn[1:] * pn[:-1]).sum(-1), -1, 1))) * fps,
    }
    if angles is not None:
        W = np.asarray(angles[:T], float)[ok]
        for k, nm in enumerate(("w_twist", "w_flex", "w_dev")):
            d = np.diff(W[:, k]) * fps
            vel[nm + "_vel"] = np.abs(d)
    for k, v in vel.items():
        for si, s in enumerate(stats(v)):
            f[("vel", k, si)] = s
    return f


def load_seg(name, which="prod"):
    d = np.load(os.path.join(H43, "hand43_%s.npz" % name), allow_pickle=True)
    h = np.load(os.path.join(HNPZ, "%s.npz" % name), allow_pickle=True)
    jc = np.asarray(h["joints_cam"], float)
    fps = float(h["fps"])
    out = {"fps": fps, "jc": jc}
    if which == "prod":
        out["joints"] = np.asarray(d["hand3d_cam"], float)[:, 1]
        out["angles"] = np.asarray(d["angles"], float)[:, 1]
    else:
        # 紧裁：把 haimer npz 按 (frame,k=1) 铺回段内帧序
        p = os.path.join(TIGHT, "hamer_%s.npz" % name)
        if not os.path.exists(p):
            return None
        t = np.load(p, allow_pickle=True)
        J = np.asarray(t["joints"], float)
        meta = t["meta"]
        frames = np.asarray(h["frames"], int)
        idx = {int(fr): i for i, fr in enumerate(frames)}
        P = np.full((len(frames), 21, 3), np.nan)
        for n, m in enumerate(meta):
            if int(m["k"]) != 1:
                continue
            i = idx.get(int(m["i"]))
            if i is not None:
                P[i] = J[n]
        out["joints"] = P
        out["angles"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()

    names = [os.path.basename(p)[7:-4] for p in sorted(glob.glob(os.path.join(H43, "hand43_H_*.npz")))]
    F, meta_info = {}, {}
    for n in names:
        s = load_seg(n)
        if s is None:
            continue
        F[n] = features(n, s["joints"], s["jc"], s["angles"], s["fps"])
        meta_info[n] = n.split("_")[2]
    keys = list(next(iter(F.values())).keys())
    print("段数 %d，特征维数 %d" % (len(F), len(keys)))

    M = np.full((len(names), len(keys)), np.nan)
    for i, n in enumerate(names):
        for j, k in enumerate(keys):
            M[i, j] = F[n].get(k, np.nan)
    videos = np.array([meta_info[n] for n in names])

    good = np.isfinite(M).all(0) & (M.std(0) > 1e-9)
    print("可用特征 %d（其余含 NaN 或常数）" % good.sum())
    idxs = np.where(good)[0]

    # --- ① 场次可分性（预期：极易，证明这是陷阱）
    between = np.zeros(len(keys))
    within = np.zeros(len(keys))
    for j in range(len(keys)):
        grand = M[:, j].mean()
        b = 0.0
        w = 0.0
        for v in set(videos):
            m = videos == v
            if m.sum() == 0:
                continue
            b += m.sum() * (M[m, j].mean() - grand) ** 2
            w += ((M[m, j] - M[m, j].mean()) ** 2).sum()
        between[j] = b
        within[j] = w
    Fstat = np.where(within > 0, between / np.maximum(within, 1e-12), np.inf)
    perfect = (Fstat > 100).sum()
    print("\n① 场次可分性：F>100（几乎完美分开 6 个视频）的特征 **%d / %d = %.0f%%**"
          % (perfect, good.sum(), 100 * perfect / max(good.sum(), 1)))
    print("   → 说明「能区分场次」毫无意义：6 个人 6 个机位，随便一个量都能分开")

    # --- ② 同人一致性（同视频两段差 / 全体标准差）
    cons = np.full(len(keys), np.nan)
    for j in idxs:
        d = []
        for v in set(videos):
            m = videos == v
            if m.sum() < 2:
                continue
            vals = M[m, j]
            d.append(np.max(vals) - np.min(vals))
        if d:
            cons[j] = np.median(d) / max(M[:, j].std(), 1e-9)
    ok_cons = np.isfinite(cons)
    print("\n② 同人一致性（同视频两段最大差 / 全体std，越小越好）")
    print("   中位 %.2f；<0.35 的特征 %d 个（%.0f%%）"
          % (np.nanmedian(cons[ok_cons]), (cons[ok_cons] < 0.35).sum(),
             100 * (cons[ok_cons] < 0.35).mean()))

    # --- ③ 换裁剪稳定性（2 段）
    crop = np.full(len(keys), np.nan)
    for n in ("H_hum40_v71_0_89", "H_hum40_v74_1034_1103"):
        s2 = load_seg(n, "tight")
        if s2 is None:
            continue
        f2 = features(n, s2["joints"], s2["jc"], None, s2["fps"])
        i = names.index(n)
        for j, k in enumerate(keys):
            if k in f2 and np.isfinite(M[i, j]) and np.isfinite(f2[k]):
                d = abs(f2[k] - M[i, j]) / max(M[:, j].std(), 1e-9)
                crop[j] = d if not np.isfinite(crop[j]) else max(crop[j], d)
    ok_crop = np.isfinite(crop)
    print("\n③ 换裁剪稳定性（生产裁→紧裁 1.4×，位移 / 全体std，越小越好）")
    print("   中位 %.2f；<0.35 的特征 %d 个（%.0f%%）"
          % (np.nanmedian(crop[ok_crop]), (crop[ok_crop] < 0.35).sum(),
             100 * (crop[ok_crop] < 0.35).mean()))

    # --- 联合筛选
    survive = ok_cons & ok_crop & (cons < 0.35) & (crop < 0.35)
    print("\n=== 同时过两条筛子：**%d** 个（占可用 %.1f%%）===" % (survive.sum(), 100 * survive.sum() / good.sum()))
    order = np.argsort(np.where(survive, cons + crop, np.inf))[:a.top]
    print("\n%-44s %-8s %-8s %-8s" % ("特征", "同人差", "裁剪位移", "场次F"))
    for j in order:
        if not survive[j]:
            continue
        nm = keys[j]
        print("%-44s %-8.2f %-8.2f %-8.1f" % (str(nm), cons[j], crop[j], min(Fstat[j], 9999)))

    # 各族存活率
    print("\n各族存活率：")
    fam = {}
    for j in idxs:
        k = keys[j]
        fam.setdefault(k[0], [0, 0])
        fam[k[0]][0] += 1
        fam[k[0]][1] += int(survive[j])
    for k, (tot, sv) in sorted(fam.items(), key=lambda x: -x[1][1] / max(x[1][0], 1)):
        print("  %-10s %3d / %3d  = %.0f%%" % (k, sv, tot, 100 * sv / max(tot, 1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
