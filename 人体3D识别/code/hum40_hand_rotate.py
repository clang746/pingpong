#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 恢复逐帧手腕朝向（下压/上抬/翻转）——用户 2026-11-10 23:27 反馈「手像木板」。

背景（量化过，不是猜）：
  - hum40_hand_attach.orient_to_forearm 把掌方向强制贴到前臂延伸、深度按先验补，
    掌-前臂夹角中位从 HaMeR 原始观测的 29-47° 压到 8°；
  - hum40_hand_steady 每帧又只用一个「腕→中指根」方向做最小旋转，
    绕掌纵轴的滚转（旋前/旋后）全部丢失 → 手在 3D 里永远直挺挺接在前臂上。

做法（纯算法，只用项目已有数据；不重训模型、不向用户要任何输入）：
  1. hand3d_rel = HaMeR 原始 21 点（腕原点，未经扶正）。每帧构造完整正交基：
       e1 = 腕→中指根(9-0)，e2 = 食指根→小指根(5-17) 正交化，e3 = e1×e2；
     含俯仰（下压/上抬）与滚转（掌心翻转）两个自由度。
  2. 异常帧（e1 与前臂夹角 >75°，多半是深度翻面）向扶正后方向弱插值；
     窗口 5 帧向量平滑 + 逐帧步长限制；掌心滚转以前臂×掌纵向为参考、只放 ±70°，
     防 HaMeR 深度噪声造成 180° 翻面；相对前臂的偏角整体按 ORIENT_SCALE 缩放
     （只压幅度、不换成先验）。2D 观测方向基本不动。
  3. 指形仍冻结为段中位模板 T（骨长恒定），每帧 R = F_obs @ E_T^T，
     out[t] = wrist[t] + T @ R.T；腕点仍精确锚 H 骨架腕（距离 0）。
  4. 基线只读 hands_hamer_raw（本脚本不改写它）→ 重复运行幂等、不累积误差；
     每次运行仍把当前 hands/ 备份到 hands/hand_bak_<时间戳>/。

改完 hand3d_cam 后必须依次重跑（都是本地、纯 numpy）：
     python analysis/hum40_mesh_export.py --align     # 网格模板跟着新中位手形重对齐
     python analysis/hum40_wrist_metrics.py           # W（θ_2D/ω/发力链）与手数据自洽
     python analysis/hum40_rebuild_page.py            # 重建页面 + e2e + 8765 校验
"""
import glob
import json
import os
import shutil
import time

import numpy as np

import hum40_contact as C
from paths import DATA_ROOT

HANDS = DATA_ROOT + "/_wb_040\hands"
RAW = DATA_ROOT + "/_wb_040\hands_hamer_raw"   # 只读基线，保证幂等
NPZ_DIR = DATA_ROOT + "/_wb_040\npz"
WIN = 5                 # 朝向平滑窗口（帧），30fps 下 ≈0.17s，不抹掉挥拍
MAX_FOREARM_DEG = 75.0  # 掌纵向与前臂夹角超过就弱插值，防翻面
MAX_SPAN_DEG = 70.0     # 掌心滚转相对前臂参考的最大偏角（旋前/旋后 ±70°）
MAX_STEP_DEG = 20.0     # 掌纵向逐帧最大转角（600°/s，远大于实测腕速）
MAX_ROLL_STEP_DEG = 30.0
ORIENT_SCALE = 0.78           # 偏离前臂的角度整体缩放：只压幅度，方向仍全部来自观测


def unit1(v):
    return v / (np.linalg.norm(v) + 1e-12)


def unitN(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)


def basis(J):
    """21 点（腕原点）→ 3×3，列 = 掌纵向 / 掌横向 / 掌法向。"""
    e1 = unit1(J[9] - J[0])
    e2 = J[5] - J[17]
    e2 = unit1(e2 - np.dot(e2, e1) * e1)
    e3 = np.cross(e1, e2)
    return np.column_stack([e1, e2, e3])


def fill_gaps(V, idx):
    """缺帧用相邻有效帧线性补（每维独立），再归一。"""
    N = len(V)
    out = V.copy()
    for d in range(3):
        out[:, d] = np.interp(np.arange(N), idx, V[idx, d])
    return unitN(out)


def smooth(V, win=WIN):
    h = win // 2
    out = V.copy()
    for t in range(len(V)):
        seg = V[max(0, t - h):t + h + 1]
        m = np.isfinite(seg).all(1)
        if m.any():
            out[t] = unit1(seg[m].mean(0))
    return out


def limit_step(V, max_deg):
    # 逐帧球面插值限速：消除单帧翻面，不削真实挥拍
    out = V.copy()
    lim = np.cos(np.radians(max_deg))
    for t in range(1, len(out)):
        c = float(np.dot(out[t], out[t - 1]))
        if c >= lim:
            continue
        th = np.arccos(np.clip(c, -1.0, 1.0))
        sn = np.sin(th)
        if th < 1e-9 or abs(sn) < 1e-8:
            out[t] = out[t - 1]
            continue
        w = np.radians(max_deg) / th
        out[t] = unit1((np.sin((1 - w) * th) * out[t - 1]
                        + np.sin(w * th) * out[t]) / sn)
    return out


def slerp_from(A, B, t):
    # 从 A 到 B 的球面插值（逐帧）：把「相对前臂的偏角」按 t 缩放，
    # 不把观测值替换成前臂先验，只压幅度，保住下压/上抬的时序形状。
    c = np.clip(np.einsum("ij,ij->i", A, B), -1.0, 1.0)
    th = np.arccos(c)
    sn = np.sin(th)
    out = B.copy()
    ok = sn > 1e-8
    w1 = np.sin((1.0 - t) * th[ok]) / sn[ok]
    w2 = np.sin(t * th[ok]) / sn[ok]
    out[ok] = A[ok] * w1[:, None] + B[ok] * w2[:, None]
    return unitN(out)


def angle_deg(a, b):
    b = np.broadcast_to(np.asarray(b), np.asarray(a).shape)
    c = np.clip(np.einsum("ij,ij->i", unitN(a), unitN(b)), -1, 1)
    return np.degrees(np.arccos(c))


def rotate_one(hp, npz_path):
    hd = dict(np.load(hp, allow_pickle=True))
    raw = dict(np.load(os.path.join(RAW, os.path.basename(hp)), allow_pickle=True))
    rel = np.asarray(raw["hand3d_rel"], np.float64)
    cur = np.asarray(raw["hand3d_cam"], np.float64)
    det = np.asarray(hd["detected"], bool)
    Xc = np.asarray(np.load(npz_path, allow_pickle=True)["joints_cam"], np.float64)
    N = cur.shape[0]
    out = cur.copy()
    report = []
    for k in range(2):
        WR = C.L_WR if k == 0 else C.R_WR
        EL = C.L_EL if k == 0 else C.R_EL
        wrist = Xc[:, WR, :]
        fore = unitN(Xc[:, WR, :] - Xc[:, EL, :])
        idx = np.where(det[:, k] & np.isfinite(rel[:, k]).all(axis=(1, 2)))[0]
        if len(idx) < 3:
            continue
        T = np.median(cur[idx, k] - cur[idx, k, 0:1, :], axis=0)   # 冻结指形模板
        E = basis(T)

        # 观测基（原始 HaMeR，含俯仰与滚转）
        E1 = np.full((N, 3), np.nan)
        E2 = np.full((N, 3), np.nan)
        for t in idx:
            F = basis(rel[t, k])
            E1[t], E2[t] = F[:, 0], F[:, 1]
        E1, E2 = fill_gaps(E1, idx), fill_gaps(E2, idx)

        # 掌纵向：异常帧弱钳位 + 平滑 + 逐帧限速
        cur_dir = unitN(cur[:, k, 9, :] - cur[:, k, 0, :])
        a = angle_deg(E1, fore)
        w = np.clip((a - MAX_FOREARM_DEG) / 45.0, 0.0, 1.0)[:, None]
        E1 = unitN(E1 * (1.0 - w) + cur_dir * w)
        E1 = slerp_from(fore, E1, ORIENT_SCALE)   # 幅度缩放，防「烂叶子」守卫误判
        E1s = limit_step(smooth(E1), MAX_STEP_DEG)

        # 掌心滚转：以前臂×掌纵向为稳定参考，观测横向只允许 ±MAX_SPAN_DEG
        ref = np.cross(fore, E1s)
        alt = np.cross(np.broadcast_to(np.array([0.0, 0.0, 1.0]), E1s.shape), E1s)
        ref = np.where(np.linalg.norm(ref, axis=1, keepdims=True) < 1e-6, alt, ref)
        ref = unitN(ref)
        ref = unitN(ref - np.einsum("ij,ij->i", ref, E1s)[:, None] * E1s)
        e3ref = np.cross(E1s, ref)
        E2o = unitN(E2 - np.einsum("ij,ij->i", E2, E1s)[:, None] * E1s)
        c = np.einsum("ij,ij->i", E2o, ref)
        s2 = np.einsum("ij,ij->i", E2o, e3ref)
        th = np.clip(np.arctan2(s2, c),
                     -np.radians(MAX_SPAN_DEG), np.radians(MAX_SPAN_DEG))
        E2r = np.cos(th)[:, None] * ref + np.sin(th)[:, None] * e3ref
        E2s = limit_step(smooth(E2r), MAX_ROLL_STEP_DEG)
        E2s = unitN(E2s - np.einsum("ij,ij->i", E2s, E1s)[:, None] * E1s)
        E3s = np.cross(E1s, E2s)

        F = np.stack([E1s, E2s, E3s], axis=-1)        # (N,3,3) 列向量
        R = F @ E.T                                    # (N,3,3)：模板基 → 观测基
        rot_T = np.einsum("tij,kj->tki", R, T)         # 每帧 T @ R[t].T
        out[:, k, :, :] = wrist[:, None, :] + rot_T

        # 验收量
        new_dir = unitN(out[:, k, 9, :] - out[:, k, 0, :])
        a_new = angle_deg(new_dir, fore)
        a_old = angle_deg(cur[:, k, 9, :] - cur[:, k, 0, :], fore)
        step = angle_deg(new_dir[:-1], new_dir[1:])
        normal = np.cross(out[:, k, 5, :] - out[:, k, 17, :], new_dir)
        nspan = angle_deg(normal, normal[:1]).max()
        bl = np.linalg.norm(out[:, k, 12, :] - out[:, k, 0, :], axis=1)
        d_wrist = np.linalg.norm(out[:, k, 0, :] - wrist, axis=1).max()
        report.append(dict(k=k, old=float(np.median(a_old)), new=float(np.median(a_new)),
                           p90=float(np.percentile(a_new, 90)), mx=float(a_new.max()),
                           step=float(np.median(step)), step_max=float(step.max()),
                           nspan=float(nspan), bone_mm=float((bl.max() - bl.min()) * 1000),
                           wrist_m=float(d_wrist)))
    hd["hand3d_cam"] = out.astype(np.float32)
    # 任务-052（11-17）：解剖手性兜底。HaMeR 个别段会把整只手镜像输出（实测 v74_1034_1103
    # 右手 χ 众数 −1，应为 +1，且逐帧 100% 一致 → 不是噪声，是整段翻面）。手是刚体，
    # 镜像后手指骨长/夹角都还"正常"，肉眼在页面上极难发现，但掌背与拍面会整体反。
    # 这里按「左手 χ=−1、右手 χ=+1」纠正：x 取反（腕点在原点，位置不动），并写进 attach_info。
    _J = hd["hand3d_cam"]

    def _chi(P):
        a, b, c = P[5] - P[0], P[17] - P[0], P[4] - P[0]
        return int(np.sign(np.dot(a, np.cross(b, c))))

    _flip = []
    for _k in (0, 1):
        _cs = [_chi(_J[_t, _k]) for _t in range(len(_J)) if np.isfinite(_J[_t, _k]).all()]
        if not _cs:
            continue
        if int(np.sign(sum(_cs))) != (-1 if _k == 0 else 1):
            # 以**腕点**为镜面取反 x（不是以原点）：hand3d_cam 是相机系绝对坐标，
            # 直接对 x 取反会把腕点搬到 −x，页面「手接在骨架腕上」立刻挂（12/13 实测）。
            _w = _J[:, _k, 0:1, 0].copy()
            _J[:, _k, :, 0] = 2.0 * _w - _J[:, _k, :, 0]
            _flip.append(_k)
    if _flip:
        hd["hand3d_cam"] = _J
        print("    手性兜底：手%s 整段镜像 → 已按解剖手性纠正（x 取反）"
              % ("/".join(str(k) for k in _flip)))
    try:
        oi = json.loads(str(hd["attach_info"]))
    except Exception:
        oi = {}
    oi["rotate"] = ("朝向恢复=HaMeR 原始 21 点三轴基(俯仰+滚转)；异常帧>75°弱钳位；"
                    "窗口%d帧平滑+逐帧限速；掌心滚转相对前臂参考 ±%.0f°；"
                    "指形仍冻结、骨长恒定、腕点锚骨架腕。替换 orient_to_forearm 的"
                    "「深度按前臂先验」口径" % (WIN, MAX_SPAN_DEG))
    hd["attach_info"] = np.str_(json.dumps(oi, ensure_ascii=False))
    np.savez_compressed(hp, **hd)
    return report


def main():
    files = sorted(glob.glob(os.path.join(HANDS, "hand_H_*.npz")))
    print("共 %d 段" % len(files))
    bak = os.path.join(HANDS, "hand_bak_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(bak, exist_ok=True)
    for f in files:
        shutil.copy2(f, os.path.join(bak, os.path.basename(f)))
    print("备份 ->", bak)
    for hp in files:
        nm = os.path.basename(hp).replace(".npz", "")[5:]
        rep = rotate_one(hp, os.path.join(NPZ_DIR, nm + ".npz"))
        seg = nm.replace("H_hum40_", "")
        print("  %-20s %s" % (seg, "  ".join(
            "手%d 夹角 %.1f->%.1f° (p90 %.1f/max %.1f) 掌法向跨度 %.1f° 帧跳变max %.1f°" %
            (r["k"], r["old"], r["new"], r["p90"], r["mx"], r["nspan"], r["step_max"])
            for r in rep)))
        bad = [r for r in rep if r["mx"] > 90 or r["bone_mm"] > 1.0
               or r["wrist_m"] > 1e-4 or r["step_max"] > 35]
        if bad:
            print("    ★ 异常：", bad)
    print("完成：hands/hand_H_*.npz 已恢复逐帧朝向")


if __name__ == "__main__":
    main()
