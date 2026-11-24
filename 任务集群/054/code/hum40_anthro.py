#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步补丁（F 档）：按人体比例「猜脚」，把看不见的脚放回地面。

为什么要有这一档
----------------
13/17 段的素材只拍到膝盖以上（踝点在画面 95–104% 高度、置信度 0–30%），
M2 的踝点是模型沿腿外推的 —— 钉它等于钉模型编的位置（第 2 步初版就错在这）。
用球台标定（台面 z=0、地面 z=−0.76）量了一下，问题不是尺度：

  | 量            | 实测              | 正常成年人 | 结论 |
  | 鼻高          | 1.35–1.55 m       | 1.50–1.60  | 偏矮但可信 |
  | 耳高→身高估   | 1.53–1.72 m       | —          | **尺度对** |
  | 髋宽 / 肩宽   | 19–20 / 28–34 cm  | 19–20 / 30–35 | **尺度对** |
  | 直腿时踝点    | 地面以上 2–18 cm  | 应贴地      | **错的是下肢姿态** |

所以：**只猜比例，不猜尺寸**。

两条比例（都写进 hum40_cfg.json 的 anthro 段，看结果前冻结）
-----------------------------------------------------------
  小腿长 L2 = r × L1，r = 1.068   ← 4 段下肢可见素材实测 L2/L1 的中位
                                     （教材 Drillis&Contini：0.246H/0.245H = 1.004；
                                      差的 6% 来自 COCO 膝点取在髌骨、髋点取在胯褶，
                                      不是解剖长度。同一套关键点必须用实测值。）
  踝高 a_h = 0.16 × L1            ← 教材 0.039H / 0.245H = 0.159（踝关节离地）
  大腿长 L1 不猜：髋、膝都是被 2D 真实约束到的关节，直接量。

于是整个下肢只剩一个自由度：脚踩在哪里（水平）。按下面两步定：
  1. 小腿竖直先验：脚在膝正下方（教练说的「膝盖在脚尖上方」）；
  2. 分段常值：站着就不许动，只有原始位置偏出 step_cm 才换点（迈一步，3 帧过渡）。

最后把脚**钉在 (anchor_xy, 地面+a_h)**，用两骨 IK 从髋解膝（骨长精确、不反关节）。
腿够不到地面时整体竖直下沉 —— 下沉量如实报，不做视觉补偿。

自检：python analysis/hum40_anthro.py --self-test
"""
import argparse
import json
import os

import numpy as np

import hum40_contact as C
import hum40_ik as IK

LEGS = ((C.L_HIP, C.L_KN, C.L_AN), (C.R_HIP, C.R_KN, C.R_AN))


# ------------------------------------------------------------------ 比例
def bone_table(Xw, cfg, conf=None, r=None):
    """每腿的大腿长、小腿长、踝高（米）。L1 实测；L2 用给定/全局比例；a_h 按物理比例。

    r 由调用方按「本段实测 → 同视频同人实测 → 全局」三级给出（见 measure_r）。
    """
    a = cfg["anthro"]
    rr = a["r_shank_thigh"] if r is None else float(r)
    out = []
    for k, (h, kn, an) in enumerate(LEGS):
        l1 = np.linalg.norm(Xw[:, kn] - Xw[:, h], axis=1)
        if conf is not None:
            m = (conf[:, kn] >= the_cfg_conf(cfg)) & np.isfinite(l1)
            if m.sum() >= 5:
                l1 = l1[m]
        l1m = float(np.median(l1))
        out.append({"L1": l1m,
                    "L2": rr * l1m,
                    "a_h": a["a_h_frac"] * l1m})
    return out


def the_cfg_conf(cfg):
    return cfg.get("anthro", {}).get("conf_min", 0.3)


def measure_r(Xw, kp2d, width, height, cfg):
    """只用**踝真的在画面里且置信度够**的帧量 r = 小腿/大腿。

    这是全流程里唯一一个能「从真实观测里拿比例」的地方：踝不可见的帧上
    |A-K| 是模型自己编的，拿它算 r 等于自己证自己（v66 那种段算出来 1.083 就是这么来的）。
    返回 (r 或 None, 用到的帧数)。
    """
    a = cfg["anthro"]
    kp = np.asarray(kp2d, dtype=np.float64)
    if kp.ndim != 3:
        return None, 0
    H = float(height)
    good = (kp[:, [C.L_AN, C.R_AN], 2] >= a["r_conf"]).all(1) & \
           (kp[:, [C.L_AN, C.R_AN], 1] < cfg["visibility"]["edge_frac"] * H).all(1)
    good &= (kp[:, [C.L_KN, C.R_KN], 2] >= a["conf_min"]).all(1)
    n = int(good.sum())
    if n < a["r_min_frames"]:
        return None, n
    L1 = np.linalg.norm(Xw[good][:, [C.L_KN, C.R_KN]] - Xw[good][:, [C.L_HIP, C.R_HIP]], axis=2)
    L2 = np.linalg.norm(Xw[good][:, [C.L_AN, C.R_AN]] - Xw[good][:, [C.L_KN, C.R_KN]], axis=2)
    ok = L1 > 1e-6
    if ok.sum() < a["r_min_frames"]:
        return None, int(ok.sum())
    return float(np.median((L2 / L1)[ok])), n


# ------------------------------------------------------------------ 分段常值
def staircase(q, thr, min_len, ramp):
    """把逐帧位置压成「站着不动 + 迈步才换点」。

    q: (N,2) 逐帧脚的水平位置。返回 (anchor(N,2), segs[(a,b)], ramp_mask(N,))
    规则：从当前段的起点开始，只要离本段中位不超过 thr 就继续；超了就闭段。
    段短于 min_len 的并到前一段（避免抖出假步）。
    换段处用 ramp 帧线性过渡（真迈步也是连着动的，不该瞬移）。
    """
    q = np.asarray(q, dtype=np.float64)
    N = len(q)
    if N == 0:
        return q.copy(), [], np.zeros(0, dtype=bool)
    segs = []
    i = 0
    while i < N:
        j = i
        c = q[i].copy()
        while j + 1 < N and np.linalg.norm(q[j + 1] - c) <= thr:
            j += 1
            c = np.median(q[i:j + 1], axis=0)
        segs.append([i, j])
        i = j + 1
    merged = []
    for s in segs:
        if merged and (s[1] - s[0] + 1) < min_len:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    anchor = np.zeros((N, 2), dtype=np.float64)
    for a, b in merged:
        anchor[a:b + 1] = np.median(q[a:b + 1], axis=0)
    ramp_mask = np.zeros(N, dtype=bool)
    if ramp > 0:
        for si in range(1, len(merged)):
            a = merged[si][0]
            prev = merged[si - 1]
            pa = anchor[prev[0]]
            pb = anchor[a]
            n = min(ramp, a - prev[0])
            for t in range(n):
                f = a - n + t
                w = (t + 1) / (n + 1.0)
                anchor[f] = pa * (1 - w) + pb * w
                ramp_mask[f] = True
    return anchor, merged, ramp_mask


# ------------------------------------------------------------------ 主算法
def pin_anthro(Xw, ground_z, cfg, r=None):
    """返回 (X_out, info)。Xw: (N,17,3) 世界系（z 向上），ground_z: 地面高度。

    只改踝和膝，髋及以上一点不动（除非整体竖直下沉）。分三步：
      1. 高度：踝目标 z = 地面 + a_h（按比例的踝高）—— 治「飘/穿地」。
      2. 水平：踝目标 xy = M2 踝的 xy 压成**分段常值**（站着不动，迈步才换点）—— 治「滑」。
      3. 够不到时：先按水平把脚拉近（drag），纯竖直不够才整体下沉（drop）。
    """
    a = cfg["anthro"]
    N = Xw.shape[0]
    X = np.asarray(Xw, dtype=np.float64).copy()
    bt = bone_table(Xw, cfg, r=r)
    L1 = [b["L1"] for b in bt]
    L2 = [b["L2"] for b in bt]
    AH = [b["a_h"] for b in bt]
    reach = [(L1[k] + L2[k]) * a["reach_frac"] for k in range(2)]

    # 1) 逐脚判「抬没抬」：用**这只脚自己**全段最低 5% 分位当参考。
    #    为什么用相对判据：整体飘的时候两只脚都偏高，用绝对地面会把「站着」判成「抬着」；
    #    反过来用相对判据，两只脚都飘也照样判「站着」，再靠下沉把它们放回地面。
    lift_mask = np.zeros((N, 2), dtype=bool)
    lift_h = np.zeros((N, 2), dtype=np.float64)
    for k in range(2):
        z = Xw[:, LEGS[k][2], 2]
        hrel = z - float(np.percentile(z, cfg["contact"]["per_foot_low_percentile"]))
        # 两条都要满足才算「抬起来」：
        #   ① 比自己最低点高过 lift_cm（相对判据，抗整体飘）；
        #   ② 离地也高过 lift_cm（绝对判据）。
        # 只留①会漏掉一种情况：这只脚整段都压在（标定）地面以下——那它明明在自己最低点，
        # 却被判成「抬着」，于是原样留在地下。v74 1034-1103 两只脚都在地下 13 cm 就是这么漏的。
        # 脚不能在地下，这是物理不变量，不是可调项。
        # 抬脚量 = 离自己最低点的高度 − 死区，唯一的一条公式。
        # 死区 2 cm：离最低点 2 cm 以内一律算踩在地上 —— 落地是一个**平台**（几帧），不是一帧。
        # 「着地/抬起」这个标签直接由抬脚量是否为 0 决定，不再另立一套判据。
        # （之前用「比自己最低点高 6cm 且离地高 6cm」当标签，会和抬脚量打架：
        #   有些帧标签是「着地」、抬脚量却 >0，页面上同一个脚又是着地又是抬高，
        #   v74 1034-1103 的中位踝高 15.7cm / 抬脚占比 0 就是这样来的。）
        lift_h[:, k] = np.maximum(hrel - a["plant_deadband_cm"] / 100.0, 0.0)
        lift_mask[:, k] = lift_h[:, k] > 1e-9

    # 2) 踝的水平锚点：M2 的踝 xy（它本身是硬跟着膝走的）→ 分段常值
    anchor = np.zeros((N, 2, 2), dtype=np.float64)
    segs, ramps = [], []
    for k in range(2):
        anc, sg, rp = staircase(Xw[:, LEGS[k][2], :2], a["step_cm"] / 100.0,
                                a["step_min_frames"], a["step_ramp_frames"])
        anchor[:, k, :] = anc
        segs.append(sg)
        ramps.append(rp)

    target = np.zeros((N, 2, 3), dtype=np.float64)
    target[:, :, :2] = np.where(lift_mask[:, :, None], Xw[:, [C.L_AN, C.R_AN], :2], anchor)
    target[:, :, 2] = np.array([ground_z + v for v in AH])[None, :] + lift_h

    # 2b) 脚不许离髋太远（水平）。物理上人不可能把脚留在离身体 2 m 的地方——
    #     锚点是「分段常值」，人走得远了锚点就过期了，必须把脚拉过来（=迈步）。
    #     不加这条，v72 0-367 的下沉量会顶到 max_corr_m=30cm 的上限，
    #     剩下的差距只能让腿「够不到」→ 191 帧脚悬空 25cm。这是本条存在的唯一理由。
    anchor_pull = np.zeros((N, 2))
    for f in range(N):
        for k in range(2):
            Hxy = Xw[f, LEGS[k][0], :2]
            d = target[f, k, :2] - Hxy
            nd = float(np.linalg.norm(d))
            if nd > a["anchor_hmax_cm"] / 100.0 and nd > 1e-9:
                anchor_pull[f, k] = nd - a["anchor_hmax_cm"] / 100.0
                target[f, k, :2] = Hxy + d / nd * (a["anchor_hmax_cm"] / 100.0)

    # 3) 整体竖直下沉：只按【纯竖直】判断（髋到踝高的差超过腿长），且只看着地的脚
    dz = np.zeros(N)
    for f in range(N):
        need = 0.0
        for k in range(2):
            # 抬起的脚也要算：腿必须够得到它的目标位置，否则脚会「吊」在半空。
            # （之前这里对抬起的脚 continue，两只脚同时抬起时没人约束身体高度，
            #   v72 0-367 有 194 帧脚吊在 30 cm 高。）
            d = float(np.linalg.norm(Xw[f, LEGS[k][0]] - target[f, k]))
            need = max(need, d - reach[k])
        dz[f] = -max(0.0, need)
    if a["drop_smooth_win"] >= 3 and N >= a["drop_smooth_win"]:
        w = a["drop_smooth_win"]
        kk = np.ones(w) / w
        dz_s = np.convolve(dz, kk, mode="same")
        dz_s[:w] = dz[:w]
        dz_s[-w:] = dz[-w:]
        dz = np.minimum(dz_s, dz)          # 取较小者，保证一定够得到地面
    dz = np.maximum(dz, -cfg["opt"]["max_corr_m"])
    X[..., 2] += dz[:, None]

    # 4) 水平够不到就把脚拉近（drag）；然后钉脚 + 两骨 IK 解膝
    drag = np.zeros((N, 2))
    lifted = np.zeros((N, 2), dtype=bool)
    bone_err, reach_ratio, flex = [], [], []
    n_flip = [0, 0]
    for f in range(N):
        for k in range(2):
            h, kn, an = LEGS[k]
            H = X[f, h].copy()
            T = target[f, k].copy()
            # 竖直距离最多用满腿长；剩下的才是水平允许量
            vd = float(H[2] - T[2])
            ha = np.sqrt(max(reach[k] ** 2 - vd ** 2, 0.0))
            dxy = T[:2] - H[:2]
            nd = float(np.linalg.norm(dxy))
            if nd > ha and nd > 1e-9:
                drag[f, k] = nd - ha
                T[:2] = H[:2] + dxy / nd * ha
            d = float(np.linalg.norm(H - T))
            if d > reach[k]:
                T = H + (T - H) / max(d, 1e-9) * reach[k]
                lifted[f, k] = True
            K, ok = IK.two_bone_ik(H, T, L1[k], L2[k], X[f, kn])
            if not ok:
                lifted[f, k] = True
            # 任务-049（用户 11-15 定「任何视频都要能出 H 现有精度」）：膝只能朝前。
            # IK 的分支由上一帧膝的投影决定，膝接近伸直或上一帧翻转时解会落到背面；
            # 背面的膝触发 hum40_fit.confidence 的闸门（2D 权重 ×0.05），H 里膝只剩
            # 骨长闭合摆位置 → 折到 30° 下限（实测新 3 段背面帧 25–57%，旧 13 段 7%）。
            # 这里把背面的膝沿髋踝线镜像翻回来：|K−H|、|K−T| 都不变，骨长不受影响。
            fwd = X[f, 0] - 0.5 * (X[f, C.L_HIP] + X[f, C.R_HIP])
            fwd = fwd.copy()
            fwd[2] = 0.0
            nf = float(np.linalg.norm(fwd))
            if nf > 1e-6 and IK.knee_side(H, K, T, fwd / nf) < 0.0:
                K = IK.mirror_knee(H, K, T)
                n_flip[k] += 1
            X[f, kn] = K
            X[f, an] = T
            bone_err.append(max(abs(float(np.linalg.norm(K - H)) - L1[k]),
                                abs(float(np.linalg.norm(T - K)) - L2[k])))
            reach_ratio.append(d / max(reach[k], 1e-9))
            u1 = (H - K) / max(float(np.linalg.norm(H - K)), 1e-9)
            u2 = (T - K) / max(float(np.linalg.norm(T - K)), 1e-9)
            flex.append(180.0 - float(np.degrees(np.arccos(np.clip(u1 @ u2, -1, 1)))))

    # 5) 诊断
    # 两个量要分开：
    #   z_err      = |踝高 − 目标高度(含抬脚)|，这是构造误差，应该≈0
    #   floor_gap  = min(踝高 − (地面+a_h))，这是「最低点到底贴不贴地」，应该恰好 0
    #               再统计有多少帧在 (地面+a_h) 之下，必须是 0 —— 脚不能在地下
    zt_target = target[:, :, 2]
    z_ank = X[:, [C.L_AN, C.R_AN], 2]
    foot_z_err = np.abs(z_ank - zt_target)
    zt = np.array([ground_z + v for v in AH])[None, :]
    floor_gap = z_ank - zt
    slip = []
    for k in range(2):
        m = ~ramps[k]
        if m.sum() >= 2:
            seg = X[m, LEGS[k][2], :2]
            if len(seg) >= 2:
                slip.append(float(np.median(np.linalg.norm(np.diff(seg, axis=0), axis=1)) * 100))
    info = {
        "method": "anthro_proportion",
        "L1_cm": [round(v * 100, 2) for v in L1],
        "L2_cm": [round(v * 100, 2) for v in L2],
        "a_h_cm": [round(v * 100, 2) for v in AH],
        "ground_z": round(float(ground_z), 4),
        "dz_cm": [round(float(dz.min()) * 100, 2), round(float(np.median(dz)) * 100, 2),
                  round(float(dz.max()) * 100, 2)],
        "drop_frames": int((dz < -1e-9).sum()),
        "foot_z_err_cm": round(float(foot_z_err.max()) * 100, 4),
        "floor_gap_min_cm": round(float(floor_gap.min()) * 100, 6),
        "floor_gap_per_foot_cm": [round(float(floor_gap[:, k].min()) * 100, 6) for k in range(2)],
        "below_floor_frames": int((floor_gap < -1e-9).sum()),
        "on_floor_frames": int((np.abs(floor_gap) < 1e-6).sum()),
        "anchor_pull_cm": [round(float(np.median(anchor_pull[:, k])) * 100, 2) for k in range(2)],
        "anchor_pull_max_cm": round(float(anchor_pull.max()) * 100, 2),
        "drag_cm": [round(float(np.median(drag[:, k])) * 100, 2) for k in range(2)],
        "drag_max_cm": round(float(drag.max()) * 100, 2),
        "planted_ratio": [round(float((~lift_mask[:, k] & (drag[:, k] < 1e-2)).mean()), 3)
                              for k in range(2)],
        "lift_ratio": [round(float(lift_mask[:, k].mean()), 3) for k in range(2)],
        "lift_max_cm": round(float(lift_h.max()) * 100, 2),
        "lifted_frames": int(lifted.sum()),
        "slip_cm_per_frame": round(float(np.median(slip)), 3) if slip else 0.0,
        "segments": [len(s) for s in segs],
        "step_jump_cm": [round(float(np.max(np.linalg.norm(np.diff(
            np.array([np.median(Xw[s[0]:s[1] + 1, LEGS[k][2], :2], axis=0)
                      for s in segs[k]]), axis=0), axis=1))) * 100, 1)
            if len(segs[k]) > 1 else 0.0 for k in range(2)],
        "reach_ratio_p50": round(float(np.median(reach_ratio)), 3),
        "knee_flex_deg_p50": round(float(np.median(flex)), 1),
        "bone_err_mm": round(max(bone_err) * 1000, 4) if bone_err else 0.0,
        "max_move_cm": round(float(np.abs(X - Xw).max()) * 100, 2),
        "move_p50_cm": round(float(np.median(np.abs(X - Xw))) * 100, 2),
        "upper_body_rigid_mm": round(float(np.median(np.std(
            (X - Xw)[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], :]
            - np.array([0.0, 0.0, 1.0]) * dz[:, None, None], axis=1))) * 1000, 4),
        "knee_shift_cm": [round(float(np.median(np.linalg.norm(
            X[:, LEGS[k][1]] - Xw[:, LEGS[k][1]], axis=1))) * 100, 2) for k in range(2)],
    }
    return X, info


def leg_view(kp2d, width, height, cfg):
    """F 档只需要**膝**可见（踝可以出画）。返回膝的可见比例。"""
    v = cfg["visibility"]
    kp = np.asarray(kp2d, dtype=np.float64)
    vv, c = kp[..., 1], kp[..., 2]
    H = float(height)
    okk = (vv[:, [C.L_KN, C.R_KN]] < v["edge_frac"] * H).all(1) & \
          (c[:, [C.L_KN, C.R_KN]] >= v["conf_min"]).all(1)
    okh = (c[:, [C.L_HIP, C.R_HIP]] >= v["conf_min"]).all(1)
    return {"knee_ratio": round(float(okk.mean()), 3),
            "hip_ratio": round(float(okh.mean()), 3),
            "ok": bool(okk.mean() >= v["min_ratio"] and okh.mean() >= v["min_ratio"])}


# ------------------------------------------------------------------ 自检
def self_test():
    ok = True
    cfg = C.load_cfg()
    print("== hum40_anthro 自检 ==")
    a = cfg["anthro"]
    N, GZ = 40, 0.0

    def person(hip_h, n=N, step=None):
        """造一个只有腿在动的站立人；L1=0.40、L2=1.068*L1、a_h=0.16*L1。"""
        L1 = 0.40
        L2 = a["r_shank_thigh"] * L1
        X = np.zeros((n, 17, 3))
        X[:, 11] = [-0.11, 0.0, hip_h]
        X[:, 12] = [0.11, 0.0, hip_h]
        X[:, 5] = [-0.17, 0.0, hip_h + 0.43]
        X[:, 6] = [0.17, 0.0, hip_h + 0.43]
        X[:, 0] = [0.0, 0.10, hip_h + 0.60]
        for k, (h, kn, an) in ((0, (11, 13, 15)), (1, (12, 14, 16))):
            kx = -0.12 if k == 0 else 0.12
            X[:, kn] = [kx, 0.02, hip_h - L1]
            X[:, an] = [kx, 0.02, hip_h - L1 - L2]
        if step is not None:
            f0, dx = step
            for k, (h, kn, an) in ((0, (11, 13, 15)), (1, (12, 14, 16))):
                kx = (-0.12 if k == 0 else 0.12) + dx
                X[f0:, 11 if k == 0 else 12, 0] += dx
                X[f0:, kn, 0] += dx
                X[f0:, an, 0] += dx
        return X, L1, L2

    # 1) 髋高刚好、腿能到 → 踝必须落在 地面+a_h，骨长不许变，且**不许下沉**
    X, L1, L2 = person(0.80)
    Xf, info = pin_anthro(X, GZ, cfg)
    zh = Xf[:, [C.L_AN, C.R_AN], 2]
    ah = info["a_h_cm"][0] / 100.0
    print("  1) 踝高 %s（应 %.4f = a_h）| 骨长误差 %.4f mm | 下沉 %.1f cm（应 0）| 膝夹角 %.0f°" % (
        np.round(zh.mean(0), 4), ah, info["bone_err_mm"],
        info["dz_cm"][1], info["knee_flex_deg_p50"]))
    ok &= abs(float(zh.max()) - float(zh.min())) < 1e-9      # 两只脚一样高
    ok &= abs(float(zh.max()) - ah) < 5e-4                   # 与 a_h 一致（info 里是四舍五入值）
    ok &= info["bone_err_mm"] < 0.01
    ok &= abs(info["dz_cm"][1]) < 1e-9

    # 2) 人整体飘 30 cm（髋 1.10，腿伸直也够不到）→ 必须整体下沉到腿刚好够，踝仍然贴地
    X, L1, L2 = person(1.10)
    Xf, info = pin_anthro(X, GZ, cfg)
    print("  2) 飘 30 cm：下沉 %.1f cm（应约 −21 = 到腿伸直）、踝高 %s、着地 %s、伸展率 %.3f" % (
        info["dz_cm"][1], np.round(Xf[:, [15, 16], 2].mean(0), 4), info["planted_ratio"],
        info["reach_ratio_p50"]))
    ok &= info["dz_cm"][1] < -18.0
    ok &= abs(float(Xf[:, [15, 16], 2].max()) - ah) < 1e-3
    ok &= info["reach_ratio_p50"] > 0.99

    # 3) 站着不动 → 脚一点不许动
    X, _, _ = person(0.80)
    Xf, info = pin_anthro(X, GZ, cfg)
    mv = float(np.abs(Xf[:, [15, 16], :2] - Xf[0, [15, 16], :2]).max())
    print("  3) 静止段脚水平位移 %.6f m（应 0）；段数 %s、每帧滑移 %.4f cm" % (
        mv, info["segments"], info["slip_cm_per_frame"]))
    ok &= mv < 1e-9

    # 4) 迈一步 20 cm → 必须切成两段，且只在换段处动
    X, _, _ = person(0.80, step=(20, 0.20))
    Xf, info = pin_anthro(X, GZ, cfg)
    print("  4) 一步 20 cm：段数 %s（应 [2,2]）、换步跳 %s cm、着地 %s" % (
        info["segments"], info["step_jump_cm"], info["planted_ratio"]))
    ok &= info["segments"] == [2, 2]

    # 5) 两骨 IK 不反关节：解出来的膝必须在髋—踝连线的同一侧（y 方向不翻）
    X, L1, L2 = person(0.80)
    Xf, _ = pin_anthro(X, GZ, cfg)
    ky = Xf[:, [13, 14], 1] - 0.5 * (Xf[:, [11, 12], 1] + Xf[:, [15, 16], 1])
    print("  5) 膝相对髋踝连线的前后偏移 %s m（应 >0，膝盖朝前）" % np.round(ky.mean(0), 4))
    ok &= bool((ky > 0).all())

    # 6) 脚抬高又放下 → **每次最低点都必须精确在地面上**，且任何一帧都不许低于地面。
    #    这条是用户 2026-11-09 04:48 的要求：「拍不到脚，就应该让每次最低点都在地面上」。
    X, L1, L2 = person(0.80)
    tt = np.arange(N) / 30.0
    bump = 0.10 * np.maximum(0.0, np.sin(2 * np.pi * 1.2 * tt)) ** 2
    X[:, [C.L_AN, C.R_AN], 2] += bump[:, None]
    Xf, info = pin_anthro(X, GZ, cfg)
    zh = Xf[:, [C.L_AN, C.R_AN], 2]
    ahh = info["a_h_cm"][0] / 100.0
    print("  6) 抬脚两次：最低 %.6f / %.6f（应 %.6f）；低于地面 %d 帧（应 0）；贴地 %d 帧" % (
        zh[:, 0].min(), zh[:, 1].min(), ahh, info["below_floor_frames"],
        info["on_floor_frames"]))
    ok &= abs(float(zh.min()) - ahh) < 1e-4          # info 里是四舍五入到 0.01 cm 的值
    ok &= max(abs(v) for v in info["floor_gap_per_foot_cm"]) < 1e-3
    ok &= info["below_floor_frames"] == 0
    ok &= info["on_floor_frames"] >= 8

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
