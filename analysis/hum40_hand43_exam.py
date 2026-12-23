# -*- coding: utf-8 -*-
"""hum40_hand43_exam · 任务-043 第 4 步：hand43 在 DexYCB 上的考试管线（CPU）。

与 040 的差别（DexYCB 是手部特写，没有肩/肘，前臂坐标系不存在）：
  - 假设生成退到输出层：orig=IK(R)；mirror=IK(mirror(R 的 21 点)) 的换手共轭；
    flip=R·R_B；both=mirror·R_B；第 5 假设=全段中位 R0（替代 040 的「中立位」，
    因为无臂时中立位无意义）。
  - 选择器只剩「帧间连续（Viterbi）+ RTMW 重投影（可选）」，解剖限位整体关掉
    （限位是相对前臂定义的，无臂时没有意义）——这是退化模式的固有语义，结果里写明。
  - 输入 hamer_<seq>.npz 与 040 同格式（joints + meta[{i,k}]），由 HaMeR 推理脚本产出。

用法（服务器或本机）：
  python hum40_hand43_exam.py --pred-dir <hamer推理目录> --manifest <prep/manifest.json>
         [--rtmw <rtmw 2D 点 npz>] --out <exam44/pred>
"""

import argparse
import glob
import io
import json
import os
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")   # hand43_mano.py 在主目录（只读 import）
import hand43_mano as HM                      # noqa: E402
import hum40_hand43_vote as V                 # noqa: E402  (复用 _mirror/exp_so3/rot_between 等)

M_REFLECT = np.diag([-1.0, 1.0, 1.0])          # x 镜像反射


def rot_median(R):
    T = len(R)
    flat = R.reshape(T, -1)
    fin = np.isfinite(flat).all(1)
    if not fin.any():
        return np.eye(3)
    idx = np.flatnonzero(fin)
    sub = flat[idx]
    D = np.linalg.norm(sub[:, None] - sub[None], axis=-1)
    return R[idx[int(np.argmin(D.sum(1)))]]


def rtmw_rp_loss(P3, pts, conf, f, cx, cy, huber=30.0):
    """投影 P3 (21,3) vs RTMW 2D 点，鲁棒损失。conf<0.3 不算。"""
    z = np.maximum(P3[:, 2], 1e-6)
    u = cx + f * P3[:, 0] / z
    v = cy + f * P3[:, 1] / z
    d = np.stack([u, v], -1) - pts
    r = np.linalg.norm(d, axis=-1)
    m = conf > 0.3
    if m.sum() < 6:
        return 0.0
    e = np.minimum(r[m], huber)
    return float(np.sqrt(np.mean(e ** 2)))


def reproj_from_R(mano, R, J_wr, f, cx, cy, pts, conf):
    """假设 R0=R 时把手点投回画面：模板 rest 21 点经 R 旋转 + 腕平移。"""
    P3 = (mano.rest @ R.T) + J_wr
    return rtmw_rp_loss(P3, pts, conf, f, cx, cy)


def track_one(mano, raw, fps, focal, cx, cy, W, H, rtmw=None, sam=None, sigma_v=80.0):
    """单手退化跟踪。raw (T,21,3) 相机系（NaN=缺）。返回 R0 (T,3,3) state (T,) conf。
    state: 0 原样 1 镜像 2 翻面 3 都翻 4 全段中位。
    sam: 可选 {'pts': (T,21,3) 相机系 21 点}——SAM 3D 证据（第二个测量来源）。"""
    T = len(raw)
    mano_n = mano.n_rest
    mano_p = mano.p_rest
    R_B = V.exp_so3(mano_p * np.pi)

    Rc = np.full((T, 3, 3), np.nan)
    Rm = np.full((T, 3, 3), np.nan)
    scales = []
    Jc = np.where(np.isfinite(raw).all(axis=(1, 2))[:, None, None], raw, np.nan)
    for t in range(T):
        if not np.isfinite(Jc[t]).all():
            continue
        try:
            Rs, sc = mano.ik(Jc[t])
            Rc[t] = Rs[0]
            scales.append(float(sc))  # ik 的 scale（HaMeR 米制手长 / MANO rest 手长）
        except Exception:
            continue
        try:
            Rs2, _ = mano.ik(V._mirror(Jc[t]))
            Rm[t] = M_REFLECT @ Rs2[0] @ M_REFLECT        # 换回原手性的共轭
        except Exception:
            pass
    Rf = Rc @ R_B[None]                                    # 翻面 = 原样绕 rest 翻轴 180°
    Rb = Rm @ R_B[None]                                    # 都翻
    R_med = rot_median(np.where(np.isfinite(Rc), Rc, np.nan))

    cands = {"orig": Rc, "mirror": Rm, "flip": Rf, "both": Rb, "median": np.broadcast_to(R_med, (T, 3, 3))}
    names = list(cands)

    # 重投影项（可选，RTMW 2D 点；hand43+2）
    rp = np.zeros((T, 5))
    if rtmw is not None:
        pts, cf = rtmw["pts"], rtmw["conf"]                # (T,2,21,2)/(T,2,21)
        for t in range(T):
            if not np.isfinite(Rc[t]).all():
                continue
            row = []
            for nm in names:
                R = cands[nm][t]
                if not np.isfinite(R).all():
                    row.append(np.nan)
                    continue
                P3 = (mano.rest @ R.T) + Jc[t][0]
                row.append(rtmw_rp_loss(P3, pts[t, 0], cf[t, 0], focal, cx, cy))
            row = np.asarray(row)
            if np.isfinite(row).any():
                row = row - np.nanmin(row)                 # 中心化：只改相对排序
                row[np.isnan(row)] = 0.0
                rp[t] = row

    # SAM 3D 证据（可选，第二个测量来源；hand43+3）：候选 21 点（腕对齐 SAM 点）
    # vs SAM 21 点的 Huber 距离（米→mm），与 rp 相加
    if sam is not None:
        spts = sam["pts"]                                  # (T,21,3) 相机系
        for t in range(T):
            if not np.isfinite(Rc[t]).all() or not np.isfinite(spts[t]).all():
                continue
            row = []
            for nm in names:
                R = cands[nm][t]
                if not np.isfinite(R).all():
                    row.append(np.nan)
                    continue
                P3 = (mano.rest @ R.T) + Jc[t][0]
                S = spts[t] - spts[t][0:1] + Jc[t][0]      # SAM 点腕对齐
                d = np.linalg.norm(P3 - S, axis=-1)
                row.append(float(np.sqrt(np.mean(np.minimum(d, 0.05) ** 2))) * 1000.0)  # mm
            row = np.asarray(row)
            if np.isfinite(row).any():
                row = row - np.nanmin(row)
                row[np.isnan(row)] = 0.0
                rp[t] = rp[t] + 0.4 * row                  # 与 2D 投影项同量级加权

    # Viterbi：状态代价 = 帧间连续（相对前一帧所选假设的转动）+ 重投影
    SIG = {"orig": sigma_v, "mirror": sigma_v, "flip": sigma_v, "both": sigma_v, "median": 20.0}
    BIAS = {"orig": 0.0, "mirror": 0.2, "flip": 0.2, "both": 0.4, "median": 0.3}
    INF = 1e6
    cost = np.full((T, 5), INF)
    back = np.zeros((T, 5), int)
    for i, nm in enumerate(names):
        for t in range(T):
            if not np.isfinite(cands[nm][t]).all():
                continue
            if nm == "median" and np.isfinite(Rc[t]).all():
                continue    # 「全段中位」只是兜底：4 个几何假设都不可用（HaMeR 真坏帧）才允许
            cost[t, i] = BIAS[nm] + rp[t, i]
    trans = np.zeros((5, 5))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            # 同假设间：转动代价（median 到别处 = 一次切换惩罚）
            trans[i, j] = 0.0 if i == j else 1.0
    # 首帧
    dp = cost[0].copy()
    for t in range(1, T):
        nd = np.full(5, INF)
        nb = np.zeros(5, int)
        for j in range(5):
            if cost[t, j] >= INF:
                continue
            for i in range(5):
                if dp[i] >= INF:
                    continue
                step = 0.0
                if i == j and names[j] != "median":
                    D = cands[names[j]][t].T @ cands[names[j]][t - 1]
                    if np.isfinite(D).all():
                        step = min(rot_angle_deg(D) / SIG[names[j]], 6.0)
                else:
                    step = 0.5 if i != j else 0.0          # 切换假设付固定代价
                c = dp[i] + step + trans[i, j] * 0.5
                if c < nd[j]:
                    nd[j], nb[j] = c, i
        dp, back[t] = nd, nb
    path = np.zeros(T, int)
    path[-1] = int(np.argmin(dp))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    R0 = np.stack([cands[names[path[t]]][t] for t in range(T)])
    conf = np.array([1.0 if np.isfinite(R0[t]).all() else 0.0 for t in range(T)])
    return R0, path, conf, np.asarray(scales, float)


def rot_angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--rtmw-dir", default=None)
    ap.add_argument("--sam-dir", default=None, help="SAM 3D Body 输出目录（hand43+3）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mano = HM.Mano(os.environ.get("HAND43_MANO"))
    man = json.load(open(a.manifest, encoding="utf-8"))
    entries = man["entries"] if isinstance(man, dict) else man
    # 按 (seq, hand) 分组为"段"（labels 版 manifest 无 variant 字段，全部当 orig）
    segs = {}
    for e in entries:
        if e.get("variant", "orig") != "orig":
            continue
        segs.setdefault((e["seq"], e["hand"]), []).append(e)
    for (seq, hand), es in sorted(segs.items()):
        es.sort(key=lambda e: e["frame"])
        segname = "%s__%s" % (seq, hand)
        ham = np.load(os.path.join(a.pred_dir, "hamer_%s.npz" % segname), allow_pickle=True)
        raw = np.full((len(es), 21, 3), np.nan)
        jmap = {int(m["i"]): j for j, m in zip(ham["joints"], ham["meta"])}
        for t, e in enumerate(es):
            if e["frame"] in jmap:
                raw[t] = jmap[e["frame"]]
        rtmw = None
        if a.rtmw_dir:
            p = os.path.join(a.rtmw_dir, "rtmw_%s_%s.npz" % (seq, hand))
            if os.path.exists(p):
                rtmw = dict(np.load(p, allow_pickle=True))
        sam = None
        if a.sam_dir:
            p = os.path.join(a.sam_dir, "sam_%s.npz" % segname)
            if os.path.exists(p):
                d = np.load(p, allow_pickle=True)
                pts = np.full((len(es), 21, 3), np.nan)
                smap = {int(m["i"]): k[21:42] for k, m in zip(d["kpts70"], d["meta"])}
                for t, e in enumerate(es):
                    if e["frame"] in smap:
                        pts[t] = smap[e["frame"]]
                sam = {"pts": pts}
        focal = float(man.get("focal", 616.64))
        W, H = int(man.get("width", 640)), int(man.get("height", 480))
        R0, st, cf, scales = track_one(mano, raw, man.get("fps", 30.0), focal, W / 2, H / 2, W, H,
                               rtmw=rtmw, sam=sam)
        sc = np.nanmedian(scales) if np.isfinite(scales).any() else 1.0
        # mano.rest 是 MANO16+5 顺序（16 关节 + 5 指尖），必须还原成 OpenPose 21 顺序再输出
        # （原版 hand43_mano.forward 里最后一步就是 [OP_FROM_MANO]）；腕点不参与尺度乘。
        J = np.stack([(mano.rest @ R0[t].T)[HM.OP_FROM_MANO] * sc
                      + (raw[t][0] if np.isfinite(raw[t]).all() else 0.0)
                      for t in range(len(raw))])
        meta = [{"i": e["frame"], "k": 1} for e in es]
        np.savez_compressed(os.path.join(a.out, "pred_hand43_%s.npz" % segname),
                            joints=J, R0=R0, state=st, conf=cf, meta=np.asarray(meta, object))
        print("  %s: state 占比 %s" % (segname,
              [round(float((st == i).mean()), 2) for i in range(5)]), flush=True)


if __name__ == "__main__":
    main()
