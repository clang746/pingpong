# -*- coding: utf-8 -*-
"""hum40_exam_score · 任务-043 第 4 步：DexYCB 有真值考试评分（labels 版）。

输入：
  <root>/gt.npz                prep 产物：joints (N,21,3) 真值21点相机系（labels_*.npz 的
                               joint_3d）、uv (N,21,2)、R0_gt (N,3,3)（ik(joint_3d) 掌部朝向）、
                               hand_px、seq/frame/hand/img/box
  <root>/pred/hamer/hamer_<seq>__<hand>.npz   HaMeR 推理（run_hamer_exam）：
                               joints (N,21,3) 腕相对米制、global_orient (N,3,3)、meta [{i,k}]
  <root>/pred/sam_dexycb/sam_<seq>__<hand>.npz  SAM 3D Body 推理（run_sam13）：
                               kpts70 (N,70,3)、global_rot (N,3,3)、meta [{i,k}]（手=右[21:42]）
  <root>/pred/selfsup/…        11-11 自监督版 apply 的输出（格式同 hamer；缺则缺列）

7 版本（任务单）：原始 HaMeR 逐帧 / 只平滑 / 整段中位姿态 / 11-11 自监督版 /
hand43 / hand43+2(RTMW——DexYCB 特写图 RTMW 检测不到人，如实缺列) / hand43+3(SAM)。

指标：朝向误差中位/p90（R_pred vs R0_gt，labels 的 21 点/MANO 参数都是该相机系，直接比）、
掌面法向正确率（R @ n_rest）、手长相对误差（2D）、假设混淆矩阵与上界（hand43 系
state 0–4 vs 真值最近假设）、fast 组峰值角速度保留率（真值转角 ×FAST_STEP 已含在抽帧差里）。
用法：python hum40_exam_score.py <exam44/prep 目录>
"""

import glob
import io
import json
import os
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hand43_mano as HM  # noqa: E402

J_WRIST, J_MID_MCP = 0, 9
M_REFLECT = np.diag([-1.0, 1.0, 1.0])


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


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


def load_hamer(path):
    """hamer npz → {variant: {frame: (J21 腕相对, R0)}}。变体从 names 后缀（_orig/_blur/_fast）。"""
    d = np.load(path, allow_pickle=True)
    J, R, meta, names = d["joints"], d["global_orient"], d["meta"], d["names"]
    out = {}
    for n in range(len(meta)):
        stem = str(names[n])
        variant = "orig"
        for v in ("blur", "fast"):
            if stem.endswith("_" + v):
                variant = v
        out.setdefault(variant, {})[int(meta[n]["i"])] = (np.asarray(J[n], float), np.asarray(R[n], float))
    return out


def load_sam(path):
    """sam npz → {variant: {frame: (手21点=kpts70[21:42] 右, R0=global_rot axis-angle→矩阵)}}。"""
    d = np.load(path, allow_pickle=True)
    out = {}
    for n in range(len(d["meta"])):
        stem = str(d["names"][n])
        variant = "orig"
        for v in ("blur", "fast"):
            if stem.endswith("_" + v):
                variant = v
        k70 = np.asarray(d["kpts70"][n], float)
        gr = np.asarray(d["global_rot"][n], float).reshape(-1)[:3]
        th = np.linalg.norm(gr)
        R0 = np.eye(3) if th < 1e-9 else (
            np.eye(3) + np.sin(th) * np.array([[0,-gr[2],gr[1]],[gr[2],0,-gr[0]],[-gr[1],gr[0],0]])
            + (1-np.cos(th)) * (np.array([[0,-gr[2],gr[1]],[gr[2],0,-gr[0]],[-gr[1],gr[0],0]]) @ np.array([[0,-gr[2],gr[1]],[gr[2],0,-gr[0]],[-gr[1],gr[0],0]])))
        out.setdefault(variant, {})[int(d["meta"][n]["i"])] = (k70[21:42], R0.T)  # SAM global_rot 实测为逆方向（朝向误差 ~180°），取转置
    return out


def smooth_R(R, win=3):
    """旋转滑动平均（chordal：邻域平均后 SVD 正交化）。"""
    T = len(R)
    out = R.copy()
    for t in range(T):
        lo, hi = max(0, t - win), min(T, t + win + 1)
        fin = [s for s in range(lo, hi) if np.isfinite(R[s]).all()]
        if not fin:
            continue
        M = np.mean(R[fin], axis=0)
        U, _, Vt = np.linalg.svd(M)
        out[t] = U @ Vt
    return out


def score_one(gt_map, pr_map, n_rest):
    """gt_map {frame:(J3,R0_gt,hand_px)}，pr_map {frame:(J21 or None, R0 or None)}。"""
    err, ok_n, len_e = [], [], []
    for f, (J3g, R0g, hpx) in gt_map.items():
        if f not in pr_map:
            continue
        Jp, Rp = pr_map[f]
        if Rp is not None and np.isfinite(Rp).all():
            err.append(rot_angle_deg(Rp.T @ R0g))
            ok_n.append(float(np.dot(Rp @ n_rest, R0g @ n_rest)) > 0)
        if Jp is not None and np.isfinite(Jp).all():
            gt_len_2d = hpx
            pred_len_px = np.linalg.norm(Jp[J_MID_MCP] - Jp[J_WRIST]) * hpx / max(
                np.linalg.norm(J3g[J_MID_MCP] - J3g[J_WRIST]), 1e-9)
            len_e.append(abs(pred_len_px - gt_len_2d) / max(gt_len_2d, 1e-9))
    err = np.asarray(err)
    return dict(朝向中位=round(float(np.median(err)), 1) if len(err) else None,
                朝向p90=round(float(np.percentile(err, 90)), 1) if len(err) else None,
                法向正确率=round(float(np.mean(ok_n)), 3) if ok_n else None,
                手长误差=round(float(np.median(len_e)), 3) if len_e else None,
                n=len(err))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    gt_npz = np.load(os.path.join(root, "gt.npz"), allow_pickle=True)
    man = json.load(open(os.path.join(root, "manifest.json"), encoding="utf-8"))
    fast_step = int(man.get("fast_step", 4))
    mano = HM.Mano(os.environ.get("HAND43_MANO"))
    n_rest = mano.n_rest

    seqs = sorted(set(str(x) for x in gt_npz["seq"]))
    print("序列:", seqs, " GT 帧:", len(gt_npz["seq"]))

    # 组装 gt：{seq: {frame: (J3, R0_gt, hand_px)}}
    GT = {s: {} for s in seqs}
    for n in range(len(gt_npz["seq"])):
        s = str(gt_npz["seq"][n])
        GT[s][int(gt_npz["frame"][n])] = (
            np.asarray(gt_npz["joints"][n], float),
            np.asarray(gt_npz["R0_gt"][n], float),
            float(gt_npz["hand_px"][n]))

    # 版本 → {variant: {seq: {frame: pred}}}（统一约定）
    versions = {}
    for tag, cn, loader in [("hamer", "原始HaMeR逐帧", load_hamer),
                            ("selfsup", "11-11自监督版", load_hamer),
                            ("sam_dexycb", "SAM3DBody", load_sam)]:
        d = {}
        for s in seqs:
            p = os.path.join(root, "pred", tag, "hamer_%s__right.npz" % s)
            p2 = os.path.join(root, "pred", tag, "sam_%s__right.npz" % s)
            per = None
            if os.path.exists(p):
                per = loader(p)
            elif os.path.exists(p2):
                per = loader(p2)
            if per:
                for var, m in per.items():
                    d.setdefault(var, {})[s] = m
        versions[cn] = d

    # 只平滑 / 整段中位姿态 在 hamer 逐帧基础上变换（每变体独立）
    if versions["原始HaMeR逐帧"]:
        vs, vm = {}, {}
        for var, per_seq in versions["原始HaMeR逐帧"].items():
            for s, m in per_seq.items():
                fs = sorted(m)
                sm = {f: m[f] for f in fs}
                Rs = np.stack([m[f][1] if m[f][1] is not None and np.isfinite(m[f][1]).all()
                               else np.full((3, 3), np.nan) for f in fs])
                Rs2 = smooth_R(Rs)
                for j, f in enumerate(fs):
                    sm[f] = (m[f][0], Rs2[j])
                vs.setdefault(var, {})[s] = sm
                fin = Rs[np.isfinite(Rs).all(axis=(1, 2))]
                med = rot_median(fin) if len(fin) else np.eye(3)
                vm.setdefault(var, {})[s] = {f: (m[f][0], med) for f in fs}
        versions["只平滑"] = vs
        versions["整段中位姿态"] = vm

    # hand43 系（orig 跟踪；fast=按帧号映射 orig 结果）
    def load_hand43(path):
        d = np.load(path, allow_pickle=True)
        J, R, meta = d["joints"], d["R0"], d["meta"]
        out = {}
        for n in range(len(meta)):
            out[int(meta[n]["i"])] = (np.asarray(J[n], float), np.asarray(R[n], float))
        return out
    for tag, cn in [("hand43", "hand43"), ("hand43_3", "hand43+SAM")]:
        d = {}
        for s in seqs:
            p = os.path.join(root, "pred", tag, "pred_hand43_%s__right.npz" % s)
            if not os.path.exists(p):
                continue
            d.setdefault("orig", {})[s] = load_hand43(p)
        versions[cn] = d

    hdr = ["变体", "版本", "朝向中位", "朝向p90", "法向正确率", "手长误差", "n"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for cn, d in versions.items():
        if not d:
            print("| - | %s | （缺列） |" % cn)
            continue
        for var in sorted(d.keys()):
            gt_all, pr_all = {}, {}
            for s, m in d[var].items():
                gt_all.update(GT.get(s, {}))
                pr_all.update(m)
            r = score_one(gt_all, pr_all, n_rest)
            print("| %s | %s | %s | %s | %s | %s | %s |" % (
                var, cn, r["朝向中位"], r["朝向p90"], r["法向正确率"], r["手长误差"], r["n"]))

    # fast 组峰值角速度保留率（有 hamer 逐帧时算；hand43 用 orig 跟踪按帧号映射）
    print("\nfast 组峰值角速度保留率（抽帧重排 ×FAST_STEP=%d，相邻保留帧真值转角已 ×4）：")
    for cn in ("原始HaMeR逐帧", "hand43", "hand43+SAM"):
        if cn not in versions or not versions[cn] or "orig" not in versions[cn]:
            continue
        for s, var_map in versions[cn]["orig"].items():
            if not var_map:
                continue
            gt_map = GT.get(s, {})
            fs = sorted(f for f in var_map if f in gt_map)
            fs = fs[::fast_step]
            if len(fs) < 5:
                continue
            ag, ap = [], []
            for i in range(1, len(fs)):
                Rg = gt_map[fs[i]][1]; Rg0 = gt_map[fs[i - 1]][1]
                Rp = var_map[fs[i]][1]; Rp0 = var_map[fs[i - 1]][1]
                if np.isfinite(Rp).all() and np.isfinite(Rp0).all():
                    ag.append(rot_angle_deg(Rg.T @ Rg0))
                    ap.append(rot_angle_deg(Rp.T @ Rp0))
            if ag:
                print("  %s/%s: %.2f（pred 峰 %.0f°/帧 vs gt 峰 %.0f°/帧）" % (
                    s, cn, np.max(ap) / max(np.max(ag), 1e-9), np.max(ap), np.max(ag)))

    print("\n缺列说明：hand43 系列待服务器 hand43_exam 跑完；hand43+2(RTMW) 在 DexYCB "
          "特写图上检测不到人（实测），如实缺列；11-11 自监督版待 hum040_train 的 apply。")


if __name__ == "__main__":
    main()
