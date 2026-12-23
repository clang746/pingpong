# -*- coding: utf-8 -*-
"""任务-047 第二轮：把「上体速度项一刀切 0」换成「按每帧每个关节自己多快决定压多少」。

第一轮的问题不是峰没保住，而是**静止时也更抖了**（负责人用 hum47_jitter_check.py 量出来的：
握拍臂静止加速 +27%、之字形 +41%，腿静止 +35%）。这一轮改成：

    w_vel(t, j) = w_vel_旧 × 1 / (1 + (s(t,j) / s0)²)
    s(t,j)      = ‖F[t+1, j] − F[t, j]‖ × fps     （先 3 帧中值、再 5 帧滑动平均，去掉单帧尖峰）

- 甩得快（s ≫ s0）→ 权重趋近 0，和第一轮一样不往"不动"拉，峰保得住；
- 不动（s ≪ s0）→ 权重趋近旧值 0.8，和旧 H 一样去抖。

腿和髋用同一条规则、各自用自己的 s（第一轮 W_VEL_LEG 特殊处理去掉）。
锚点、伸展还原照第一轮保留。

==================================================================
判定口径（看结果之前写死，11-14；全部用 hum47_jitter_check.py --new <目录> 的输出）
------------------------------------------------------------------
A 真实性（优先）：peak ≥ 0.97；伸展落差 amp ≥ 0.97；最外侧往回收 short_cm ≤ 0.3 cm
B 静止时不抖：四个部位的 acc_*_静 / zig_*_静，中位涨幅都 ≤ +10%（相对旧 H）
C 挥拍时：握拍臂 acc 允许涨（本来就是真动作被找回来）；握拍臂 zig、另外三部位的 acc/zig，
          中位涨幅 ≤ +10%
D 原有指标：重投影不变差 > 1 px；骨长/限位/反关节不增加；ankle_max_clean 涨幅 ≤ 10%
A 与 B/C 冲突时 **A 优先**（用户：真实性更重要），没压下去就照实写差多少，不为过线调参。

==================================================================
变体（--variant）
------------------------------------------------------------------
  a_upperfree  只"上体不压速度"（腿 0.8 照旧），不加锚点、不做伸展还原    —— 第 0 步拆分
  b_anchor     只加锚点（速度项照旧 0.8，不放开上体）                      —— 第 0 步拆分
  c_restore    只做伸展还原（直接作用在旧 H 上）                          —— 第 0 步拆分
  r1           第一轮完整方案（上体 0 + 锚点 + 伸展还原），用来对齐
  velmap       第二轮：上面的分段权重 + 锚点 + 伸展还原（--s0 指定）

用法：
  python analysis/hum47_fit_r2.py --variant a_upperfree,b_anchor,c_restore --all --out-root E:/pingpong_data/_wb_047/r2_step0 --jobs 2
  python analysis/hum47_fit_r2.py --variant velmap --s0 0.8 --all --out-npz E:/pingpong_data/_wb_047/pz_r2 --jobs 2
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hum40_contact as C                      # noqa: E402
import hum40_fit as F                          # noqa: E402
import hum40_smooth as S                       # noqa: E402
import hum40_swivel as SW                      # noqa: E402
import hum47_baseline as BL                    # noqa: E402
import hum47_fit_extrema as HE                 # noqa: E402

NPZ = r"E:/pingpong_data/_wb_040/npz"
PNP = r"E:/pingpong_data/_wb_011/session_pnp.json"
OLD_H = r"E:/pingpong_data/_wb_040/npz"
R1 = r"E:/pingpong_data/_wb_047/pz"

# 速度权重的形状参数（写死；s0 用命令行扫）
VEL_MED = 3          # 3 帧中值
VEL_SMOOTH = 5       # 5 帧滑动平均


def vel_weights(Xf, s0, fps, w_old):
    """(N-1, NJ) 的逐帧逐关节速度权重。s 用 F 的原始速度（先中值再平滑）。"""
    d = np.linalg.norm(np.diff(Xf, axis=0), axis=-1) * float(fps)      # (N-1, NJ) m/s
    s = median_filter(d, size=(VEL_MED, 1), mode="nearest")
    s = uniform_filter1d(s, size=VEL_SMOOTH, axis=0, mode="nearest")
    w = w_old / (1.0 + (s / float(s0)) ** 2)
    return w, s


def make_blocks_velmap(s0, anchors, k, fps, w_old):
    def blocks(X, Xf, w2, w3, L, sess, kp, image_hw, scale2, ground_z, a_h, planted, cfg):
        base = F._blocks(X, Xf, w2, w3, L, sess, kp, image_hw, scale2, ground_z, a_h, planted, cfg)
        Xr = np.asarray(X).reshape(-1, F.NJ, 3)
        extra = []
        if anchors:
            extra.append(HE._anchor_rows(Xr, anchors, k))
        if s0 and s0 > 0:
            w, _ = vel_weights(Xf, s0, fps, w_old)
            extra.append((w[..., None] * (Xr[1:] - Xr[:-1])).ravel())
        return np.concatenate([base] + extra) if extra else base
    return blocks


def make_sparsity_velmap(N, cfg, anchors, k, s0):
    base = F._sparsity(N, cfg)
    nv = N * F.NJ * 3
    off0 = base.shape[0]
    rows, cols, off = [], [], off0
    if anchors:
        for cc in HE._anchor_cols(N, anchors, k):
            rows.append(np.repeat(off, len(cc)))
            cols.append(np.asarray(cc))
            off += 1
    if s0 and s0 > 0:
        for t in range(N - 1):
            rows.append(np.repeat(np.arange(off, off + 51), 2))
            cols.append(np.stack([np.arange(t * 51, t * 51 + 51),
                                  np.arange(t * 51 + 51, t * 51 + 102)], axis=1).reshape(-1))
            off += 51
    if not rows:
        return base
    extra = sp.coo_matrix((np.ones(len(np.concatenate(rows)), np.int8),
                           (np.concatenate(rows) - off0, np.concatenate(cols))),
                          shape=(off - off0, nv)).tocsr()
    return sp.vstack([base, extra]).tocsr()


def fit_velmap(Xf, kp2d, sess, cfg, s0, anchors, k, fps, w_old, planted=None, ground_z=0.0,
               a_h=None, image_hw=(720, 1280), verbose=False):
    g = cfg["fit"]
    N = len(Xf)
    L = S.bone_lengths(Xf)
    a_h = np.array([0.06, 0.06]) if a_h is None else np.asarray(a_h, np.float64)
    kp = np.asarray(kp2d, np.float64)
    if sess is not None:
        depth = max(float(np.asarray(sess.get("t", [0, 0, 5])).reshape(3)[2]), 1.0)
        scale2 = depth / float(sess["focal"]) * g["w_2d"]
    else:
        scale2 = 0.005
    blocks = make_blocks_velmap(s0, anchors, k, fps, w_old)
    spm = make_sparsity_velmap(N, cfg, anchors, k, s0)
    X = Xf.copy()
    rounds, hist = 0, []
    for _ in range(g["max_rounds"]):
        rounds += 1
        w2 = F.confidence(X, kp, cfg)
        w3 = g["w_prior"] * (0.35 + 0.65 * w2)
        before = X.copy()
        r = least_squares(blocks, X.ravel(),
                          args=(Xf, w2, w3, L, sess, kp, image_hw, scale2, ground_z, a_h, planted, cfg),
                          jac_sparsity=spm, method="trf", loss="soft_l1",
                          f_scale=g["f_scale"], max_nfev=g["max_nfev"], verbose=0)
        X = r.x.reshape(N, F.NJ, 3)
        moved = float(np.abs(X - before).max()) * 100
        hist.append(round(moved, 3))
        if verbose:
            print("      轮 %d：最大改动 %.2f cm（nfev %d）" % (rounds, moved, r.nfev), flush=True)
        if moved < g["tol_cm"]:
            break
    X = S.rigid_rebuild(X, Xf, L)
    X = F._fix_hinges(X, cfg)
    X = F._lift_to_ground(X, ground_z, a_h)
    X, sw_info = SW.apply(X, cfg, L=L)
    info = F._diag(X, Xf, kp, sess, cfg, ground_z, a_h, rounds, hist, image_hw)
    info["swivel"] = sw_info
    info["anchors"] = len(anchors) if anchors else 0
    info["s0"] = s0
    return X, info


def save_h(out_dir, name, g, Yc, info, method, extra_settings=None):
    st2 = dict(g["st"])
    st2["H"] = {"cfg": method, "diag": info, "input": "F",
                "planted_used": g["planted"].astype(np.uint8).tolist()}
    if extra_settings:
        st2["H"].update(extra_settings)
    np.savez_compressed(
        os.path.join(out_dir, "H_%s.npz" % name),
        frames=np.asarray(g["d"]["frames"]), t=np.asarray(g["d"]["t"]),
        fps=np.float64(g["d"]["fps"]), planted=np.asarray(g["d"]["planted"]),
        joints_cam=Yc.astype(np.float32), kp2d=g["kp"].astype(np.float32),
        bbx_xyxy=np.asarray(g["d"]["bbx_xyxy"]), track_id=np.int64(g["d"]["track_id"]),
        method=np.str_(method), settings=json.dumps(st2, ensure_ascii=False))


def run_one(name, variant, pnp, s0, out_npz, out_root=None):
    g = HE.load_seg(name, pnp)
    cfg, Xf = g["cfg"], g["Xw"]
    kk = 1
    fps = float(g["d"]["fps"])
    t0 = time.time()
    info, Yc, method = {}, None, variant

    if variant == "a_upperfree":
        cfg["fit"]["w_vel"] = 0.0
        Y, info = HE.fit_ext(Xf, g["kp"], g["sess"], cfg, planted=g["planted"], ground_z=g["gz"],
                             a_h=g["ah"], image_hw=g["hw"], anchors=None, k=kk, vel_legs=0.8)
        Yc = C.world_to_cam(Y, g["R"], g["t"])
        method = "H_hum47_r2_a"
    elif variant == "b_anchor":
        anchors = []
        for k in (0, 1):
            anchors += [(k,) + a for a in HE.anchors_from_F(Xf, k, fps=fps)]
        anc = [a[1:] for a in anchors if a[0] == kk]
        Y, info = HE.fit_ext(Xf, g["kp"], g["sess"], cfg, planted=g["planted"], ground_z=g["gz"],
                             a_h=g["ah"], image_hw=g["hw"], anchors=anc, k=kk, vel_legs=0.0)
        Yc = C.world_to_cam(Y, g["R"], g["t"])
        method = "H_hum47_r2_b"
    elif variant == "c_restore":
        d = np.load(os.path.join(OLD_H, "H_%s.npz" % name), allow_pickle=True)
        Yold = C.cam_to_world(np.asarray(d["joints_cam"], np.float64), g["R"], g["t"])
        Y2, rinfo = HE.restore_extension(Yold, Xf, k=kk)
        Y2 = F._fix_hinges(Y2, cfg)
        Yc = C.world_to_cam(Y2, g["R"], g["t"])
        info = {"restore": rinfo, "anchors": 0}
        method = "H_hum47_r2_c"
    elif variant in ("r1", "velmap"):
        anchors = []
        for k in (0, 1):
            anchors += [(k,) + a for a in HE.anchors_from_F(Xf, k, fps=fps)]
        anc = [a[1:] for a in anchors if a[0] == kk]
        if variant == "r1":
            cfg["fit"]["w_vel"] = 0.0
            Y, info = HE.fit_ext(Xf, g["kp"], g["sess"], cfg, planted=g["planted"], ground_z=g["gz"],
                                 a_h=g["ah"], image_hw=g["hw"], anchors=anc, k=kk, vel_legs=0.8)
        else:
            w_old = float(cfg["fit"]["w_vel"])   # 原始的 0.8，必须在置 0 之前取
            cfg["fit"]["w_vel"] = 0.0            # 基础残差里不再一刀切；权重由 velmap 自己加
            Y, info = fit_velmap(Xf, g["kp"], g["sess"], cfg, s0, anc, kk, fps, w_old,
                                 planted=g["planted"], ground_z=g["gz"], a_h=g["ah"],
                                 image_hw=g["hw"], verbose=os.environ.get("H47_VERBOSE") == "1")
        Y2, rinfo = HE.restore_extension(Y, Xf, k=kk)
        Y2 = F._fix_hinges(Y2, cfg)
        Yc = C.world_to_cam(Y2, g["R"], g["t"])
        info["restore"] = rinfo
        method = "H_hum47_r2_r1" if variant == "r1" else "H_hum47_velmap_s%.2f" % s0
    else:
        raise SystemExit("未知变体 %s" % variant)

    met = HE.metrics(g, Yc)
    met.update(variant=variant, seg=name, seconds=round(time.time() - t0, 1), s0=s0,
               anchors=info.get("anchors", 0), bone_all_mm=info.get("bone_err_all_mm", float("nan")),
               limit_viol=info.get("limit_violations", -1), bend_viol=info.get("bend_violations", -1),
               reproj_px=info.get("reproj_med_px", float("nan")),
               all_p95_clean=info.get("all_p95_clean_after", float("nan")),
               ankle_max_clean=info.get("ankle_max_clean_after", float("nan")),
               all_p95=info.get("jump_after", {"all": [0, float("nan")]})["all"][1],
               move_max_cm=info.get("move_max_cm", float("nan")),
               restore_max_cm=(info.get("restore") or {}).get("max_cm", 0.0))

    dst = None
    if out_npz and variant in ("velmap", "r1"):
        dst = out_npz
    elif out_root:
        dst = os.path.join(out_root, ("%s_s%.2f" % (variant, s0)) if variant == "velmap" else variant)
    if dst:
        os.makedirs(dst, exist_ok=True)
        save_h(dst, name, g, Yc, info, method,
               {"s0": s0} if variant == "velmap" else None)
    return met


def _worker(args):
    name, variant, s0, out_npz, out_root = args
    pnp = json.load(open(PNP, encoding="utf-8"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return run_one(name, variant, pnp, s0, out_npz, out_root)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return dict(seg=name, variant=variant, error=str(e))


def _short(seg):
    return seg[6:] if seg.startswith("hum40_") else seg


def _fmt(r):
    if "error" in r:
        return "%-22s %-12s ERROR %s" % (_short(r["seg"]), r["variant"], r["error"][:70])
    return ("%-22s %-12s s0=%.2f 3D %.2f(稳健 %.2f) | 2D %.2f | 转折 %5.1f%% (n=%d) | 幅度 %.2f | "
            "骨长 %.1fmm | 限位 %d | 反关节 %d | 重投影 %.2f | 跳变p95 %.2f | 还原 %.1fcm | %.0fs") % (
        _short(r["seg"]), r["variant"], r.get("s0", 0), r["v3_ratio"], r.get("v3_ratio_robust", float("nan")),
        r["v2_ratio"], 100 * r["ret_med"], r["ret_n"], r["amp_ratio"], r["bone_all_mm"],
        r["limit_viol"], r["bend_viol"], r["reproj_px"], r["all_p95"], r.get("restore_max_cm", 0.0),
        r["seconds"])


def _append_csv(r, path):
    import csv
    if "error" in r:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    keys = ["seg", "variant", "s0", "v3_ratio", "v3_ratio_robust", "v2_ratio", "ret_med", "ret_n",
            "amp_ratio", "seconds", "anchors", "bone_all_mm", "limit_viol", "bend_viol", "reproj_px",
            "all_p95_clean", "ankle_max_clean", "all_p95", "move_max_cm", "restore_max_cm"]
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="velmap")
    ap.add_argument("--s0", type=float, default=0.8)
    ap.add_argument("--segs", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out-npz", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--csv", default=r"E:/pingpong_data/_wb_047/r2.csv")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    names = a.segs or sorted(os.path.basename(p)[2:-4] for p in glob.glob(os.path.join(NPZ, "F_hum40_*.npz")))
    names = [n[2:] if n[:2] in ("F_", "H_") else n for n in names]
    names = [n if n.startswith("hum40_") else "hum40_" + n for n in names]   # 允许只写 v71_0_89
    if a.all:
        names = sorted(set(names) & set(os.path.basename(p)[2:-4]
                                        for p in glob.glob(os.path.join(NPZ, "H_hum40_*.npz"))))
    if a.out_npz:
        os.makedirs(a.out_npz, exist_ok=True)
    variants = a.variant.split(",")
    jobs = [(n, v, a.s0, a.out_npz, a.out_root) for v in variants for n in names]
    print("共 %d 个任务（%d 段 × %d 变体），并行 %d，s0=%s"
          % (len(jobs), len(names), len(variants), a.jobs, a.s0), flush=True)
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            for r in pool.imap_unordered(_worker, jobs):
                print(_fmt(r), flush=True)
                _append_csv(r, a.csv)
    else:
        for j in jobs:
            r = _worker(j)
            print(_fmt(r), flush=True)
            _append_csv(r, a.csv)
    print("R2_OK")


if __name__ == "__main__":
    main()
