# -*- coding: utf-8 -*-
"""任务-047：H 档保极值拟合（+ 消融开关）。

背景：`hum40_fit._blocks` 里有 `w_vel * (X[1:]-X[:-1])`，罚的是**速度本身**——
每一帧都被往"不动"拉，快的地方压得最多，伸出去最远的地方往回收。
本模块做两件事：

1. **消融**（`--variant`）：w_vel=0 / w_vel=0+三阶(加加速度) / w_angvel=0 / 现状
2. **保极值**（`--variant extrema`）：在输入 F 上找真转折点（腕的 x/y/z、肩→腕伸展距离、肘角），
   每个转折点的目标值用 F 的 ±3 帧加权二次拟合给出；在整段拟合里把这几帧**钉住**
   （强约束，权重远大于平滑项），转折点之间照常去抖。不需要知道哪一帧在挥拍。

判定口径（看结果前写死，11-13）：
   A. 3D 腕速度峰 H/F 中位 ≥ 0.95、最差段 ≥ 0.80（`p99` 版同时报，防止单帧尖峰骗人）
   B. 伸展转折点保留中位 ≥ 97%
   C. 质量不退化：all_p95_clean / ankle_max_clean / 跳变 p95 涨幅 ≤ 10%；骨长误差、
      限位违例、反关节数不增加；2D 重投影中位不变差 > 1 px
   A/B 与 C 冲突时照实写，不为过线调参。

用法：
  python analysis/hum47_fit_extrema.py --variant base,wvel0,wvel0_jerk,angvel0 --segs H_hum40_v71_0_89 ...
  python analysis/hum47_fit_extrema.py --variant extrema --all --out-npz <DATA_ROOT>/_wb_047/npz
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hum40_contact as C                      # noqa: E402
import hum40_fit as F                          # noqa: E402
import hum40_smooth as S                       # noqa: E402
import hum40_swivel as SW                      # noqa: E402
import hum47_baseline as BL                    # noqa: E402
from scipy.signal import find_peaks            # noqa: E402

NPZ = DATA_ROOT + "/_wb_040/npz"
PNP = DATA_ROOT + "/_wb_011/session_pnp.json"

# 锚点权重（米；角度按 米/度 换算）。可用环境变量扫参，最终值写死回这里。
W_ANCHOR = float(os.environ.get("H47_W_ANCHOR", 6.0))
W_ANCHOR_DEG = float(os.environ.get("H47_W_ANCHOR_DEG", 0.08))
# 只放开上肢：腿和髋仍按原来的速度项压住（踝的逐帧跳变不能被放大）
LEG_JOINTS = [11, 12, 13, 14]
ANKLES = [15, 16]
W_ANKLE = float(os.environ.get("H47_W_ANKLE", 0.0))   # 试过 0.6/2.0，实测压不住踝跳变（见结果文件），默认关
W_VEL_LEG = float(os.environ.get("H47_W_VEL_LEG", 0.8))


# ------------------------------------------------------------------ 锚点
def _quad_target(s, t, half=3):
    """F 在 t 附近的加权二次拟合，返回 t 处的值（不是平滑后的值，是曲线本身的顶点）。"""
    lo, hi = max(0, t - half), min(len(s), t + half + 1)
    x = np.arange(lo, hi, dtype=float) - t
    y = np.asarray(s[lo:hi], float)
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return float(s[t])
    try:
        c = np.polyfit(x[ok], y[ok], 2)
        return float(np.polyval(c, 0.0))
    except Exception:
        return float(s[t])


def anchors_from_F(XF, k, prom=0.03, width=3, k_sigma=3.0, fps=30.0, spd_top=8):
    """在 F 上找转折点 + 速度峰，返回 [(kind, t, target, extra)]。

    kind: 'pos'（腕某方向）/ 'ext'（肩→腕距离）/ 'elb'（肘角）。
    速度峰额外把 t−1/t/t+1 三帧的腕位置也钉住（只钉一个点保不住峰速）。
    """
    out = []
    wr, sh = (BL.WR, BL.SH) if k == 1 else (BL.L_WR, BL.L_SH)
    elb_idx = 2 + k                                    # HINGES: 膝L,膝R,肘L,肘R
    series = []
    for d in range(3):
        series.append(("pos", d, XF[:, wr, d]))
    series.append(("ext", None, np.linalg.norm(XF[:, wr] - XF[:, sh], axis=-1)))
    series.append(("elb", None, F.hinge_angles(XF)[:, elb_idx]))
    for kind, extra, s in series:
        n = np.median(np.abs(np.diff(s))) / 0.6745         # MAD → σ 估计
        p = max(prom, k_sigma * n * 1.0)
        idx_p, _ = find_peaks(s, prominence=p, width=width)
        idx_n, _ = find_peaks(-s, prominence=p, width=width)
        for t in idx_p:
            out.append((kind, int(t), _quad_target(s, int(t)), extra))
        for t in idx_n:
            out.append((kind, int(t), _quad_target(s, int(t)), extra))
    # 速度峰：钉住峰前后各 1 帧的腕位置（三个方向）
    sp = np.linalg.norm(np.diff(XF[:, wr], axis=0), axis=1) * fps
    sig = np.median(np.abs(np.diff(sp))) / 0.6745
    pk, props = find_peaks(sp, prominence=max(0.8, 4.0 * sig), width=width)
    if len(pk):
        order = np.argsort(-props["prominences"])[:spd_top]
        for i in order:
            t = int(pk[i])
            for tt in (t - 1, t, t + 1):
                if 0 <= tt < len(XF):
                    for d in range(3):
                        out.append(("pos", tt, _quad_target(XF[:, wr, d], tt), d))
    return out


def _anchor_rows(X, anchors, k):
    """锚点的残差（米）。"""
    wr, sh = (BL.WR, BL.SH) if k == 1 else (BL.L_WR, BL.L_SH)
    elb_idx = 2 + k
    th = None
    vals = []
    for kind, t, target, extra in anchors:
        if kind == "pos":
            vals.append(W_ANCHOR * (X[t, wr, extra] - target))
        elif kind == "ext":
            vals.append(W_ANCHOR * (np.linalg.norm(X[t, wr] - X[t, sh]) - target))
        else:
            if th is None:
                th = F.hinge_angles(X)
            vals.append(W_ANCHOR_DEG * (th[t, elb_idx] - target))
    return np.asarray(vals, float)


def _anchor_cols(N, anchors, k):
    wr, sh = (BL.WR, BL.SH) if k == 1 else (BL.L_WR, BL.L_SH)
    elb_idx = 2 + k
    hinge = F.HINGES[elb_idx]
    cols = []
    for kind, t, target, extra in anchors:
        if kind == "pos":
            cols.append([t * 51 + wr * 3 + extra])
        elif kind == "ext":
            cols.append([t * 51 + wr * 3 + i for i in range(3)] +
                        [t * 51 + sh * 3 + i for i in range(3)])
        else:
            cols.append([t * 51 + j * 3 + i for j in hinge for i in range(3)])
    return cols


# ------------------------------------------------------------------ 残差
def make_blocks(jerk=0.0, anchors=None, k=1, vel_legs=0.0):
    def blocks(X, Xf, w2, w3, L, sess, kp, image_hw, scale2, ground_z, a_h, planted, cfg):
        base = F._blocks(X, Xf, w2, w3, L, sess, kp, image_hw, scale2, ground_z, a_h, planted, cfg)
        Xr = np.asarray(X).reshape(-1, F.NJ, 3)          # least_squares 传进来的是展平向量
        extra = []
        N = len(Xr)
        if jerk > 0 and N > 3:
            j = Xr[3:] - 3.0 * Xr[2:-1] + 3.0 * Xr[1:-2] - Xr[:-3]
            extra.append((jerk * j).ravel())
        if vel_legs > 0 and N > 1:
            dv = Xr[1:][:, LEG_JOINTS, :] - Xr[:-1][:, LEG_JOINTS, :]
            extra.append((vel_legs * dv).ravel())
            # 踝单独再加一道更强的平滑先验：踝在 13/17 段里根本看不见（膝盖以上），
            # 压它几乎不花 2D 代价，但能挡住"手臂放开把踝带得乱跳"。
            da = Xr[1:][:, ANKLES, :] - Xr[:-1][:, ANKLES, :]
            extra.append((W_ANKLE * da).ravel())
        if anchors:
            extra.append(_anchor_rows(Xr, anchors, k))
        return np.concatenate([base] + extra) if extra else base
    return blocks


def make_sparsity(N, cfg, jerk=0.0, anchors=None, k=1, n_anchor=0, vel_legs=0.0):
    base = F._sparsity(N, cfg)
    nv = N * 51
    off0 = base.shape[0]
    rows, cols = [], []
    off = off0
    if jerk > 0 and N > 3:
        for t in range(N - 3):
            cc = np.concatenate([np.arange((t + q) * 51, (t + q) * 51 + 51) for q in range(4)])
            rows.append(np.repeat(np.arange(off, off + 51), 4))
            cols.append(cc)
            off += 51
    if vel_legs > 0 and N > 1:
        for t in range(N - 1):
            cc = np.concatenate([t * 51 + j * 3 + np.arange(3) for j in LEG_JOINTS] +
                                [(t + 1) * 51 + j * 3 + np.arange(3) for j in LEG_JOINTS])
            rows.append(np.repeat(np.arange(off, off + len(LEG_JOINTS) * 3), 2))
            cols.append(cc)
            off += len(LEG_JOINTS) * 3
            ca = np.concatenate([t * 51 + j * 3 + np.arange(3) for j in ANKLES] +
                                [(t + 1) * 51 + j * 3 + np.arange(3) for j in ANKLES])
            rows.append(np.repeat(np.arange(off, off + len(ANKLES) * 3), 2))
            cols.append(ca)
            off += len(ANKLES) * 3
    if anchors:
        for t, cc in zip(range(n_anchor), _anchor_cols(N, anchors, k)):
            rows.append(np.repeat(off, len(cc)))
            cols.append(np.asarray(cc))
            off += 1
    if not rows:
        return base
    n_extra = off - off0
    extra = sp.coo_matrix((np.ones(len(np.concatenate(rows)), np.int8),
                           (np.concatenate(rows) - off0, np.concatenate(cols))),
                          shape=(n_extra, nv)).tocsr()
    return sp.vstack([base, extra]).tocsr()


def fit_ext(Xf, kp2d, sess, cfg, planted=None, ground_z=0.0, a_h=None,
            image_hw=(720, 1280), anchors=None, jerk=0.0, k=1, vel_legs=0.0, verbose=False):
    """与 hum40_fit.fit 相同，只是残差里多了「加加速度」和「转折点锚」两项。"""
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
    blocks = make_blocks(jerk=jerk, anchors=anchors, k=k, vel_legs=vel_legs)
    spm = make_sparsity(N, cfg, jerk=jerk, anchors=anchors, k=k,
                        n_anchor=len(anchors) if anchors else 0, vel_legs=vel_legs)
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
    info["jerk"] = jerk
    return X, info


# ------------------------------------------------------------------ 伸展还原（保骨长）
def restore_extension(Y, Xf, k=1, prom=0.03, width=3, k_sigma=3.0, sigma_w=2.0, max_cm=8.0):
    """把「伸到最远」的帧还原到 F 的伸展距离：用两骨 IK 改肘角，骨长一点不变。

    只改手腕沿「肩→腕」方向的距离，不改方向、不改肩/肘的骨头长度；
    修正量在时间上按高斯（σ=sigma_w 帧）铺开，避免单帧折角。
    """
    sh, el, wr = (BL.SH, BL.EL, BL.WR) if k == 1 else (BL.L_SH, BL.L_EL, BL.L_WR)
    extF = np.linalg.norm(Xf[:, wr] - Xf[:, sh], axis=-1)
    extH = np.linalg.norm(Y[:, wr] - Y[:, sh], axis=-1)
    n = np.median(np.abs(np.diff(extF))) / 0.6745
    p = max(prom, k_sigma * n)
    pk, _ = find_peaks(extF, prominence=p, width=width)
    pn, _ = find_peaks(-extF, prominence=p, width=width)      # 「收到最近」也算极值
    pk = np.union1d(pk, pn)
    if not len(pk):
        return Y, dict(n_anchor=0, max_cm=0.0, mean_cm=0.0)
    delta = np.zeros(len(Y))
    for t in pk:
        delta[t] = extF[t] - extH[t]
    # 高斯铺开：**核按峰值归一化**（峰上保持 100%，向两侧衰减）——
    # 早先按面积归一化会把峰削到 ~25%，等于没还原。
    rad = int(np.ceil(3 * sigma_w))
    ker = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma_w) ** 2)
    ker = ker / ker.max()
    delta = np.convolve(delta, ker, mode="same")
    delta = np.clip(delta, -max_cm / 100.0, max_cm / 100.0)
    Y2 = Y.copy()
    L1 = np.linalg.norm(Y[:, el] - Y[:, sh], axis=-1)
    L2 = np.linalg.norm(Y[:, wr] - Y[:, el], axis=-1)
    moved = []
    for t in np.where(np.abs(delta) > 1e-4)[0]:
        S, E, Wt = Y2[t, sh], Y2[t, el], Y2[t, wr]
        u = Wt - S
        d0 = np.linalg.norm(u)
        if d0 < 1e-6:
            continue
        u = u / d0
        D = float(np.clip(d0 + delta[t], abs(L1[t] - L2[t]) + 1e-3, L1[t] + L2[t] - 1e-3))
        # 肘在「垂直 u」方向的分量，保持原来的屈肘平面
        v = E - S
        v = v - (v @ u) * u
        nv = np.linalg.norm(v)
        if nv < 1e-6:
            continue
        v = v / nv
        cosS = np.clip((L1[t] ** 2 + D ** 2 - L2[t] ** 2) / (2 * L1[t] * D), -1, 1)
        sinS = np.sqrt(max(0.0, 1 - cosS ** 2))
        E2 = S + L1[t] * (cosS * u + sinS * v)
        W2 = S + D * u
        Y2[t, el] = E2
        Y2[t, wr] = W2
        moved.append(abs(D - d0) * 100)
    info = dict(n_anchor=int(len(pk)), max_cm=float(max(moved) if moved else 0.0),
                mean_cm=float(np.mean(moved) if moved else 0.0))
    return Y2, info


# ------------------------------------------------------------------ 单段驱动
def load_seg(name, pnp):
    d = np.load(os.path.join(NPZ, "F_%s.npz" % name), allow_pickle=True)
    st = json.loads(str(d["settings"]))
    s = pnp[C.session_frame_key(st)]
    R = np.asarray(s["R"])
    t = np.asarray(s["t"]).reshape(3)
    Xw = C.cam_to_world(np.asarray(d["joints_cam"], np.float64), R, t)
    kp = np.asarray(d["kp2d"], np.float64)
    gz = float(st["F"]["ground_z"])
    ah = np.array(st["F"]["diag"]["a_h_cm"]) / 100.0
    hw = (int(st["height"]), int(st["width"]))
    cfg = C.load_cfg()
    pl = np.asarray(d["planted"], bool)
    pl = np.stack([S.deflicker(pl[:, kk], cfg["smooth"]["deadband_run"],
                               pos=Xw[:, C.L_AN if kk == 0 else C.R_AN, :2],
                               max_jump_cm=cfg["smooth"]["deadband_jump_cm"])
                   for kk in range(2)], axis=1)
    return dict(name=name, d=d, st=st, sess=s, R=R, t=t, Xw=Xw, kp=kp, gz=gz, ah=ah,
                hw=hw, cfg=cfg, planted=pl)


def run_one(name, variant, pnp, out_npz=None):
    g = load_seg(name, pnp)
    cfg = g["cfg"]
    Xf = g["Xw"]
    anchors, jerk = None, 0.0
    if variant == "wvel0":
        cfg["fit"]["w_vel"] = 0.0
    elif variant == "wvel0_jerk":
        cfg["fit"]["w_vel"] = 0.0
        cfg["fit"]["w_acc"] = 0.0
        jerk = 0.6                      # 与 w_acc 同量级（三阶差分的量纲比二阶大）
    elif variant == "angvel0":
        cfg["fit"]["w_angvel"] = 0.0
    elif variant == "angacc0":
        cfg["fit"]["w_angacc"] = 0.0
    elif variant == "nosmooth":
        # 上限对照：把所有时域平滑项关掉（只留 2D/骨长/限位/地面/先验）
        for kk in ("w_vel", "w_acc", "w_angvel", "w_angacc"):
            cfg["fit"][kk] = 0.0
    elif variant == "extrema":
        # 保极值：去掉"罚速度本身"，加速度项保留；转折点与速度峰钉住
        cfg["fit"]["w_vel"] = 0.0
        anchors = []
        for k in (0, 1):
            anchors += [(k,) + a for a in anchors_from_F(Xf, k, fps=float(g["d"]["fps"]))]
    elif variant == "extrema_keepvel":
        anchors = []
        for k in (0, 1):
            anchors += [(k,) + a for a in anchors_from_F(Xf, k, fps=float(g["d"]["fps"]))]
    t0 = time.time()
    kk = 1                              # 13 段持拍手都是右手（grip_truth），指标只按右手算一致性
    anc = [a[1:] for a in anchors if a[0] == kk] if anchors else None
    Y, info = fit_ext(Xf, g["kp"], g["sess"], cfg, planted=g["planted"], ground_z=g["gz"],
                      a_h=g["ah"], image_hw=g["hw"], anchors=anc, jerk=jerk, k=kk,
                      vel_legs=(W_VEL_LEG if variant == "extrema" else 0.0),
                      verbose=os.environ.get("H47_VERBOSE") == "1")
    Yc = C.world_to_cam(Y, g["R"], g["t"])
    if variant == "extrema":
        Y2, rinfo = restore_extension(Y, Xf, k=1)
        Y2 = F._fix_hinges(Y2, cfg)                      # 还原后再过一遍限位（骨长仍不变）
        Yc = C.world_to_cam(Y2, g["R"], g["t"])
        info["restore"] = rinfo
    met = metrics(g, Yc)
    met.update(variant=variant, seg=name, seconds=round(time.time() - t0, 1), anchors=info.get("anchors", 0),
               bone_all_mm=info["bone_err_all_mm"], limit_viol=info["limit_violations"],
               bend_viol=info["bend_violations"], reproj_px=info["reproj_med_px"],
               all_p95_clean=info.get("all_p95_clean_after"), ankle_max_clean=info.get("ankle_max_clean_after"),
               all_p95=info["jump_after"]["all"][1], move_max_cm=info["move_max_cm"])
    if out_npz and variant == "extrema":
        st2 = dict(g["st"])
        st2["H"] = {"cfg": "hum47_fit_extrema.extrema", "diag": info, "input": "F",
                    "planted_used": g["planted"].astype(np.uint8).tolist()}
        np.savez_compressed(os.path.join(out_npz, "H_%s.npz" % name),
                            frames=np.asarray(g["d"]["frames"]), t=np.asarray(g["d"]["t"]),
                            fps=np.float64(g["d"]["fps"]), planted=np.asarray(g["d"]["planted"]),
                            joints_cam=Yc.astype(np.float32), kp2d=g["kp"].astype(np.float32),
                            bbx_xyxy=np.asarray(g["d"]["bbx_xyxy"]), track_id=np.int64(g["d"]["track_id"]),
                            method=np.str_("H_hum47_extrema"),
                            settings=json.dumps(st2, ensure_ascii=False))
    return met


def metrics(g, Yc):
    """与基线同一套量：3D 峰 H/F（raw 与 3 帧中值稳健版）、2D 峰 H/kp2d、伸展转折保留、幅度比。"""
    from scipy.ndimage import median_filter
    Xf, kp, focal, hw, fps = g["Xw"], g["kp"], float(g["st"]["focal"]), g["hw"], float(g["d"]["fps"])
    out = {}
    k = 1
    sh, wr = BL.SH, BL.WR
    def sp3(X):
        return np.linalg.norm(np.diff(X[:, wr], axis=0), axis=1) * fps
    vF, vH = sp3(Xf), sp3(Yc)
    pF, pH = float(vF.max()), float(vH.max())
    rF, rH = float(median_filter(vF, 3, mode="nearest").max()), float(median_filter(vH, 3, mode="nearest").max())
    uvH = BL.project(Yc[:, wr], focal, hw)
    sH, _ = BL.speed_2d(uvH, fps)
    ok = np.isfinite(kp[:, wr, 0])
    skp = BL.speed_2d(kp[ok, wr, :2], fps)[0] if ok.sum() > 5 else float("nan")
    extF = np.linalg.norm(Xf[:, wr] - Xf[:, sh], axis=-1)
    extH = np.linalg.norm(Yc[:, wr] - Yc[:, sh], axis=-1)
    anc = BL.turning(extF)
    ret = BL.retention(extF, extH, anc)
    out.update(v3_ratio=pH / max(pF, 1e-9), v3_ratio_robust=rH / max(rF, 1e-9),
               v2_ratio=sH / max(skp, 1e-9),
               ret_med=float(np.median(ret)) if ret else float("nan"), ret_n=len(ret),
               amp_ratio=float((extH.max() - extH.min()) / max(extF.max() - extF.min(), 1e-9)))
    return out


def _worker(args):
    name, variant, out_npz = args
    pnp = json.load(open(PNP, encoding="utf-8"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return run_one(name, variant, pnp, out_npz)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return dict(seg=name, variant=variant, error=str(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base")
    ap.add_argument("--segs", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out-npz", default=None)
    ap.add_argument("--csv", default=DATA_ROOT + "/_wb_047/ablation.csv")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    names = a.segs or sorted(os.path.basename(p)[2:-4] for p in glob.glob(os.path.join(NPZ, "F_hum40_*.npz")))
    names = [n[2:] if n[:2] in ("F_", "H_") else n for n in names]      # 允许传 F_/H_ 开头
    if a.all:
        names = sorted(set(names) & set(os.path.basename(p)[2:-4]
                                        for p in glob.glob(os.path.join(NPZ, "H_hum40_*.npz"))))
    if a.out_npz:
        os.makedirs(a.out_npz, exist_ok=True)
    variants = a.variant.split(",")
    jobs = [(n, v, a.out_npz) for v in variants for n in names]
    print("共 %d 个任务（%d 段 × %d 变体），并行 %d" % (len(jobs), len(names), len(variants), a.jobs), flush=True)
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
    print("ABLATE_OK")


def _fmt(r):
    if "error" in r:
        return "%-22s %-12s ERROR %s" % (r["seg"][8:], r["variant"], r["error"][:60])
    return "%-22s %-12s 3D %.2f(稳健 %.2f) | 2D %.2f | 转折 %5.1f%% (n=%d) | 幅度 %.2f | 骨长 %.1fmm | 限位 %d | 反关节 %d | 重投影 %.2f | 跳变p95 %.2f | %.0fs" % (
        r["seg"][8:], r["variant"], r["v3_ratio"], r.get("v3_ratio_robust", float("nan")), r["v2_ratio"], 100 * r["ret_med"], r["ret_n"],
        r["amp_ratio"], r["bone_all_mm"], r["limit_viol"], r["bend_viol"], r["reproj_px"],
        r["all_p95"], r["seconds"])


def _append_csv(r, path):
    import csv
    if "error" in r:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    keys = ["seg", "variant", "v3_ratio", "v3_ratio_robust", "v2_ratio", "ret_med", "ret_n", "amp_ratio", "seconds",
            "anchors", "bone_all_mm", "limit_viol", "bend_viol", "reproj_px",
            "all_p95_clean", "ankle_max_clean", "all_p95", "move_max_cm"]
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(r)


if __name__ == "__main__":
    main()
