# -*- coding: utf-8 -*-
"""任务-056 第二步 · 阶段一：把可辨识度的尺子从「四角不确定度」换成 058 真正要用的量。

为什么要换（负责人 11-19 核对后追加）
------------------------------------
4 线帧的四个角是画面上直接看得见的交点，角点不确定度天然小（055 那 55 帧中位 0.63%），
**它衡量不了焦距和相机远近定没定住**。058 要用的恰恰是 f 和相机中心 c（地面高度、
人的深度和尺度）。画面接近「正对、远拍」时 f 与相机距离一起变而画面几乎不变（相互抵消），
这时角很准、f 却定不住。

做法
----
对每帧解一个 **线残差** 最小二乘问题（θ = [rvec(3), t(3), f]，共 7 个参数）：

  r_i = 观测线 i 的两个端点到「对应的世界台边投影直线」的有符号垂直距离  （2 个/线）

指派（观测线 ↔ 世界边 4 边 + 中线）按当前位姿取 5Pn 全枚举里残差最小的。

同一个雅可比 J = ∂r/∂θ（数值），噪声 σ = 2 px：
  Σ = (JᵀJ/σ² + Σ_prior⁻¹)⁻¹        （先验：rvec 各 π rad、t 各 50 m、f 100%，物理上限）
  σ(f)/f = √Σ[6,6] / f
  σ(c)   = √tr(D Σ Dᵀ)，D = ∂c/∂θ，c = −Rᵀt    （米）

加先验的作用：完全定不住的方向自动饱和到「一无所知」（σ(f)/f → 100%、σ(c) → 几十米），
而不是数值上给出一个假的有限值。

两套独立解都算一遍：
  A = rect_aspect + IPPE（056 v1，各自 obj 系）
  B = 050 ident v2（中心系）
σ(f)/f 与 σ(c) 是位姿内禀量，与世界系原点/朝向无关，所以两套可以在各自系里算。

用法（CPU，服务器）：
  /gemini/code/envs/zs10/bin/python tbl56_sigma.py [--stage diag|frames] [--out ...]
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_ident import rodrigues, project  # noqa: E402

L, WDT = 2.74, 1.525
A, B = L / 2.0, WDT / 2.0

CORNERS_C = np.array([[A, B, 0.0], [A, -B, 0.0], [-A, -B, 0.0], [-A, B, 0.0]], float)  # 050 中心系
OBJ = np.array([[0, 0, 0.0], [L, 0, 0.0], [L, WDT, 0.0], [0, WDT, 0.0]], float)         # 056 corner0 系

SIGMA_PX = 2.0
PRIOR_ROT = np.pi          # rad
PRIOR_T = 50.0             # m
PRIOR_F_PCT = 1.0          # 100% f


def edges_center():
    """050 中心系：长边沿 x，中线 y=0。"""
    c = CORNERS_C
    mid = (np.array([-A, 0.0, 0.0]), np.array([A, 0.0, 0.0]))
    return [(c[i], c[(i + 1) % 4]) for i in range(4)] + [mid]


def edges_obj(long01, sy):
    """056 obj 系：corner0 原点。`long01` 决定 0->1 是否长边，`sy` 决定 y 轴正负
    （056 的 IPPE 枚举过 s_y=±1，两者投影相同但对世界模型必须一致）。"""
    e1, e2 = (L, WDT) if long01 else (WDT, L)
    c = np.array([[0, 0, 0.0], [e1, 0, 0.0], [e1, sy * e2, 0.0], [0, sy * e2, 0.0]], float)
    if long01:                           # 0->1 是长边 → 中线沿 x、y=e2/2
        mid = (np.array([0.0, sy * e2 / 2, 0.0]), np.array([e1, sy * e2 / 2, 0.0]))
    else:                                # 0->1 是短边 → 中线沿 y、x=e1/2
        mid = (np.array([e1 / 2, 0.0, 0.0]), np.array([e1 / 2, sy * e2, 0.0]))
    return [(c[i], c[(i + 1) % 4]) for i in range(4)] + [mid]


EDGES_C = edges_center()


def cam_center(th):
    R = rodrigues(np.asarray(th, float)[:3])
    t = np.asarray(th, float)[3:6]
    return -R.T @ t


def seg_dist(seg, E, th, cx, cy):
    """观测线 seg 的两端点到世界边 E 的投影直线的平均绝对距离（px）。"""
    R = rodrigues(np.asarray(th, float)[:3])
    t = np.asarray(th, float)[3:6]
    f = float(th[6])
    P = project(np.array(E, float), R, t, f, cx, cy)
    a, b = P[0], P[1]
    d = b - a
    n = np.array([-d[1], d[0]])
    nn = np.linalg.norm(n)
    if nn < 1e-9:
        return 1e4
    n = n / nn
    s = np.asarray(seg, float)
    return float(0.5 * (abs((s[0] - a) @ n) + abs((s[1] - a) @ n)))


def assign(segs, edges, th, cx, cy):
    """观测线 → 世界边 的单射指派，取总距离最小的（5P4=120 种，暴力）。"""
    n, m = len(segs), len(edges)
    if n > m:
        return None, None, None
    C = np.zeros((n, m))
    for i, seg in enumerate(segs):
        for k, E in enumerate(edges):
            C[i, k] = seg_dist(seg, E, th, cx, cy)
    best = None
    for perm in itertools.permutations(range(m), n):
        s = sum(C[i, perm[i]] for i in range(n))
        if best is None or s < best[0]:
            best = (s, perm)
    perm = best[1]
    return [edges[perm[i]] for i in range(n)], [int(x) for x in perm], float(best[0])


def resid(th, segs, sel, cx, cy):
    """线残差：每线两端点到对应投影直线的有符号距离。"""
    R = rodrigues(np.asarray(th, float)[:3])
    t = np.asarray(th, float)[3:6]
    f = float(th[6])
    if not np.isfinite(f) or f <= 1.0:
        return np.full(2 * len(segs), 1e3)
    out = []
    for seg, E in zip(segs, sel):
        P = project(np.array(E, float), R, t, f, cx, cy)
        a, b = P[0], P[1]
        d = b - a
        n = np.array([-d[1], d[0]])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            return np.full(2 * len(segs), 1e3)
        n = n / nn
        s = np.asarray(seg, float)
        out.append(float((s[0] - a) @ n))
        out.append(float((s[1] - a) @ n))
    return np.array(out)


def num_jac(fn, th, m=None):
    th = np.asarray(th, float)
    r0 = fn(th)
    n = len(th)
    J = np.empty((len(r0) if m is None else m, n))
    for j in range(n):
        h = 1e-5 * max(1.0, abs(th[j]))
        tp, tm = th.copy(), th.copy()
        tp[j] += h
        tm[j] -= h
        J[:, j] = (fn(tp) - fn(tm)) / (2 * h)
    return J, r0


def sigma_of(th, segs, sel, cx, cy, sigma=SIGMA_PX, with_J=False):
    """σ(f)/f（%）与 σ(c)（米）。返回 dict。"""
    th = np.asarray(th, float)
    J, r = num_jac(lambda x: resid(x, segs, sel, cx, cy), th)
    if not np.all(np.isfinite(J)):
        return None
    f = abs(float(th[6]))
    JtJ = (J.T @ J) / (sigma ** 2)
    prior = np.array([PRIOR_ROT] * 3 + [PRIOR_T] * 3 + [PRIOR_F_PCT * f], float)
    Sig = np.linalg.inv(JtJ + np.diag(1.0 / prior ** 2))
    sf = float(np.sqrt(max(Sig[6, 6], 0.0)) / f)
    Dc, _ = num_jac(cam_center, th, m=3)
    Sc = Dc @ Sig @ Dc.T
    sc = float(np.sqrt(max(np.trace(Sc), 0.0)))
    s = np.linalg.svd(J, compute_uv=False)
    out = dict(sigma_f_pct=100.0 * sf, sigma_c_m=sc,
               line_med_px=float(np.median(np.abs(r))), line_rms_px=float(np.sqrt(np.mean(r ** 2))),
               cond=float(s[0] / max(s[-1], 1e-12)), smin=float(s[-1]), smax=float(s[0]),
               n_lines=len(segs))
    if with_J:
        out["J"] = J
        out["Sigma"] = Sig
        out["r"] = r
    return out


def fit_lines(th0, segs, cx, cy, edges):
    """先按初值指派，再对 7 参数做线残差最小二乘；指派固定后不再变。"""
    sel, perm, _ = assign(segs, edges, th0, cx, cy)
    if sel is None:
        return None
    th0 = np.asarray(th0, float)
    try:
        res = least_squares(resid, th0, args=(segs, sel, cx, cy), method="trf",
                            x_scale=[1, 1, 1, 1, 1, 1, max(abs(th0[6]), 1.0)],
                            max_nfev=400, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    except Exception:
        return None
    th = res.x
    # 物理守卫：f 正、相机在台面上方、台面在相机前方
    if not np.isfinite(th).all() or th[6] <= 1.0:
        return None
    if cam_center(th)[2] <= 0.05:
        return None
    pts = np.array([list(p) for E in sel for p in E], float)
    Xc = pts @ rodrigues(th[:3]).T + th[3:6]
    if np.any(Xc[:, 2] <= 0.05):          # 台面必须在相机前方
        return None
    return dict(theta=th, sel=sel, perm=perm, cost=float(res.cost))


def theta_056(fr, scale):
    """把 056 v1 的一条 frame 记录转成 θ（obj 系，edge 像素空间的 f）。"""
    R = np.array(fr["R_011"], float)
    t = np.array(fr["t_011"], float)
    w, _ = cv2.Rodrigues(R)
    f_edge = float(fr["f_orig"]) / scale
    return np.concatenate([w.reshape(3), t, [f_edge]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="diag", choices=["diag", "frames"])
    ap.add_argument("--labels", default="/gemini/data-1/tbl50_human_all/labels.json")
    ap.add_argument("--ident", default="/gemini/data-1/tbl50_human_all/ident.json")
    ap.add_argument("--calib", default="/gemini/data-1/tbl56/calib_edge.json")
    ap.add_argument("--out", default="/gemini/data-1/tbl56/sigma_frames.json")
    a = ap.parse_args()

    labels = {r["frame_id"]: r for r in json.load(open(a.labels, encoding="utf-8"))}
    ident = json.load(open(a.ident, encoding="utf-8"))
    cal = json.load(open(a.calib, encoding="utf-8"))

    # 056 v1：frame_id -> (记录, 该视频 scale)
    v1 = {}
    for c in cal["calibrated"]:
        W0, H0 = c["orig_size"]
        W = c["edge_size"][0]
        scale = W0 / W
        for fr in c["frames"]:
            if fr.get("tier") == "4线":
                v1[fr["frame_id"]] = (fr, scale, c["video_id"], c["moving"])

    # 只取 4 线帧
    fids = sorted(k for k, v in ident.items() if v.get("ok") and v.get("tier") == "4线")
    print("4 线帧 %d（056 里也有的 %d）" % (len(fids), sum(1 for k in fids if k in v1)))

    rows = []
    for fid in fids:
        r = labels.get(fid)
        iv = ident[fid]
        if r is None or len(r.get("lines", [])) < 4:
            continue
        W, H = r["W"], r["H"]
        cx, cy = W / 2.0, H / 2.0
        segs = [np.asarray(s, float) for s in r["lines"][:4]]

        # --- B：050 ident v2 的**原始**位姿（不重拟合，保留两法差异） ---
        thB = np.array(iv["theta"], float)
        selB, permB, _ = assign(segs, EDGES_C, thB, cx, cy)
        sb = sigma_of(thB, segs, selB, cx, cy) if selB else None
        if sb is not None and cam_center(thB)[2] <= 0.05:
            sb = None

        # --- A：056 v1 的**原始** rect_aspect+IPPE 位姿 ---
        sa = None
        permA = thA = None
        if fid in v1:
            fr, scale, vid, mv = v1[fid]
            thA = theta_056(fr, scale)
            EO = edges_obj(bool(fr.get("long01", True)), float(fr.get("y_sign", 1.0)))
            selA, permA, _ = assign(segs, EO, thA, cx, cy)
            sa = sigma_of(thA, segs, selA, cx, cy) if selA else None
            if sa is not None and cam_center(thA)[2] <= 0.05:
                sa = None

        if sb is None and sa is None:
            rows.append(dict(frame_id=fid, video_id=str(iv["video_id"]), ok=False))
            continue
        hB = float(cam_center(thB)[2]) if sb else None
        fB = float(thB[6]) if sb else None
        if sa:
            hA = float(cam_center(thA)[2])
            fA = float(thA[6])
        else:
            hA = fA = None
        rows.append(dict(
            frame_id=fid, video_id=str(iv["video_id"]), session_key=iv.get("session_key"),
            W=W, H=H, ok=True,
            f_B=fB, f_A=fA, h_B=hB, h_A=hA,
            sigma_f_pct_B=sb["sigma_f_pct"] if sb else None,
            sigma_c_m_B=sb["sigma_c_m"] if sb else None,
            sigma_f_pct_A=sa["sigma_f_pct"] if sa else None,
            sigma_c_m_A=sa["sigma_c_m"] if sa else None,
            line_med_B=sb["line_med_px"] if sb else None,
            line_med_A=sa["line_med_px"] if sa else None,
            cond_B=sb["cond"] if sb else None, cond_A=sa["cond"] if sa else None,
            theta_B=thB.tolist() if sb else None,
            theta_A=thA.tolist() if sa else None,
            perm_B=permB, perm_A=permA,
            in_v1=fid in v1))

    ok = [r for r in rows if r.get("ok")]
    print("解出 %d/%d 帧（其中 056 也有 %d 帧）"
          % (len(ok), len(rows), sum(1 for r in ok if r["in_v1"])))

    def q(v, ps=(10, 50, 90, 100)):
        v = np.array([x for x in v if x is not None and np.isfinite(x)])
        if len(v) == 0:
            return "—"
        return " / ".join("%.3g" % np.percentile(v, p) for p in ps)

    for tag, key in (("B=050 ident v2", "B"), ("A=056 rect_aspect", "A")):
        sv = [r["sigma_f_pct_" + key] for r in ok if r.get("sigma_f_pct_" + key) is not None]
        cv = [r["sigma_c_m_" + key] for r in ok if r.get("sigma_c_m_" + key) is not None]
        print("\n[%s] n=%d" % (tag, len(sv)))
        print("  σ(f)/f %%   p10/p50/p90/max: %s" % q(sv))
        print("  σ(c) m      p10/p50/p90/max: %s" % q(cv))
        for thr in (5, 10, 20, 50, 100):
            n = sum(1 for x in sv if x <= thr)
            print("    σ(f)/f ≤%3d%%: %3d 帧 (%.0f%%)" % (thr, n, 100.0 * n / max(len(sv), 1)))
        for thr in (0.1, 0.2, 0.5, 1.0):
            n = sum(1 for x in cv if x <= thr)
            print("    σ(c)   ≤%.1fm : %3d 帧 (%.0f%%)" % (thr, n, 100.0 * n / max(len(cv), 1)))

    both = [r for r in ok if r["in_v1"] and r.get("f_A") is not None and r.get("f_B") is not None]
    if both:
        fr_ = np.array([r["f_B"] / r["f_A"] for r in both])
        hd = np.array([r["h_B"] - r["h_A"] for r in both])
        print("\n两法都解出 %d 帧：" % len(both))
        print("  f_B/f_A  中位 %.3f  p10 %.3f  p90 %.3f" % (
            np.median(fr_), np.percentile(fr_, 10), np.percentile(fr_, 90)))
        print("  高度差  中位 %.3f  |差| p90 %.3f  max %.3f m" % (
            np.median(hd), np.percentile(np.abs(hd), 90), np.max(np.abs(hd))))
        agr = sum(1 for r in both if abs(r["f_B"] / r["f_A"] - 1) <= 0.10
                  and abs(r["h_B"] - r["h_A"]) <= 0.15)
        print("  一致（f 差≤10%% 且高度差≤15cm）：%d/%d" % (agr, len(both)))

    json.dump(dict(rows=rows, sigma_px=SIGMA_PX,
                   priors=dict(rot_rad=PRIOR_ROT, t_m=PRIOR_T, f_pct=PRIOR_F_PCT)),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nSIGMA_OK -> %s（%d 行）" % (a.out, len(rows)))


if __name__ == "__main__":
    main()
