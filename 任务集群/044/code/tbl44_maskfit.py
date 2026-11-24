# -*- coding: utf-8 -*-
"""任务-044 路线 E：把标准球台线框"配"到分割掩膜的边界上。

思路
----
掩膜（MaskRCNN 的 `dining table`，或 SAM2）给的是"这一块是台面"的像素集合。
它不准（边界 ±5 px，还可能带桌腿），但**边界点有几千个**，而白线采样只有几十个。
所以不要用 minAreaRect / approxPolyDP 那种"紧包"做法（实测 20–60% 台长），
而是直接优化位姿：**让标准球台的四条边贴住掩膜边界**（点到线段的距离，Huber）。

这样"台面边缘占多数、桌腿/杂物占少数"的情况能被鲁棒核吸收掉，
而且约束来自整条边（不是四个角），抗噪更好。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tbl44_geom as G     # noqa: E402
import tbl44_index as IDX  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


# ---------------------------------------------------------------- 掩膜取点
def mask_edge_points(mk, n=240, band=1):
    """掩膜边界点（均匀降采样）。"""
    er = cv2.erode(mk, np.ones((2 * band + 1, 2 * band + 1), np.uint8))
    edge = (mk > 0) & (er == 0)
    ys, xs = np.nonzero(edge)
    if len(xs) < 12:
        return None
    idx = np.linspace(0, len(xs) - 1, min(n, len(xs))).astype(int)
    return np.stack([xs[idx], ys[idx]], axis=1).astype(float)


def mask_from_rgb_models(bgr, models, conf=0.12):
    """用 COCO 实例分割取最大的 dining table 掩膜 → (mask, score, box)。"""
    import torch
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
    best = None
    for name, m, cats, dev in models:
        with torch.no_grad():
            r = m([t.to(dev)])[0]
        for j in range(len(r["labels"])):
            if cats[int(r["labels"][j])] != "dining table":
                continue
            s = float(r["scores"][j])
            if s < conf or "masks" not in r:
                continue
            mk = (r["masks"][j, 0].cpu().numpy() > 0.5).astype(np.uint8)
            a = int(mk.sum())
            if best is None or a > best[0]:
                best = (a, mk, s, r["boxes"][j].cpu().numpy().astype(float))
    if best is None:
        return None, 0.0, None
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- 点到四边形
def pt_to_quad_dist(pts, q):
    """每个点到四边形四条边（线段）的最短距离 → (N,)。"""
    N = len(pts)
    best = np.full(N, 1e9)
    for i in range(4):
        a = q[i]
        b = q[(i + 1) % 4]
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-9:
            continue
        t = np.clip(((pts - a) @ ab) / L2, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        d = np.linalg.norm(pts - proj, axis=1)
        best = np.minimum(best, d)
    return best


def fit_pose_to_mask(pts_edge, f, W, H, pose0, iters=60, huber=6.0, fix_f=True):
    """LM 优化位姿（可选 f），使投影四边形的边贴住边界点。"""
    K = G.K_of(f, W, H)
    P3 = G.rect3d(G.L_TABLE, G.W_TABLE).astype(float)
    p = np.concatenate([np.asarray(pose0["rvec"], float).reshape(3),
                        np.asarray(pose0["tvec"], float).reshape(3)])
    ff = float(f)
    lam = 1e-2
    prev = None

    def project(pp, fv):
        pr, _ = cv2.projectPoints(P3, pp[:3], pp[3:], G.K_of(fv, W, H), None)
        return pr.reshape(-1, 2)

    def cost_of(pp, fv):
        q = project(pp, fv)
        d = pt_to_quad_dist(pts_edge, q)
        a = np.abs(d)
        hw = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-9))
        return float(np.mean(hw * d * d)), q, d

    npar = 6 if fix_f else 7
    for it in range(iters):
        c0, q, d = cost_of(p, ff)
        if not np.isfinite(c0):
            break
        J = np.zeros((len(pts_edge), npar))
        eps = 1e-5
        for j in range(6):
            pj = p.copy()
            pj[j] += eps
            qj = project(pj, ff)
            # 距离对参数的导数用"投影点位移"近似（数值、稳定）
            dj = pt_to_quad_dist(pts_edge, qj)
            J[:, j] = (dj - d) / eps
        if npar == 7:
            qj = project(p, ff * (1 + eps))
            J[:, 6] = (pt_to_quad_dist(pts_edge, qj) - d) / (eps * ff)
        a = np.abs(d)
        hw = np.where(a <= huber, 1.0, huber / np.maximum(a, 1e-9))
        Jw = J * hw[:, None]
        Hm = Jw.T @ J + lam * np.eye(npar)
        g = Jw.T @ (d * hw)
        try:
            dp = -np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError:
            break
        sl = np.linalg.norm(dp[:3]) + np.linalg.norm(dp[3:6])
        if sl > 0.4:
            dp *= 0.4 / sl
        cand = p.copy()
        cand[:6] = p[:6] + dp[:6]
        fv = ff * (1 + dp[6]) if npar == 7 else ff
        if cand[5] <= 0.2 or fv < 0.3 * max(W, H) or fv > 3.0 * max(W, H):
            lam *= 8
            if lam > 1e6:
                break
            continue
        c1, _, _ = cost_of(cand, fv)
        if c1 < c0:
            p, ff = cand, fv
            lam = max(lam * 0.5, 1e-7)
        else:
            lam *= 8.0
            if lam > 1e6:
                break
    q = project(p, ff)
    c, _, d = cost_of(p, ff)
    n_in = int(np.sum(np.abs(d) < 5.0))
    return (dict(rvec=p[:3], tvec=p[3:6]), float(ff),
            dict(cost=c, med=float(np.median(np.abs(d))),
                 p90=float(np.percentile(np.abs(d), 90)),
                 in5=n_in / len(pts_edge), n=len(pts_edge)))


# ---------------------------------------------------------------- 单场次
def run_one(bgr, models, verbose=False):
    mk, sc, box = mask_from_rgb_models(bgr, models)
    if mk is None:
        return None, dict(ok=False, reason="无掩膜")
    H, W = mk.shape[:2]
    pts = mask_edge_points(mk)
    if pts is None:
        return None, dict(ok=False, reason="掩膜太小")
    # 初值：掩膜的最小外接矩形四角
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    q0 = IDX.canon(cv2.boxPoints(rect))
    f0 = G.focal_from_quad(q0, W, H)
    cands = []
    for f_try in ([f0] if f0 else []) + [0.7 * max(W, H), 1.0 * max(W, H), 1.4 * max(W, H),
                                         1.9 * max(W, H), 2.5 * max(W, H)]:
        cc = G.pose_candidates(q0, f_try, W, H, G.L_TABLE, G.W_TABLE, top_n=2)
        for c0 in cc:
            cands.append((dict(rvec=c0["rvec"], tvec=c0["tvec"]), f_try))
    best = None
    for pose0, f_try in cands:
        pose, f, info = fit_pose_to_mask(pts, f_try, W, H, pose0, fix_f=True)
        # 只信"贴合度高 + 有足够比例的边界点被解释"
        score = info["med"] - 8.0 * info["in5"]
        if best is None or score < best[0]:
            best = (score, pose, f, info)
    if best is None:
        return None, dict(ok=False, reason="拟合失败")
    _, pose, f, info = best
    q = G.quad_from_pose(pose, f, W, H)
    return dict(quad=q, pose=pose, f=f, mask=mk, mask_score=sc,
                info=info), dict(ok=True, **info, f=float(f), mask_score=sc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default="maskfit.json")
    ap.add_argument("--save_diag", action="store_true")
    a = ap.parse_args()
    import torch
    from torchvision.models.detection import (
        maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights)
    w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = maskrcnn_resnet50_fpn_v2(weights=w).eval().to(dev)
    models = [("maskrcnn", m, list(w.meta["categories"]), dev)]

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %6s %8s %8s %8s %6s" % ("场次", "掩膜分", "边残差px", "内点率", "误差%", "f/max"))
    for sk in sks:
        d = os.path.join(OUT, "data", G.dir_of(sk))
        import glob
        fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:1]
        if not fs:
            continue
        bgr = G.imread_safe(fs[0])
        if bgr is None:
            continue
        if bgr.shape[1] > 960:
            s = 960 / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        H, W = bgr.shape[:2]
        r, info = run_one(bgr, models)
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        if r is None:
            print("%-26s %s" % (sk, info.get("reason")))
            rows.append(dict(sk=sk, ok=False, reason=info.get("reason"), L=L))
            continue
        em, ex, _ = G.corner_err_px(qt, r["quad"])
        print("%-26s %6.2f %8.2f %8.2f %8.2f %6.2f"
              % (sk, r["mask_score"], r["info"]["med"], r["info"]["in5"],
                 em / L * 100, r["f"] / max(W, H)))
        rows.append(dict(sk=sk, ok=True, L=L, W=W, H=H, err_px=float(em),
                         err_rel=float(em / L), quad=r["quad"].tolist(),
                         quad_truth=qt.tolist(), f=float(r["f"]),
                         mask_score=float(r["mask_score"]),
                         edge_med=r["info"]["med"], in5=r["info"]["in5"]))
        if a.save_diag:
            os.makedirs(os.path.join(OUT, "diag", "maskfit"), exist_ok=True)
            im = bgr.copy()
            cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
            cv2.polylines(im, [r["quad"].astype(np.int32)], True, (0, 255, 0), 2)
            G.imwrite_safe(os.path.join(OUT, "diag", "maskfit", G.dir_of(sk) + ".jpg"), im, 92)
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    oks = [r for r in rows if r.get("ok")]
    if oks:
        print("\n完成 %d/%d，误差中位 %.2f%% 台长，≤2%% 的有 %d 个"
              % (len(oks), len(rows),
                 float(np.median([r["err_rel"] for r in oks])) * 100,
                 sum(1 for r in oks if r["err_rel"] <= 0.02)))


if __name__ == "__main__":
    main()
