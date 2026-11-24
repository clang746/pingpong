# -*- coding: utf-8 -*-
"""A 试验：同一帧、同一掩膜，比较三种拟合——粗定位 / 精配准 / 可见边双向支持。

可见边支持 = 在「轮廓点 → 预测边（有限线段）」之外，再加一项
「预测边采样点 → 掩膜轮廓」；只惩罚落在画面内的边点，画外/贴边框的点跳过。
这一项就是对「预测边伸出去一截、没有反向惩罚」的补丁。

位姿参数：rvec(3)+tvec(3)，焦距固定（rect_aspect 从初值四角估；估不出则用 1.1W）；
另跑一版 7 参数（f 自由）看焦距是否乱跑。
输出 /gemini/data-1/tbl50_human_all/ablate_visible.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl44_maskfit import mask_edge_points, pt_to_quad_dist  # noqa: E402
from tbl56_calib import rect_aspect  # noqa: E402
from tbl50_corner_eval import frame_metrics  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
MASKS = os.path.join(A, "masks")
TBL_L, TBL_W = 2.74, 1.525
OBJ = np.array([[0, 0, 0], [TBL_L, 0, 0], [TBL_L, TBL_W, 0], [0, TBL_W, 0]], float)


def K_of(f, W, H):
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1]], float)


def proj_q(p, W, H, f):
    pr, _ = cv2.projectPoints(OBJ, np.asarray(p[:3], float), np.asarray(p[3:6], float),
                              K_of(f, W, H), None)
    return pr.reshape(4, 2)


def sample_edges(q, n=30):
    """沿四条边采样；返回固定长度的点（是否在画面内由调用方掩掉，保证残差长度不变）。"""
    pts = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        for t in np.linspace(0.02, 0.98, n):
            pts.append(a + t * (b - a))
    return np.asarray(pts, float)


def fit(init, f, W, H, cpts, tree, lam, free_f=False, w1=1.0):
    p0 = np.concatenate([np.asarray(init["rvec"], float).reshape(3),
                         np.asarray(init["tvec"], float).reshape(3)])
    if free_f:
        p0 = np.concatenate([p0, [f]])

    def unpack(p):
        fv = p[6] if free_f else f
        return p[:3], p[3:6], fv

    def resid(p):
        rv, tv, fv = unpack(p)
        q = proj_q(np.concatenate([rv, tv]), W, H, fv)
        r1 = pt_to_quad_dist(cpts, q)
        sp = sample_edges(q)
        d2 = tree.query(sp)[0]
        inside = ((sp[:, 0] > 3.0) & (sp[:, 0] < W - 3.0)
                  & (sp[:, 1] > 3.0) & (sp[:, 1] < H - 3.0))
        d2 = np.where(inside, d2, 0.0)
        return np.concatenate([w1 * r1, lam * d2])

    lb = [-np.pi] * 3 + [-1e4] * 3 + ([100.0] if free_f else [])
    ub = [np.pi] * 3 + [1e4] * 3 + ([2e4] if free_f else [])
    r = least_squares(resid, p0, bounds=(lb, ub), loss="soft_l1", f_scale=6.0,
                      max_nfev=120, xtol=1e-8, ftol=1e-8)
    rv, tv, fv = unpack(r.x)
    q = proj_q(np.concatenate([rv, tv]), W, H, fv)
    return dict(quad=q.tolist(), f=float(fv), rvec=rv.tolist(), tvec=tv.tolist(),
                cost=float(np.mean(resid(r.x) ** 2)), ok=bool(np.all(np.isfinite(q))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(A, "ablate_visible.json"))
    a = ap.parse_args()

    GT = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    P0 = json.load(open(os.path.join(A, "pred_al40.json"), encoding="utf-8"))["frames"]
    P1 = json.load(open(os.path.join(A, "pred_al40_ref.json"), encoding="utf-8"))["frames"]
    fids = [f for f in GT if f in P0 and f in P1 and os.path.exists(os.path.join(MASKS, f + ".npz"))]
    if a.limit:
        fids = fids[:a.limit]
    print("帧数", len(fids), "lambda", a.lam, flush=True)

    rows = []
    for i, fid in enumerate(fids):
        z = np.load(os.path.join(MASKS, fid + ".npz"))
        mk = z["mask"]
        W, H = int(z["W"]), int(z["H"])
        cpts = mask_edge_points(mk, n=240)
        if cpts is None:
            continue
        tree = cKDTree(cpts)
        lab = LAB[fid]
        g = GT[fid]
        # 初值：粗定位四角 → 转成 rvec/tvec（用 rect_aspect 的 f 和 IPPE）
        q0 = np.asarray(P0[fid], float).reshape(4, 2)
        a0, f0 = rect_aspect(q0, W, H)
        init = None
        if f0 is not None:
            ok, rv, tv = cv2.solvePnP(OBJ, q0.copy(), K_of(f0, W, H), None, flags=cv2.SOLVEPNP_IPPE)
            if ok:
                init = dict(rvec=rv.reshape(3), tvec=tv.reshape(3))
        if init is None:
            f0 = 1.1 * W
            # 用 refine 四角做初值（保证有解）
            q1 = np.asarray(P1[fid], float).reshape(4, 2)
            ok, rv, tv = cv2.solvePnP(OBJ, q1.copy(), K_of(f0, W, H), None, flags=cv2.SOLVEPNP_IPPE)
            init = dict(rvec=rv.reshape(3), tvec=tv.reshape(3))

        r_vis = fit(init, f0, W, H, cpts, tree, a.lam, free_f=False)
        r_vis7 = fit(init, f0, W, H, cpts, tree, a.lam, free_f=True)
        # 以精配准四角为初值再走一遍可见边拟合（同初值对照，隔离损失项的作用）
        q1 = np.asarray(P1[fid], float).reshape(4, 2)
        ok1, rv1, tv1 = cv2.solvePnP(OBJ, q1.copy(), K_of(f0, W, H), None, flags=cv2.SOLVEPNP_IPPE)
        r_visR = (fit(dict(rvec=rv1.reshape(3), tvec=tv1.reshape(3)), f0, W, H, cpts, tree,
                      a.lam, free_f=False) if ok1 else None)
        row = dict(frame_id=fid, video_id=str(lab["video_id"]), W=W, H=H,
                   rect_aspect_ok=bool(rect_aspect(q0, W, H)[0] is not None), f0=float(f0),
                   coarse=frame_metrics(P0[fid], g, lab["lines"]),
                   refine=frame_metrics(P1[fid], g, lab["lines"]),
                   vis=frame_metrics(r_vis["quad"], g, lab["lines"]),
                   vis7=frame_metrics(r_vis7["quad"], g, lab["lines"]),
                   visR=(frame_metrics(r_visR["quad"], g, lab["lines"]) if r_visR else dict(mean=None, worst=None)),
                   f_vis=r_vis["f"], f_vis7=r_vis7["f"],
                   quad_vis=r_vis["quad"], quad_vis7=r_vis7["quad"])
        rows.append(row)
        if i % 10 == 0:
            print("  %3d/%d %s 粗%.1f 精%.1f 可见边%.1f / 精初值%.1f"
                  % (i, len(fids), fid, row["coarse"]["mean"] or -1, row["refine"]["mean"] or -1,
                     row["vis"]["mean"] or -1, (row["visR"]["mean"] or -1)), flush=True)

    def agg(key, sub="mean"):
        v = np.array([r[key][sub] for r in rows if r[key].get(sub) is not None], float)
        return dict(n=len(v), median=round(float(np.median(v)), 2),
                    p90=round(float(np.percentile(v, 90)), 2), mean=round(float(v.mean()), 2))

    summary = {}
    for k in ("coarse", "refine", "vis", "vis7", "visR"):
        summary[k] = dict(mean=agg(k), worst=agg(k, "worst"),
                          all_le5=int(sum(1 for r in rows if (r[k].get("worst") or 999) <= 5.0)))
    fr = np.array([r["f_vis"] / max(r["f0"], 1e-6) for r in rows])
    summary["f_ratio_vis"] = dict(median=round(float(np.median(fr)), 3),
                                  p10=round(float(np.percentile(fr, 10)), 3),
                                  p90=round(float(np.percentile(fr, 90)), 3))
    out = dict(lam=a.lam, n=len(rows), summary=summary, rows=rows)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("ABLATE_OK ->", a.out)


if __name__ == "__main__":
    main()
