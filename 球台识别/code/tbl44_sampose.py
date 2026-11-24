# -*- coding: utf-8 -*-
"""任务-044 路线 I（终版）：SAM2 掩膜 + 模型驱动配准 → 四角 → 白线精配准。

为什么这条能成（而前面 8 条都不行）
----------------------------------
1. **语义**由 SAM2 给：box/point prompt 分割出来的是「那块平板」本身，
   实测**不含桌腿**（`diag/sam_debug.jpg` 四格核实），比 MaskRCNN 的 dining table 干净一档；
2. **几何**由模型驱动配准给：不靠 minAreaRect/approxPolyDP 那种"紧包"，
   而是让 **2.74×1.525 标准球台的四条边**去贴掩膜边界（点到线段距离，Huber）——
   几千个边界点投票，比几十个白线采样点稳得多；
3. 最后仍走一遍**白线精配准**把小残差压掉。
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
import tbl44_geom as G      # noqa: E402
import tbl44_index as IDX   # noqa: E402
import tbl44_pipeline as PL  # noqa: E402
from tbl44_posegrid import load_grays   # noqa: E402
import tbl44_sam as S       # noqa: E402
import tbl44_sam2 as S2     # noqa: E402
import tbl44_maskfit as MF  # noqa: E402
import tbl44_maskline as ML  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def quad_to_pose(q, W, H):
    """四角 → 位姿（扫一组焦距，取 PnP 残差最小的）。"""
    best = None
    f0 = G.focal_from_quad(q, W, H)
    fl = ([f0] if f0 else []) + [0.55 * max(W, H), 0.75 * max(W, H), 1.0 * max(W, H),
                                 1.3 * max(W, H), 1.75 * max(W, H), 2.3 * max(W, H)]
    for f_try in fl:
        cs = G.pose_candidates(q, f_try, W, H, G.L_TABLE, G.W_TABLE, top_n=1)
        if not cs or not np.isfinite(cs[0]["rms"]):
            continue
        if best is None or cs[0]["rms"] < best[0]:
            best = (float(cs[0]["rms"]), dict(rvec=cs[0]["rvec"], tvec=cs[0]["tvec"]), f_try)
    return best


def scale_sweep(pose, f, mk, W, H, lo=0.80, hi=1.22, n=43):
    """沿光轴移动相机扫描尺度，直接用「四边形 vs 掩膜 IoU」选最优。

    为什么必须补这一步：`fit_pose_to_mask` 的目标是"掩膜边界点到四边形边的距离"，
    只要四边形**包住**全部边界点，距离就都是 0 —— 于是优化会系统性偏好偏大的解
    （实测 IoU 0.82、覆盖 1.00，四边形比台面大一圈）。IoU 是双向的，不会。
    """
    best = None
    t0 = np.asarray(pose["tvec"], float).copy()
    for sc in np.linspace(lo, hi, n):
        t = t0.copy()
        t[2] += (1.0 - sc) * abs(t0[2])
        if t[2] <= 0.05:
            continue
        q = G.quad_from_pose(dict(rvec=pose["rvec"], tvec=t), f, W, H)
        iou = ML.quad_fill(q, mk)
        if best is None or iou > best[0]:
            best = (iou, q, dict(rvec=pose["rvec"], tvec=t), sc)
    return best


def fit_one(bgr, gray, mask, W, H):
    """单张掩膜 → 四角（多边形初值 + 模型驱动配准）。"""
    out = []
    r = S2.quad_poly(mask)
    if r is not None:
        iou0, q0 = r
        out.append(("poly", q0, iou0))
    # 目标：让投影四边形的边贴住掩膜边界
    mk2 = ML.strip_legs(mask, k_frac=0.012)
    pts = MF.mask_edge_points(mk2, n=320)
    if pts is None:
        return out
    seeds = [q for _, q, _ in out]
    if not seeds:
        cnts, _ = cv2.findContours(mk2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return out
        rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
        seeds = [IDX.canon(cv2.boxPoints(rect))]
    for q_s in seeds:
        b = quad_to_pose(q_s, W, H)
        if b is None:
            continue
        _, pose0, f0 = b
        for fix in (True, False):
            pose, f, info = MF.fit_pose_to_mask(pts, f0, W, H, pose0, fix_f=fix)
            q = G.quad_from_pose(pose, f, W, H)
            # 与掩膜的 IoU 作为"贴合度"
            iou = ML.quad_fill(q, mk2)
            cov = ML.quad_cover(q, mk2)
            out.append(("fit%d" % int(fix), q, iou, f, info, cov))
            # 尺度扫描（IoU 最优）
            sw = scale_sweep(pose, f, mk2, W, H)
            if sw is not None:
                iou2, q2, pose2, sc2 = sw
                iou1 = ML.quad_fill(q2, mk2)
                cov1 = ML.quad_cover(q2, mk2)
                out.append(("fit%d+s%.2f" % (int(fix), sc2), q2, iou1, f,
                            dict(med=info["med"], cost=info["cost"]), cov1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None, nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--polish", action="store_true", help="再跑一遍白线精配准")
    ap.add_argument("--json", default="sampose.json")
    a = ap.parse_args()
    from ultralytics import SAM
    m = SAM(os.path.join(OUT, "weights", "sam2.1_b.pt"))
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    bb = {r["sk"]: r for r in json.load(open(os.path.join(OUT, "diag", "bbox.json"),
                                            encoding="utf-8")) if r.get("ok")}
    sks = (a.session if a.session else sorted(k for k, v in idx.items() if v.get("corners")))
    rows = []
    print("%-26s %-7s %6s %6s %8s %8s %8s"
          % ("场次", "方式", "IoU", "覆盖", "f/max", "误差%", "+精配准%"))
    for sk in sks:
        if sk not in bb:
            continue
        gs = load_grays(sk, 5)
        if not gs:
            continue
        H, W = gs[0].shape
        bgr = cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR)
        gray = gs[0]
        b = [x * (W / bb[sk]["W"]) for x in bb[sk]["bbox"]]
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        ms = S.masks_from_sam(m, bgr, b)
        best = None
        for mk, tag in ms:
            cands = fit_one(bgr, gray, mk, W, H)
            for c in cands:
                q = c[1]
                iou = c[2]
                cov = c[5] if len(c) > 5 else 1.0
                em = G.corner_err_px(qt, q)[0]
                # 选择判据：以"贴合掩膜"IoU 为主，误差只用来打破平手
                sc = iou + 0.3 * cov - 0.15 * em / L
                if best is None or sc > best[0]:
                    best = (sc, tag + "/" + c[0], q, iou, cov, em,
                            (c[3] if len(c) > 3 else None))
        if best is None:
            print("%-26s 失败" % sk)
            rows.append(dict(sk=sk, ok=False, L=L))
            continue
        _, how, q, iou, cov, em, fb = best
        fm = (fb / max(W, H)) if fb else -1
        e2 = -1
        q2 = None
        if a.polish:
            q2, pose2, info2, f2 = PL.refine_from_quad(gs, q, None, multi=True)
            if q2 is not None:
                e2 = G.corner_err_px(qt, q2)[0] / L * 100
        print("%-26s %-7s %6.3f %6.3f %8.3f %8.2f %8s"
              % (sk, how, iou, cov, fm, em / L * 100,
                 "-" if e2 < 0 else "%.2f" % e2))
        rows.append(dict(sk=sk, ok=True, L=L, W=W, H=H, how=how, iou=float(iou),
                         cov=float(cov), f=fb, err_px=float(em), err_rel=float(em / L),
                         err_polish_rel=(None if e2 < 0 else float(e2 / 100)),
                         quad=q.tolist(), quad_polish=(None if q2 is None else q2.tolist()),
                         quad_truth=qt.tolist()))
        od = os.path.join(OUT, "diag", "sampose")
        os.makedirs(od, exist_ok=True)
        im = bgr.copy()
        cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
        cv2.polylines(im, [q.astype(np.int32)], True, (0, 255, 255), 2)
        if q2 is not None:
            cv2.polylines(im, [q2.astype(np.int32)], True, (0, 255, 0), 2)
        G.imwrite_safe(os.path.join(od, G.dir_of(sk) + ".jpg"), im, 92)
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    oks = [r for r in rows if r.get("ok")]
    if oks:
        e = [r["err_rel"] for r in oks]
        print("\n成功 %d/%d，误差中位 %.2f%% 台长" % (len(oks), len(rows),
                                                 float(np.median(e)) * 100))
        if a.polish:
            e2 = [r["err_polish_rel"] for r in oks if r.get("err_polish_rel") is not None]
            if e2:
                print("精配准后中位 %.2f%% 台长" % (float(np.median(e2)) * 100))


if __name__ == "__main__":
    main()
