# -*- coding: utf-8 -*-
"""任务-044 路线 H：语义掩膜 → 去桌腿 → RANSAC 四条直线 → 四边形。

为什么把前面几条合起来
----------------------
单独用哪个都不行（都试过了）：
  · 纯几何（白线/长直线）：分不清"台面白线"和"别处的亮线/桌沿"；
  · 纯语义（MaskRCNN 的 dining table）：框/掩膜都带桌腿，紧包出来偏 20–40%；
  · 紧包几何（minAreaRect / approxPolyDP）：把桌腿和不规则凸起一起包进去。

所以：**用语义给"这是台面"，用几何给"精确边界"**。
  1. 掩膜腐蚀（桌腿是窄结构，腐蚀后消失）再取最大连通域、膨胀回原尺寸；
  2. 在剩余边界上做 RANSAC 拟合 4 条直线（台面边缘是直的，桌腿边缘是曲的）；
  3. 4 条线求交 → 四边形；
  4. 用"2.74×1.525 的矩形投影"约束 + 白线证据挑一个。
"""
import argparse
import glob
import itertools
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


def strip_legs(mk, k_frac=0.018, min_keep=0.25):
    """腐蚀掉窄结构（桌腿/球网支架），保留台面主体，再膨胀回原尺寸。"""
    H, W = mk.shape[:2]
    k = max(3, int(max(W, H) * k_frac) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    er = cv2.erode(mk, ker)
    n, lb, st, _ = cv2.connectedComponentsWithStats(er, 8)
    if n <= 1:
        return mk
    areas = st[1:, cv2.CC_STAT_AREA]
    i = int(np.argmax(areas)) + 1
    if areas[i - 1] < min_keep * (mk > 0).sum():
        return mk
    core = (lb == i).astype(np.uint8)
    return cv2.dilate(core, ker)


def ransac_lines(pts, n_line=4, iters=260, tol=2.5, min_in=0.10, rng=None,
                 min_len_frac=0.12, diag=None):
    """迭代 RANSAC：每次取最长的一条直线，去掉内点，再找下一条。"""
    rng = rng or np.random.RandomState(0)
    P = np.asarray(pts, float).copy()
    diag = diag or float(np.ptp(P, axis=0).max())
    out = []
    for _ in range(n_line):
        if len(P) < 12:
            break
        best = None
        for _ in range(iters):
            i, j = rng.choice(len(P), 2, replace=False)
            d = P[j] - P[i]
            L = np.linalg.norm(d)
            if L < min_len_frac * diag:
                continue
            n = np.array([-d[1], d[0]]) / L
            dist = np.abs((P - P[i]) @ n)
            inl = dist < tol
            ni = int(inl.sum())
            if best is None or ni > best[0]:
                # 内点跨度也要够长（避免拟合到一小段）
                span = float(np.ptp(P[inl] @ np.array([d[0], d[1]]) / L)) if ni > 1 else 0.0
                best = (ni, i, n, inl, span, float(dist[inl].mean()) if ni else 9.9)
        if best is None or best[0] < max(10, 0.03 * len(P)):
            break
        ni, i, n, inl, span, mdist = best
        if span < min_len_frac * diag:
            # 内点虽多但跨度短 → 丢掉这些点，避免反复选中同一条短边
            P = P[~inl]
            continue
        c = -float(n @ P[i])
        out.append(dict(n=n, c=c, ninl=ni, span=span, resid=mdist))
        P = P[~inl]
    return out


def quad_from_4lines(lines):
    """4 条直线 → 四边形（取凸的配对方式）。"""
    if len(lines) < 4:
        return []
    res = []
    for perm in itertools.permutations(range(len(lines))):
        pass
    # 只用 4 条里最靠得住的 4 条；配对有两种拓扑（相邻/交叉），都试
    lines = sorted(lines, key=lambda z: -z["ninl"])[:4]
    for order in ([0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]):
        pts = []
        ok = True
        for t in range(4):
            l1 = lines[order[t]]
            l2 = lines[order[(t + 1) % 4]]
            A = np.stack([l1["n"], l2["n"]])
            b = -np.array([l1["c"], l2["c"]])
            if abs(np.linalg.det(A)) < 1e-6:
                ok = False
                break
            pts.append(np.linalg.solve(A, b))
        if not ok:
            continue
        q = np.array(pts, float)
        if not np.isfinite(q).all():
            continue
        qc = IDX.canon(q)
        if np.linalg.norm(qc[0] - qc[1]) < 4 or np.linalg.norm(qc[1] - qc[2]) < 4:
            continue
        res.append(qc)
    return res


def quad_fill(q, mk, mode="iou"):
    """四边形与掩膜的重合度。

    用 **IoU**（双向）而不是"四边形有多少落在掩膜里"：后者对"台面内侧的一小块"
    也给 1.0，会选中过小的解 —— 掩膜再干净也救不回来。
    """
    H, W = mk.shape[:2]
    m2 = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m2, np.round(q).astype(np.int32), 1)
    inter = float((m2 & (mk > 0)).sum())
    a1 = float(m2.sum())
    a2 = float((mk > 0).sum())
    if mode == "in":
        return inter / max(a1, 1.0)
    return inter / max(a1 + a2 - inter, 1.0)


def quad_cover(q, mk):
    """掩膜有多少落在四边形里（防止四边形只框住掩膜的一部分）。"""
    return quad_fill(q, mk, mode="in")


def pick_best(quads, mk, gray, W, H, bbox=None):
    best = None
    for q in quads:
        a = abs(cv2.contourArea(q.astype(np.float32)))
        rel = a / (W * H)
        if not (0.008 < rel < 0.80):
            continue
        fill = quad_fill(q, mk)          # IoU
        cov = quad_cover(q, mk)          # 掩膜被四边形覆盖的比例
        if fill < 0.62 or cov < 0.70:
            continue
        # 矩形投影验证。★ 不能只传 f=None：`pose_candidates` 里 `K_of(None,...)`
        #   会算出 NaN，导致 rms=nan、score=nan，所有候选被静默判废（实测 H 路线
        #   一直"选第一个"就是这个原因）。这里显式扫一组焦距取最好。
        rms = 99.0
        for f_try in (None, 0.55 * max(W, H), 0.75 * max(W, H), 1.0 * max(W, H),
                      1.3 * max(W, H), 1.75 * max(W, H), 2.3 * max(W, H)):
            cd_ = G.pose_candidates(q, f_try, W, H, G.L_TABLE, G.W_TABLE, top_n=1)
            if cd_ and np.isfinite(cd_[0]["rms"]):
                rms = min(rms, float(cd_[0]["rms"]))
        if rms > 8.0:
            continue
        ws = G.white_score(gray, q, search=3.0)
        # 分数：矩形投影残差（小好）+ 掩膜覆盖（大好）+ 白线证据（大好）
        s = -rms / 2.0 + 1.5 * fill + 1.0 * cov + 1.2 * min(ws, 80) / 80.0
        if bbox is not None:
            iou = float(__import__("tbl44_posegrid", fromlist=["x"]).quad_bbox_iou(q[None], bbox)[0])
            if iou < 0.10:
                continue
            s += 0.4 * iou
        if best is None or s > best[0]:
            best = (s, q, dict(rms=rms, fill=fill, cov=cov, ws=ws, area=rel))
    return best


def run_one(bgr, models, bbox=None, save=None):
    import tbl44_maskfit as MF
    mk, msc, box = MF.mask_from_rgb_models(bgr, models)
    if mk is None:
        return None, dict(ok=False, reason="无掩膜")
    H, W = mk.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mk2 = strip_legs(mk)
    pts = MF.mask_edge_points(mk2, n=420)
    if pts is None:
        return None, dict(ok=False, reason="掩膜太小")
    lines = ransac_lines(pts, n_line=5, diag=float(np.hypot(W, H)))
    if len(lines) < 4:
        return None, dict(ok=False, reason="直线不足(%d)" % len(lines))
    quads = quad_from_4lines(lines)
    if not quads:
        return None, dict(ok=False, reason="组不出四边形")
    best = pick_best(quads, mk2, gray, W, H, bbox=bbox)
    if best is None:
        return None, dict(ok=False, reason="候选全被拒")
    s, q, det = best
    return dict(quad=q, score=s, mask=mk, mask2=mk2, **det), dict(ok=True, n_lines=len(lines),
                                                                  n_quads=len(quads), **det)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default="maskline.json")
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
    bbs = {}
    p = os.path.join(OUT, "diag", "bbox.json")
    if os.path.exists(p):
        bbs = {r["sk"]: r for r in json.load(open(p, encoding="utf-8")) if r.get("ok")}
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %6s %6s %8s %6s %6s %8s"
          % ("场次", "直线", "四边", "PnP残差", "覆盖", "白线", "误差%"))
    for sk in sks:
        d = os.path.join(OUT, "data", G.dir_of(sk))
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
        bb = None
        if sk in bbs:
            bb = [x * (W / bbs[sk]["W"]) for x in bbs[sk]["bbox"]]
        r, info = run_one(bgr, models, bbox=bb)
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        if r is None:
            print("%-26s %s" % (sk, info.get("reason")))
            rows.append(dict(sk=sk, ok=False, reason=info.get("reason"), L=L))
            continue
        em, ex, _ = G.corner_err_px(qt, r["quad"])
        print("%-26s %6d %6d %8.2f %6.2f %6.1f %8.2f"
              % (sk, info["n_lines"], info["n_quads"], r["rms"], r["fill"], r["ws"],
                 em / L * 100))
        rows.append(dict(sk=sk, ok=True, L=L, W=W, H=H, err_px=float(em),
                         err_rel=float(em / L), quad=r["quad"].tolist(),
                         quad_truth=qt.tolist(), rms=float(r["rms"]),
                         fill=float(r["fill"]), ws=float(r["ws"])))
        if a.save_diag:
            od = os.path.join(OUT, "diag", "maskline")
            os.makedirs(od, exist_ok=True)
            im = bgr.copy()
            im[r["mask2"] > 0] = (0.7 * im[r["mask2"] > 0] + 0.3 * np.array([0, 180, 0])).astype(np.uint8)
            cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
            cv2.polylines(im, [r["quad"].astype(np.int32)], True, (0, 255, 255), 2)
            G.imwrite_safe(os.path.join(od, G.dir_of(sk) + ".jpg"), im, 92)
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    oks = [r for r in rows if r.get("ok")]
    if oks:
        print("\n成功 %d/%d，误差中位 %.2f%% 台长，≤2%% 的 %d 个"
              % (len(oks), len(rows), float(np.median([r["err_rel"] for r in oks])) * 100,
                 sum(1 for r in oks if r["err_rel"] <= 0.02)))


if __name__ == "__main__":
    main()
