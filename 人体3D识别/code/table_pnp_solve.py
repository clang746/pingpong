#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四角 + 已知球台尺寸 → 相机位姿（焦距、R、t）。替代 rect_aspect 的“对边平行就解不出”。

用户 2026-12-21：给出四个角就应该能还原 3D——“越靠下的线段就是越近的线，因为一定是从上往下拍的”。
标注约定（同样用户 2026-12-21 定）：标注员只沿看得见的边拖四条线，**不用说明哪条是近边/远边，
不点球网、不要求闭合**；近/远完全由本程序按图像 y 判（y 向下：越靠下越近，一定是从上往下拍）。
球场上的四条角点围成一个 2.74 m × 1.525 m 的真实矩形。已知对象尺寸时，四角对应给 8 个约束，
未知数只有位姿 6 个 + 焦距 1 个（主点固定画面中心）= 7 个，所以可解；rect_aspect 之所以
在“对边平行”时报退化，是因为它只用单应性的两个正交约束去反解 f，把“已知尺寸”这条信息丢了。

做法：
  1. 四角按图像 y 从大到小分成“近边两点 / 远边两点”（图像 y 向下，越靠下越近），
     再各边按 x 排序，得到 近左、近右、远右、远左。
  2. 两种语义假设（长宽已知，谁对着 2.74 m 由重投影误差定）：
       S：近边=长边 2.74、近远距离=短边 1.525（正侧面机位，左右长）
       E：近边=短边 1.525、近远距离=长边 2.74（端线机位，前后长）
  3. 对每个假设在焦距网格上做 solvePnP(IPPE)，只留相机在台面上方（z>0）的解，
     取重投影平均误差最小的 (f, R, t)。
  4. 用合理性检查拒绝离谱解：相机离台中心 0.8–12 m、焦距 200–5000 px、重投影 < 3 px。

输出与 session_pnp.json 同结构（video/size/focal/R/t/err_px/cam_z/handed/long01/corners），
可直接喂给 hum40_batch_h.py --pnp。

两条兜底重建（2026-12-22 并入，ADR-005 / docs/adr/0006）：
  2. 四边齐全、有一个角落在画面外（"外推"）：4 条有效线按相邻边环序两两求交，允许交点出画；
  3. 三线标注（"2 角 + 2 条延长边"）：视频只拍到半张台面时，标注员只拖了 3 条边——
     两个完整角 A、B + 从 A、B 出发的两条平行延长边。用这两处边的方向（夹角）+ 已知台面
     2.74×1.525 做透视运算重建缺的 C、D 两角（等价于"两角及以上单解，一角多解"）。
     给定焦距 f 唯一；f 未知剩 1 个自由度，按焦距先验（已有解 log-f 中位 850@960宽、σ 0.39）
     + "缺两角都在画面外" + 相机高 0.5–3 m / 离台心 0.8–12 m 筛几何自洽候选。
  solve_video 每帧优先级：quad4（旧口径）> extrap4 > tri2corner；有任何一帧走旧口径出解就
  只在 quad4 里挑，旧 131 段解逐字不变（180 段里 177 段可解，仍无解 v2/v35/v166）。

用法：
  python analysis/table_pnp_solve.py --corners "[[x,y],...]" --size 1280 720
  python analysis/table_pnp_solve.py --edge-db D:/pingpong_data/_wb_048/edge_labels.db --video 21 --size 1280 720
"""
import argparse
import json
import math
import os
import sqlite3
import sys

import numpy as np

TABLE_L, TABLE_W = 2.74, 1.525


def _cv2():
    import cv2
    return cv2


def order_corners(corners):
    """四角 → [近左, 近右, 远右, 远左]（图像 y 向下：y 大的两个是近边）。"""
    p = np.asarray(corners, float).reshape(-1, 2)
    if p.shape[0] != 4:
        raise ValueError("需要 4 个角点，收到 %d 个" % p.shape[0])
    idx = np.argsort(-p[:, 1])          # y 从大到小：近处在前
    near = p[idx[:2]]
    far = p[idx[2:]]
    near = near[np.argsort(near[:, 0])]  # 左 → 右
    far = far[np.argsort(far[:, 0])]
    return np.array([near[0], near[1], far[1], far[0]], float)


def _solve_at(f, obj, q, Wi, Hi):
    cv2 = _cv2()
    K = np.array([[f, 0, Wi / 2.0], [0, f, Hi / 2.0], [0, 0, 1.0]], float)
    ok, rv, tv = cv2.solvePnP(obj.astype(np.float64), q.astype(np.float64), K, None,
                              flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rv)
    t = tv.ravel()
    C = -R.T @ t
    if C[2] <= 0:                        # 相机必须在台面上方（用户：从上往下拍）
        return None
    pr, _ = cv2.projectPoints(obj.astype(np.float64), rv, tv, K, None)
    err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1)))
    return dict(err=err, f=float(f), R=R, t=t, cam=C)


def _hyp(size, focal_range, n_grid, require_err, name, e_horiz, e_depth, q,
         dist_max=12.0, hard=True):
    """一个语义假设下的最优解。name: S=近边是长边(正侧机位) / E=近边是短边(端线机位)。

    hard=True（第一档，默认）：只收 err≤require_err 且相机离台 0.8–dist_max 的点——与旧口径逐字一致，
        保证已经能解的 62 段解不变。
    hard=False（第二档，兜底）：不硬拒，网格内取「err + 先验罚项」最小，用于扁四角这种
        焦距-距离强耦合、好解落在硬窗外的帧（v199 f49：err=0.63px @f=3130、离台 24 m）。
    """
    Wi, Hi = float(size[0]), float(size[1])
    obj = np.array([[0, 0, 0], [e_horiz, 0, 0], [e_horiz, e_depth, 0], [0, e_depth, 0]], float)
    fs = np.exp(np.linspace(np.log(focal_range[0]), np.log(focal_range[1]), n_grid))

    def _pen(r, d):
        pen = 0.0
        f = float(r["f"])
        if f > 2200.0:
            pen += 2.5 * math.log(f / 2200.0) ** 2 * 5.0
        elif f < 300.0:
            pen += 2.5 * math.log(300.0 / f) ** 2 * 5.0
        z = float(r["cam"][2])
        if z > 3.0:
            pen += 2.0 * math.log(z / 3.0) ** 2 * 5.0
        elif z < 0.5:
            pen += 2.0 * math.log(0.5 / max(z, 1e-3)) ** 2 * 5.0
        if d > 12.0:
            pen += 2.0 * math.log(d / 12.0) ** 2 * 5.0
        elif d < 0.8:
            pen += 2.0 * math.log(0.8 / max(d, 1e-3)) ** 2 * 5.0
        return pen

    best = None
    for f in fs:
        r = _solve_at(float(f), obj, q, Wi, Hi)
        if r is None:
            continue
        cx, cy = e_horiz / 2.0, e_depth / 2.0
        d = math.hypot(r["cam"][0] - cx, r["cam"][1] - cy)
        if hard:
            if r["err"] > require_err or not (0.8 <= d <= dist_max):
                continue
            r.update(name=name, long01=(name == "S"), dist=float(d), pen=0.0, score=float(r["err"]))
            if best is None or r["err"] < best["err"]:
                best = r
        else:
            if not (0.5 <= d <= 60.0):
                continue
            r.update(name=name, long01=(name == "S"), dist=float(d), pen=_pen(r, d))
            r["score"] = float(r["err"] + r["pen"])
            if best is None or r["score"] < best["score"]:
                best = r
    if best is None:
        return None
    lo, hi = best["f"] * 0.9, best["f"] * 1.1        # 焦距细化
    for f in np.linspace(lo, hi, 80):
        r = _solve_at(float(f), obj, q, Wi, Hi)
        if r is None:
            continue
        cx, cy = e_horiz / 2.0, e_depth / 2.0
        d = math.hypot(r["cam"][0] - cx, r["cam"][1] - cy)
        if hard:
            if r["err"] > require_err or not (0.8 <= d <= dist_max):
                continue
            r.update(name=name, long01=(name == "S"), dist=float(d), pen=0.0, score=float(r["err"]))
            if r["err"] < best["err"]:
                best = r
        else:
            if not (0.5 <= d <= 60.0):
                continue
            r.update(name=name, long01=(name == "S"), dist=float(d), pen=_pen(r, d))
            r["score"] = float(r["err"] + r["pen"])
            if r["score"] < best["score"]:
                best = r
    return best


def _candidate_dict(b, q, size):
    return dict(
        video=None, size=[int(size[0]), int(size[1])],
        focal=round(float(b["f"]), 3),
        long01=bool(b["long01"]),
        handed=-1.0,
        err_px=round(float(b["err"]), 3),
        cam_z=round(float(b["cam"][2]), 3),
        dist_m=round(float(b["dist"]), 3),
        R=b["R"].tolist(), t=[float(x) for x in b["t"]],
        corners=q.tolist(),
        source="corners+solvePnP(已知台面尺寸2.74x1.525)",
    )


def solve(corners, size=(1280, 720), focal_range=(200.0, 5000.0), n_grid=600,
          require_err=5.0, allow_wide=True):
    """四角 + 已知尺寸 → 位姿。

    两档：
      第一档（与旧口径一致）：err ≤ 5 px、相机离台 0.8–12 m；两种语义假设各出一个候选，
        先验（f 300–2200、相机高 0.5–3）满足的优先，其次取 err 最小。62 段已解视频解不变。
      第二档（仅第一档无解时兜底，allow_wide=True）：不硬拒距离窗，在 f ∈ [200, 5000] 网格上
        取「err + 先验罚项」最小（f 可到 5000）；接受条件 err ≤ 6 且 score ≤ 12。
        扁四角的焦距-距离强耦合时，好解常落在 12 m 窗外（v199 f49 全局最优 err 0.63 px @f3130、
        离台 24 m），第一档会把它判死——这是旧口径的缺陷，第二档用来接这类几何自洽的精确四角。
    返回的 dict 含 chosen、candidates、tier（1=硬窗解, 2=兜底解）。
    """
    q = order_corners(corners)
    cands = []
    for name, e_horiz, e_depth in (("S", TABLE_L, TABLE_W), ("E", TABLE_W, TABLE_L)):
        b = _hyp(size, focal_range, n_grid, require_err, name, e_horiz, e_depth, q,
                 dist_max=12.0, hard=True)
        if b is not None:
            cands.append(b)
    tier = 1
    if not cands and allow_wide:
        for name, e_horiz, e_depth in (("S", TABLE_L, TABLE_W), ("E", TABLE_W, TABLE_L)):
            b = _hyp(size, focal_range, n_grid, require_err, name, e_horiz, e_depth, q,
                     dist_max=60.0, hard=False)
            if b is not None:
                cands.append(b)
        tier = 2
    if not cands:
        return None

    def prior_ok(b):
        return (300.0 <= b["f"] <= 2200.0) and (0.5 <= b["cam"][2] <= 3.0)

    if tier == 1:
        pool = [b for b in cands if prior_ok(b)] or cands
        best = min(pool, key=lambda x: x["err"])
        if best["err"] > require_err:
            return None
    else:
        best = min(cands, key=lambda x: x["score"])
        if best["err"] > 6.0 or best["score"] > 12.0:
            return None
    out = _candidate_dict(best, q, size)
    out["chosen"] = best["name"]
    out["tier"] = tier
    out["score"] = round(float(best.get("score", best["err"])), 3)
    out["prior_pen"] = round(float(best.get("pen", 0.0)), 3)
    out["candidates"] = [
        dict(name=b["name"], focal=round(float(b["f"]), 3), err_px=round(float(b["err"]), 3),
             cam_z=round(float(b["cam"][2]), 3), dist_m=round(float(b["dist"]), 3),
             prior_ok=bool(prior_ok(b)), score=round(float(b.get("score", b["err"])), 3),
             prior_pen=round(float(b.get("pen", 0.0)), 3))
        for b in cands]
    return out


# --------------------------------------------------------------------------
# 人工拖线的两条兜底重建（2026-12-22 并入，ADR-005 / docs/adr/0006）：
#   (A) 四边齐全、有一个角落在画面外 → 按相邻边环序求交（允许角出画）
#   (B) 三线 = 2 个完整角 + 2 条指向未拍半区的延长边 → 透视重建缺的两角
# 只有现状「两两交点 → 画面内凸包 4 点 → solve()」失手时才走；已能解的帧结果不变。
# --------------------------------------------------------------------------
_TRI_FS = np.exp(np.linspace(np.log(250.0), np.log(4000.0), 500))   # 960 宽画幅的焦距网格
_TRI_F_MED, _TRI_F_SIG = 850.0, 0.39    # 已有 98 条解的 log-f 先验（中位 850，乘性 1σ ×1.47）


def _extrap_quads(segs, Wi, Hi):
    """4 条有效线按相邻边环序求交，允许交点在画面外（ADR-005 D4）。

    现状要求交点落在线段外推 ±30%（t∈[-0.3,1.3]）且画面内凸包恰好 4 顶点；出一个画角就凑不出。
    这里对 4 条线试三种环序，只要求围成凸四边形（面积≥900 px²、顶点在 ±3 画幅内）。
    """
    if len(segs) != 4:
        return []
    out = []
    for ring in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3)):
        pts = []
        ok = True
        for k in range(4):
            p = _line_inter(segs[ring[k]], segs[ring[(k + 1) % 4]])
            if p is None:
                ok = False
                break
            pts.append(p)
        if not ok:
            continue
        P = np.array(pts, float)
        crs = []
        for k in range(4):
            o, a, b = P[k], P[(k + 1) % 4], P[(k + 2) % 4]
            crs.append((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))
        if not (all(c > 1e-6 for c in crs) or all(c < -1e-6 for c in crs)):
            continue
        area = 0.5 * abs(sum(P[k][0] * P[(k + 1) % 4][1] - P[(k + 1) % 4][0] * P[k][1]
                             for k in range(4)))
        if area < 900.0:
            continue
        if (np.any(P[:, 0] < -3 * Wi) or np.any(P[:, 0] > 4 * Wi)
                or np.any(P[:, 1] < -3 * Hi) or np.any(P[:, 1] > 4 * Hi)):
            continue
        out.append(P)
    return out


def _tri_build(segs):
    """3 条有效线段 → (A, B, farA, farB) 或 None。

    三线结构 = 两个共享端点的角 A、B（已标边 AB） + 两条从 A、B 出发、指向未拍半区的
    延长边（farA、farB 是它们各自不接角的自由端）。
    """
    if len(segs) != 3:
        return None
    S = [(np.asarray(a, float), np.asarray(b, float)) for a, b in segs]
    pts = []
    for i, (a, b) in enumerate(S):
        for e, p in enumerate((a, b)):
            hit = None
            for k, (q, l) in enumerate(pts):
                if np.linalg.norm(p - q) < 6.0:
                    hit = k
                    break
            if hit is None:
                pts.append([np.array(p), [(i, e)]])
            else:
                pts[hit][1].append((i, e))
    shared = [(p, l) for p, l in pts if len(l) == 2]
    if len(shared) != 2:
        return None
    (pA, lA), (pB, lB) = shared
    iA = set(i for i, _ in lA)
    iB = set(i for i, _ in lB)
    link = list(iA & iB)
    if len(link) != 1:
        return None
    eA = list(iA - {link[0]})[0]
    eB = list(iB - {link[0]})[0]

    def far(si, c):
        a, b = S[si]
        return b if np.linalg.norm(a - c) < 6.0 else a

    return pA, pB, far(eA, pA), far(eB, pB)


def _tri_recon(A, B, farA, farB, f, L, Wd, Wi, Hi):
    """给定焦距 f（像素）由 2 角 + 2 条平行延长边重建另两角 C、D（ADR-005 D1）。

    A、B 相邻两角；AB 真实长 L；延长方向真实长 Wd；两条延长边所在直线的交点是该方向灭点。
    返回 dict(C, D, h, d)（h 相机高、d 离台心，均在以 A 为原点的台面系）或 None。
    """
    cx, cy = Wi / 2.0, Hi / 2.0
    la = np.cross([A[0], A[1], 1.0], [farA[0], farA[1], 1.0])
    lb = np.cross([B[0], B[1], 1.0], [farB[0], farB[1], 1.0])
    v = np.cross(la, lb)
    Ki = np.array([[1.0 / f, 0, -cx / f], [0, 1.0 / f, -cy / f], [0, 0, 1.0]])
    ra = Ki @ [A[0], A[1], 1.0]; ra /= np.linalg.norm(ra)
    rb = Ki @ [B[0], B[1], 1.0]; rb /= np.linalg.norm(rb)
    if abs(v[2]) > 1e-12:
        Y = Ki @ np.array([v[0] / v[2], v[1] / v[2], 1.0])
    else:
        Y = Ki @ np.array([v[0], v[1], 0.0])
    nY = np.linalg.norm(Y)
    if nY < 1e-12:
        return None
    Y /= nY
    if abs(v[2]) > 1e-12:
        vimg = v[:2] / v[2]
        if np.dot(vimg - A, farA - A) < 0:
            Y = -Y
    elif np.dot(Y[:2], farA - A) < 0:
        Y = -Y
    n = np.cross(ra, rb); nn = np.linalg.norm(n)
    if nn < 1e-12:
        return None
    n /= nn
    X0 = np.cross(n, Y); nx = np.linalg.norm(X0)
    if nx < 1e-12:
        return None
    X0 /= nx
    M = np.stack([rb, -ra], 1)              # alpha*rb - beta*ra = L * (±X0)
    for sgn in (1, -1):
        sol, *_ = np.linalg.lstsq(M, L * sgn * X0, rcond=None)
        beta, alpha = sol
        if alpha <= 0 or beta <= 0:
            continue
        A3 = alpha * ra; B3 = beta * rb
        C3 = B3 + Wd * Y; D3 = A3 + Wd * Y
        if min(A3[2], B3[2], C3[2], D3[2]) <= 0.02:
            continue

        def pix(P):
            return np.array([f * P[0] / P[2] + cx, f * P[1] / P[2] + cy])

        ex = (B3 - A3) / np.linalg.norm(B3 - A3)
        ez = np.cross(ex, Y); ez /= np.linalg.norm(ez)
        h = -float(ez @ A3)
        if h < 0:
            ez = -ez; h = -h
        Mrot = np.stack([ex, Y, ez], 0)
        Ct = -Mrot @ A3
        Ct[2] = h
        d = float(np.hypot(Ct[0] - L / 2.0, Ct[1] - Wd / 2.0))
        return dict(C=pix(C3), D=pix(D3), h=h, d=d)
    return None


def _tri_candidates(segs, size):
    """三线重建的全部几何自洽候选（按焦距先验罚从小到大）。

    f 未知剩 1 个自由度（ADR-005 如实说明）：f 网格 × 两种语义假设 E/S，
    约束：缺的两角都在画面外（±3 画幅内）、相机高 0.5–3 m、离台心 0.8–12 m；
    先验罚 = (log(f/850)/0.39)^2。
    """
    st = _tri_build(segs)
    if st is None:
        return []
    A, B, farA, farB = st
    Wi, Hi = float(size[0]), float(size[1])
    inside = lambda p: (0.0 <= p[0] <= Wi) and (0.0 <= p[1] <= Hi)
    good = []
    for name, L, Wd in (("E", TABLE_W, TABLE_L), ("S", TABLE_L, TABLE_W)):
        for f in _TRI_FS:
            r = _tri_recon(A, B, farA, farB, float(f), L, Wd, Wi, Hi)
            if r is None:
                continue
            c, d2 = r["C"], r["D"]
            if not (-3 * Wi <= c[0] <= 4 * Wi and -3 * Hi <= c[1] <= 4 * Hi):
                continue
            if not (-3 * Wi <= d2[0] <= 4 * Wi and -3 * Hi <= d2[1] <= 4 * Hi):
                continue
            if inside(c) or inside(d2):
                continue
            if not (0.5 <= r["h"] <= 3.0 and 0.8 <= r["d"] <= 12.0):
                continue
            pen = (math.log(float(f) / _TRI_F_MED) / _TRI_F_SIG) ** 2
            good.append(dict(f=float(f), hyp=name, C=c, D=d2, h=r["h"], d=r["d"], pen=pen,
                             quad=np.array([A, B, c, d2], float)))
    good.sort(key=lambda g: g["pen"])
    return good


def _solve_key(sol):
    """solve() 结果的比较键：第一档按 err 最小，第二档按 score 最小。"""
    tier = sol.get("tier", 1)
    if tier == 1:
        return (0, float(sol["err_px"]))
    return (1, float(sol.get("score", sol["err_px"])))


def solve_video(db_path, video_id, size=None, frame_ids=None, top=5, dim_by_frame=None):
    """一段视频的多帧四角联合求解：逐帧求四角 + solve，第一档解里取 err 最小（无则取第二档）。

    为什么逐帧：corners_from_edge_db 只返回"第一个能凑出 4 角的帧"，那一帧可能画得差/太扁
    （v199 f49 解不出但 f362 能解；v49 11 帧 10 帧能解；v36 27 帧里 f2126 能解）。

    每帧三条路（前一条出解就不走后一条）：
      1. quad4    两两交点（外推 ±30%）→ 画面内凸包 4 点 → solve()（旧口径，结果不变）
      2. extrap4  4 条有效线按相邻边环序求交、允许角出画 → solve()（ADR-005 D4）
      3. tri2corner 3 条有效线 = 2 角 + 2 条延长边 → 透视重建缺角 → solve()（ADR-005 D1–D3）
    返回 dict：{best: 帧结果 or None, n_quads, n_frames, n_tier1, n_tier2, tried}
    """
    con = sqlite3.connect("file:%s?mode=ro" % db_path.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "select frame_id, lines from edge_line where video_id=? and deleted_at is null order by id",
        (int(video_id),)).fetchall()
    con.close()
    by = {}
    for r in rows:
        for s_ in json.loads(r["lines"]):
            a, b = np.asarray(s_[0], float), np.asarray(s_[1], float)
            if np.linalg.norm(a - b) < 2.0:
                continue
            segs = by.setdefault(r["frame_id"], [])
            if any(min(np.linalg.norm(a - u[0]) + np.linalg.norm(b - u[1]),
                       np.linalg.norm(a - u[1]) + np.linalg.norm(b - u[0])) < 6.0 for u in segs):
                continue
            segs.append((a, b))
    fids = [frame_ids] if isinstance(frame_ids, str) else (list(frame_ids) if frame_ids else sorted(by.keys()))
    tried = []
    for fid in fids:
        segs = by.get(fid, [])
        if not segs:
            continue
        sz = size
        if sz is None:
            sz = (dim_by_frame or {}).get(fid, (960, 540))
        sol = None
        method = None
        pts = []
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                pp = _line_inter(segs[i], segs[j])
                if pp is None:
                    continue
                ok = True
                for sg in (segs[i], segs[j]):
                    d = sg[1] - sg[0]
                    L2 = float(d @ d)
                    t = float((pp - sg[0]) @ d) / max(L2, 1e-9)
                    if not (-0.3 <= t <= 1.3):
                        ok = False
                        break
                if ok:
                    pts.append(pp)
        uniq = []
        for pp in pts:
            if not any(np.linalg.norm(pp - u) < 3.0 for u in uniq):
                uniq.append(pp)
        hull = _convex_hull4(uniq) if len(uniq) >= 4 else None
        if hull is not None:
            s0 = solve(hull, sz)
            if s0 is not None:
                sol = dict(s0)
                sol["method"] = "quad4"
                method = "quad4"
        # (2) 四边齐全、角出画：环序求交外推
        if sol is None and len(segs) == 4:
            for P in _extrap_quads(segs, float(sz[0]), float(sz[1])):
                s2 = solve(P, sz)
                if s2 is not None and (sol is None or _solve_key(s2) < _solve_key(sol)):
                    sol = dict(s2)
                    sol["method"] = "extrap4"
                    sol["corners"] = np.asarray(sol["corners"], float).tolist()
                    method = "extrap4"
        # (3) 三线 = 2 角 + 2 条延长边：透视重建缺角
        if sol is None and len(segs) == 3:
            cands = _tri_candidates(segs, sz)
            if cands:
                fs = sorted(g["f"] for g in cands)
                # f 有 1 个自由度：取可行区间的 最小/四分位/中位/上四分位/最大 + 先验中位 850 附近的代表点
                # （个别 f 下重建四角会让 solve() 的「近边按 y」排序失效，换相邻 f 即正常，如 v154/v171）
                tgts = [fs[0], fs[len(fs) // 4], fs[len(fs) // 2], fs[(3 * len(fs)) // 4], fs[-1], _TRI_F_MED]
                pick = []
                for t in tgts:
                    g = min(cands, key=lambda g2: abs(math.log(g2["f"]) - math.log(max(t, 1.0))))
                    if all(abs(g["f"] - q["f"]) > 1e-9 for q in pick):
                        pick.append(g)
                pick.sort(key=lambda g: g["pen"])   # 先验罚从小到大：优先焦距贴近中位 850 的候选
                for g in pick:
                    s2 = solve(g["quad"], sz)
                    if s2 is None:
                        continue
                    s2 = dict(s2)
                    s2["method"] = "tri2corner"
                    s2["tri"] = dict(hyp=g["hyp"], f=round(g["f"], 1), h=round(float(g["h"]), 3),
                                     d=round(float(g["d"]), 3), f_lo=round(fs[0], 1),
                                     f_hi=round(fs[-1], 1), pen=round(g["pen"], 3))
                    # 重建四角的重投影误差≈0 是构造出来的，不能拿 err 比；按「先验最近」取第一个能解的。
                    sol = s2
                    method = "tri2corner"
                    break
        if sol is None:
            tried.append(dict(frame=fid, ok=False,
                              why="解不出（%d 条有效线：两两求交/环序外推/三线重建均无解）" % len(segs)))
            continue
        tried.append(dict(frame=fid, ok=True, sol=sol, err=sol["err_px"], score=sol.get("score"),
                          tier=sol.get("tier", 1), focal=sol["focal"], dist=sol["dist_m"],
                          cam_z=sol["cam_z"], chosen=sol["chosen"], method=method,
                          pen=(sol.get("tri") or {}).get("pen", 0.0)))
    ok = [t for t in tried if t["ok"]]
    # 优先级：quad4 > extrap4 > tri2corner。只要有任何一帧走旧口径 quad4 出了解，就只在 quad4 里挑
    # （与改动前逐字一致，不用重建解去顶掉旧解——重建四角的 err≈0 是构造出来的，不能跨方法比 err）。
    for m in ("quad4", "extrap4", "tri2corner"):
        sub = [t for t in ok if t.get("method") == m]
        if sub:
            ok = sub
            break
    t1 = [t for t in ok if t.get("tier", 1) == 1]
    t2 = [t for t in ok if t.get("tier", 1) == 2]
    t1.sort(key=lambda t: t["err"])
    t2.sort(key=lambda t: t["score"])
    if ok and ok[0].get("method") == "tri2corner":
        # 三线重建：err 是构造的，按先验罚（焦距离中位 850 多近）取，其次才看 err。
        t1.sort(key=lambda t: (t.get("pen", 0.0), t["err"]))
        t2.sort(key=lambda t: (t.get("pen", 0.0), t["score"] or t["err"]))
    best = t1[0] if t1 else (t2[0] if t2 else None)
    return dict(best=best, n_quads=len(ok), n_frames=len(by), n_tier1=len(t1), n_tier2=len(t2),
                tried=tried[:top] if len(tried) > top else tried)


def _line_inter(s1, s2):
    """两条线段所在直线的交点；平行返回 None。"""
    p, p2 = s1
    q, q2 = s2
    d1, d2 = p2 - p, q2 - q
    A = np.array([d1, -d2]).T
    det = np.linalg.det(A)
    if abs(det) < 1e-9:
        return None
    t = np.linalg.solve(A, q - p)
    return p + t[0] * d1


def corners_from_edge_db(db_path, video_id, frame_id=None):
    """/edge 拖的边线（可能打断）→ 四个角。返回 (corners4, frame_id) 或 (None, None)。

    每条边可能被拆成几段，相邻两条边可能没在端点严格相接（用户沿可见条带随手拖两点）。
    做法：把同一帧里的线段两两求所在直线的交点，交点落在两条线段附近（允许外推 30%）
    就当作角候选；去重后取凸包，凸包正好 4 个顶点才算找到。
    """
    con = sqlite3.connect("file:%s?mode=ro" % db_path.replace("\\", "/"), uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "select frame_id, lines from edge_line where video_id=? and deleted_at is null order by id",
        (int(video_id),)).fetchall()
    by = {}
    for r in rows:
        for s in json.loads(r["lines"]):
            a, b = np.asarray(s[0], float), np.asarray(s[1], float)
            # 过滤零长线（首尾同点）与近似重复线（两次拖到同一条边）
            if np.linalg.norm(a - b) < 2.0:
                continue
            segs = by.setdefault(r["frame_id"], [])
            if any(min(np.linalg.norm(a - u[0]) + np.linalg.norm(b - u[1]),
                       np.linalg.norm(a - u[1]) + np.linalg.norm(b - u[0])) < 6.0 for u in segs):
                continue
            segs.append((a, b))
    cands = [frame_id] if frame_id else sorted(by.keys())
    for fid in cands:
        segs = by.get(fid, [])
        pts = []
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                p = _line_inter(segs[i], segs[j])
                if p is None:
                    continue
                # 交点须落在两条线段附近（沿线参数 -0.3–1.3）
                ok = True
                for s in (segs[i], segs[j]):
                    d = s[1] - s[0]
                    L2 = float(d @ d)
                    t = float((p - s[0]) @ d) / max(L2, 1e-9)
                    if not (-0.3 <= t <= 1.3):
                        ok = False
                        break
                if ok:
                    pts.append(p)
        uniq = []
        for p in pts:
            if not any(np.linalg.norm(p - u) < 3.0 for u in uniq):
                uniq.append(p)
        if len(uniq) >= 4:
            hull = _convex_hull4(uniq)
            if hull is not None:
                return np.array(hull, float), fid
    return None, None


def _convex_hull4(pts):
    """最多 4 个角：Andrew 单调链求凸包，凸包顶点按环序。"""
    P = sorted([tuple(p) for p in pts])

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) == 4:
        return hull
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corners", default="", help='JSON [[x,y],...] 四角')
    ap.add_argument("--edge-db", default="", help="edge_labels.db 路径（从拖线推四角）")
    ap.add_argument("--video", type=int, default=0)
    ap.add_argument("--frame", default="")
    ap.add_argument("--size", nargs=2, type=int, default=[1280, 720])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.corners:
        c = json.loads(a.corners)
        r = solve(c, a.size)
    elif a.edge_db and a.video:
        rv = solve_video(a.edge_db, a.video, tuple(a.size), [a.frame] if a.frame else None)
        b = rv.get("best")
        if b is None:
            raise SystemExit("从 %s 的 v%d 拖线里没有可解的帧（有 4 角帧 %d / %d 帧）"
                             % (a.edge_db, a.video, rv.get("n_quads", 0), rv.get("n_frames", 0)))
        print("最佳帧 %s（%d/%d 帧可解）" % (b["frame"], rv["n_quads"], rv["n_frames"]))
        r = b["sol"]
    else:
        raise SystemExit("给 --corners 或 --edge-db --video")
    if r is None:
        raise SystemExit("解不出（重投影>3px 或相机在台下）")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(r, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())