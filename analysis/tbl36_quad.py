#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 2 步：球台掩膜 → 四个角（纯 CPU、纯几何）。

思路（任务单写的）：掩膜边界是一圈锯齿，直接取外接四边形几个像素的误差就出来了。
所以把边界点**分成四条边**，每条边用**直线拟合**（RANSAC 去坏点），
四条直线两两相交得四个角 —— 角被挡住、甚至出了画面，也能从直线算出来。

三个麻烦：
  球网     —— 掩膜可能被网隔成两半，取面积够大的几块一起拟合（网柱造成的凸起是坏点，
              RANSAC 会扔掉）；只抠到半张台时，长宽比会远离 1.797 / 0.556，被判掉。
  人挡边   —— 落在"不可信人框"里的边界点不参加拟合。
  台角出画 —— 交点落在画面外超过边长 2% → 判"没拍全"。

本文件**不读任何真值**，可以放心被出提议那一侧 import。
自测：`python analysis/tbl36_quad.py --self-test`（四项必须全过）
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbl36_geom as G          # noqa: E402
import table_detect as TD       # noqa: E402  任务单允许 import 的旧模块

DEFAULT_CFG = {
    "min_area_frac": 0.004,        # 掩膜面积 / 全图，小于这个不当候选
    "component_frac": 0.15,        # 只取面积 >= 最大块 15% 的连通块（球网两半）
    "ransac_thresh_px": 2.0,       # 直线拟合内点门槛（相对图片长边缩放，见 _scale)
    "ransac_iters": 80,
    "assign_tol": 0.25,            # 分边时允许投影超出边长的比例
    "support_min": 0.40,           # 一条边"撑得住"的最低支持比例
    "out_of_frame_margin": 0.02,   # 交点出画超过边长的 2% 判"没拍全"
    "person_dilate_frac": 0.03,    # 人框外扩（相对图片长边）
    "iterations": 2,               # 分边→拟合的迭代次数
    "aspect_target": 1.797,        # 2.74 / 1.525
    "aspect_tol": 0.18,            # 相对误差容忍
    "focal_long_min": 0.30,        # 焦距 / 画面长边 的下限（014 量到人标的是 0.49-0.98，留宽）
    "focal_long_max": 2.00,
    "white_refine": True,          # 沿法线找白边外沿做细修（只按调参组/公开画面定）
    "white_search_px": 6,
    "plane_min_pts": 400,          # 平面拟合至少要这么多深度点
    "depth_tol_frac": 0.03,        # 平面内点门槛：掩膜深度极差的 3%
    "min_inlier_frac": 0.35,       # 掩膜里平面内点至少占 35%，否则这块不是台面
}


def _scale(cfg, W, H):
    """把"像素"参数按画面长边缩放到 1920 口径再回到本图。"""
    k = max(W, H) / 1920.0
    c = dict(cfg)
    c["ransac_thresh_px"] = cfg["ransac_thresh_px"] * k
    c["person_dilate_frac"] = cfg["person_dilate_frac"]
    return c


def boundary_points(mask):
    """掩膜边界上的点（内边界，取轮廓点）。"""
    m = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros((0, 2), np.float32)
    pts = np.vstack([c.reshape(-1, 2) for c in cnts])
    return pts.astype(np.float32)


def main_components(mask, cfg):
    """取面积够大的连通块（球台被网分开时是两块）。→ (union mask, 块数)"""
    m = (mask > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    amax = areas.max()
    keep = [i + 1 for i, a in enumerate(areas) if a >= cfg["component_frac"] * amax]
    out = np.isin(lab, keep).astype(np.uint8)
    return out, len(keep)


def table_region_by_depth(mask, depth, W, H, cfg=None):
    """用深度平面内点把台面从桌腿/球网/碎屑里剥出来。

    桌面是一块平面：透视下平面上各点的**反深度**是图像坐标 (u,v) 的线性函数
    （平面的单应性决定的，和内参无关）。先在掩膜内稳健拟合这个平面，再把
    残差大的点剔掉 —— 桌腿在台面延伸面之外（更近）、球网在台面上方（深度
    对不上平面在该像素的预测），都会被剔掉。剩最大连通域作为「台面」。

    depth: (dh,dw) 反深度图，任意尺度都行（只看相对关系），分辨率可以和
    (W,H) 不同，内部会各自对齐。
    返回 dict(ok, mask[W×H uint8], inlier_frac, plane, reason)。
    """
    cfg = _scale(dict(DEFAULT_CFG, **(cfg or {})), W, H)
    info = {"ok": False, "reason": "", "mask": None, "inlier_frac": 0.0, "plane": None}
    if depth is None:
        info["reason"] = "没有深度"
        return info
    dh, dw = np.asarray(depth).shape[:2]
    m = cv2.resize(mask, (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
    d = np.asarray(depth, np.float64)
    sel = m & np.isfinite(d) & (d > 0)
    ys, xs = np.where(sel)
    if len(xs) < cfg["plane_min_pts"]:
        info["reason"] = "掩膜内深度点太少(%d)" % len(xs)
        return info
    dv = d[ys, xs]
    A = np.stack([xs, ys, np.ones_like(xs)], 1).astype(np.float64)
    keep = np.ones(len(dv), bool)
    coef = None
    for _ in range(4):                       # 截断最小二乘：桌腿占比大也能收敛到台面
        coef, *_ = np.linalg.lstsq(A[keep], dv[keep], rcond=None)
        r = dv - A @ coef
        sd = 2.5 * (np.std(r[keep]) + 1e-9)
        new = np.abs(r) < sd
        if new.sum() < max(100, 0.15 * len(dv)):
            break
        if np.array_equal(new, keep):
            break
        keep = new
    rng = float(np.percentile(dv, 95) - np.percentile(dv, 5)) + 1e-9
    tol = max(cfg["depth_tol_frac"] * rng, 1e-9)
    r = dv - A @ coef
    inl = np.abs(r) < tol
    info["inlier_frac"] = float(inl.mean())
    if info["inlier_frac"] < cfg["min_inlier_frac"]:
        info["reason"] = "平面内点只占 %.0f%%" % (100 * info["inlier_frac"])
        return info
    ref = np.zeros(dh * dw, np.uint8)
    ref[ys * dw + xs] = inl            # 内点写回（按降采样后的平面索引）
    ref = ref.reshape(dh, dw)
    ref = cv2.resize(ref, (W, H), interpolation=cv2.INTER_NEAREST)
    ref, ncomp = main_components(ref, cfg)
    ref0 = ref.copy()                    # 去毛刺前的内点（粗定位/精修都用它）
    if int(ref.sum()) < 100:
        info["reason"] = "内点区域太小"
        return info
    # ---- 粗定位 + 精修（都在「开运算+凸包填充」后的干净区域上做）----
    # 台面是凸四边形的投影。开运算去掉毛刺（桌腿贴边留下的细条），
    # 凸包桥接球网挖出的缝；这个区域的边界是干净的真边界。
    k = max(3, int(round(0.015 * max(W, H))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    r_open = (k - 1) / 2.0
    mo = cv2.morphologyEx(ref, cv2.MORPH_OPEN, ker)
    ys3, xs3 = np.where(mo > 0)
    if len(xs3) < 100:
        info["reason"] = "开运算后台面只剩 %d 点" % len(xs3)
        return info
    hull = cv2.convexHull(np.stack([xs3, ys3], 1).astype(np.int32))
    Rm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(Rm, [hull], 1)
    ref = Rm
    Cx, Cy = float(xs3.mean()), float(ys3.mean())      # 区域质心（定外推方向）
    bpts = boundary_points(Rm).astype(np.float64)      # 干净边界点

    peri = cv2.arcLength(hull, True)
    quad0 = None
    for eps in (0.01, 0.02, 0.03, 0.05):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad0 = ap.reshape(-1, 2).astype(float)
            break
    if quad0 is None:
        quad0 = cv2.boxPoints(cv2.minAreaRect(
            np.stack([xs3, ys3], 1).astype(np.float32)))

    def _lines_of(quad):
        Ls = []
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            dv = b - a
            n = np.array([-dv[1], dv[0]], float)
            n /= (np.linalg.norm(n) + 1e-9)
            Ls.append([n[0], n[1], -(n[0] * a[0] + n[1] * a[1])])
        return Ls

    band = r_open * 1.8 + 6.0

    def _refit(quad):
        """在 bpts 上重拟 4 条线。→ (lines, rms, corners)"""
        q = np.asarray(quad, float)
        out, rmss = [], []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            dv = b - a
            Le = np.linalg.norm(dv) + 1e-9
            u = dv / Le
            rel = bpts - a
            t = rel @ u
            d = np.abs(rel @ np.array([-u[1], u[0]]))
            sel = (d < band) & (t > -0.06 * Le) & (t < 1.06 * Le)
            if sel.sum() < 30:
                out.append(_lines_of(q)[i])
                rmss.append(float("nan"))
                continue
            r = G._fit_line_ransac(bpts[sel], thresh=cfg["ransac_thresh_px"],
                                   iters=cfg["ransac_iters"], seed=i)
            if r is None:
                out.append(_lines_of(q)[i])
                rmss.append(float("nan"))
                continue
            out.append(list(r[:3]))
            # 紧内点的 rms（这条边界直不直）
            nrm = np.array(r[:2])
            dd = np.abs(bpts[sel] @ nrm + r[2])
            tight = dd < cfg["ransac_thresh_px"] * 1.5
            rmss.append(float(np.sqrt(np.mean(dd[tight] ** 2))) if tight.any()
                        else float("nan"))
        cs = [G._inter(out[i], out[(i + 1) % 4]) for i in range(4)]
        return out, rmss, cs

    L1, rmss1, c1 = _refit(quad0)
    if all(c is not None for c in c1):
        L2, rmss2, c2 = _refit(np.array(c1, float))
        lines, rmss = (L2, rmss2) if all(c is not None for c in c2) else (L1, rmss1)
    else:
        lines, rmss = L1, rmss1
    # 注意：开运算 = 腐蚀+膨胀，对凸区域的平坦边界**不产生净缩进**，
    # 它只移除比核小的细结构（毛刺）。所以上面的线就是真边线，不要再外推。
    final_lines = lines

    py, px = np.where(ref0 > 0)
    P = np.stack([px, py], 1).astype(np.float64)   # 全部内点（参考用）
    info.update({"ok": True, "mask": ref, "plane": [float(c) for c in coef],
                 "n_components": int(ncomp),
                 "points": P, "init_lines": final_lines,
                 "support_band": band, "rms": rmss})
    return info


def _assign_sides(pts, rc, cfg, band=None):
    """把边界点分给矩形的四条边。→ list[list[idx]]"""
    band = 6.0 if band is None else band
    sides = []
    for i in range(4):
        a = rc[i]
        b = rc[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 1e-6:
            sides.append(np.zeros((0,), int))
            continue
        u = d / L
        nrm = np.array([-u[1], u[0]])
        dist = np.abs((pts - a) @ nrm)
        proj = (pts - a) @ u / L
        ok = (dist < band) & (proj > -cfg["assign_tol"]) & (proj < 1 + cfg["assign_tol"])
        sides.append(np.where(ok)[0])
    return sides


def quad_from_mask(mask, W, H, cfg=None, untrusted_boxes=None, white_img=None,
                   pts_override=None, init_lines=None):
    """掩膜 → 四边形。返回 dict（见文件头）。"""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    cfg = _scale(cfg, W, H)
    info = {"ok": False, "reason": "", "corners": None, "supports": None,
            "rms": None, "aspect": None, "focal": None, "n_points": 0,
            "n_components": 0, "flags": []}

    m, ncomp = main_components(mask, cfg)
    info["n_components"] = ncomp
    # pts_override：直接给内点（table_region_by_depth 的深度内点路径）。
    # 比边界点稳：球网挖出的缝的竖边只会贡献穿过边缘带的几个点，
    # 真边点占绝对多数，RANSAC 能压住；边界点路径则会被缝边整体带歪。
    pts = np.asarray(pts_override, float) if pts_override is not None \
        else boundary_points(m)
    if len(pts) < 20:
        info["reason"] = "掩膜太小"
        return info

    # 人框里的点不参加拟合
    if untrusted_boxes:
        dil = cfg["person_dilate_frac"] * max(W, H)
        keep = np.ones(len(pts), bool)
        for (x0, y0, x1, y1) in untrusted_boxes:
            keep &= ~((pts[:, 0] > x0 - dil) & (pts[:, 0] < x1 + dil) &
                      (pts[:, 1] > y0 - dil) & (pts[:, 1] < y1 + dil))
        if keep.sum() >= 20:
            pts = pts[keep]
    info["n_points"] = int(len(pts))

    if init_lines is not None and len(init_lines) == 4:
        # 深度内点路径：table_region_by_depth 已经在干净边界上拟好线、
        # 并外推回开运算削掉的一圈 —— 这里不再重拟（重拟只会把线又
        # 拉回缩小的边界上）。supports 用 support_band 宽容差带算。
        lines = [list(l) for l in init_lines]
    else:
        # 先验矩形（最小外接旋转矩形）→ 给四条边一个初值
        rc = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
        lines = [None] * 4
        for _ in range(max(1, cfg["iterations"])):
            sides = _assign_sides(pts, rc, cfg, band=max(6.0, 0.012 * max(W, H)))
            new_lines = []
            for si, idx in enumerate(sides):
                if len(idx) < 10:
                    new_lines.append(None)
                    continue
                r = G._fit_line_ransac(pts[idx], thresh=cfg["ransac_thresh_px"],
                                       iters=cfg["ransac_iters"], seed=si)
                new_lines.append(None if r is None else r[:3])
            lines = new_lines
            # 用新直线重算矩形角点，供下一轮分边
            inter = []
            okall = True
            for i in range(4):
                a, b = lines[i], lines[(i + 1) % 4]
                if a is None or b is None:
                    okall = False
                    break
                p = G._inter(a, b)
                if p is None:
                    okall = False
                    break
                inter.append(p)
            if not okall:
                break
            rc = np.array(inter, float)

    if any(l is None for l in lines):
        info["reason"] = "有边拟合不出直线（掩膜碎/被挡太多）"
        return info

    corners = []
    for i in range(4):
        p = G._inter(lines[i], lines[(i + 1) % 4])
        if p is None:
            info["reason"] = "相邻边平行，交点算不出"
            return info
        corners.append(p)
    corners = np.array(corners, float)

    # 每条边的支持比例：内点投影覆盖了这条边多长
    supports, rmss = [], []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        L = float(np.linalg.norm(b - a))
        if L < 1e-6:
            supports.append(0.0)
            rmss.append(float("nan"))
            continue
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]])
        c = -float(nrm @ a)
        dist = np.abs(pts @ nrm + c)
        proj = (pts - a) @ u
        inl = dist < cfg.get("support_band", cfg["ransac_thresh_px"] * 1.5)
        rmss.append(float(np.sqrt(np.mean(dist[inl] ** 2))) if inl.any() else float("nan"))
        if inl.sum() < 5:
            supports.append(0.0)
            continue
        lo, hi = float(proj[inl].min()), float(proj[inl].max())
        supports.append(float(np.clip((hi - lo) / L, 0, 1)))

    info.update({"corners": corners.tolist(), "supports": supports, "rms": rmss,
                 "lines": lines})

    # 长宽比 / 焦距
    a, f = G.aspect_focal(corners, W, H)
    info["aspect"], info["focal"] = a, f
    if a is not None:
        rel = abs(a - cfg["aspect_target"]) / cfg["aspect_target"]
        rel2 = abs(a - 1.0 / cfg["aspect_target"]) / (1.0 / cfg["aspect_target"])
        info["aspect_rel_err"] = float(min(rel, rel2))
        if f is not None:
            info["focal_long"] = float(f / max(W, H))

    # 出画判断
    margin = cfg["out_of_frame_margin"]
    out = 0
    for i in range(4):
        e = np.linalg.norm(corners[(i + 1) % 4] - corners[i])
        x, y = corners[i]
        if x < -margin * e or x > W + margin * e or y < -margin * e or y > H + margin * e:
            out += 1
    info["out_of_frame"] = out
    if out > 0:
        info["flags"].append("没拍全")

    # 白边细修（可选）：沿每条边法线找亮度最大值，再拟合一次
    if cfg["white_refine"] and white_img is not None:
        try:
            c2 = _refine_white(white_img, corners, cfg)
            if c2 is not None:
                info["corners_refined"] = c2.tolist()
        except Exception as e:                     # 细修是加分项，失败不影响主流程
            info["flags"].append("白边细修失败:%s" % str(e)[:40])

    info["ok"] = True
    return info


def _refine_white(img, corners, cfg):
    """沿每条边的法线 ±search_px 找最亮的连续白线，重拟合四条边。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = g.shape[:2]
    s = int(cfg["white_search_px"])
    newlines = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        L = float(np.linalg.norm(b - a))
        if L < 10:
            return None
        u = (b - a) / L
        nrm = np.array([-u[1], u[0]])
        ts = np.linspace(0.1, 0.9, max(8, int(L / 8)))
        pts = []
        for t in ts:
            p0 = a + (b - a) * t
            best, bo = -1, 0
            for o in range(-s, s + 1):
                q = p0 + nrm * o
                x, y = int(round(q[0])), int(round(q[1]))
                if 0 <= x < W and 0 <= y < H:
                    v = g[y, x]
                    if v > best:
                        best, bo = v, o
            if best > 0:
                pts.append(p0 + nrm * bo)
        if len(pts) < 6:
            return None
        r = G._fit_line_ransac(np.array(pts), thresh=1.5, iters=200, seed=i)
        if r is None:
            return None
        newlines.append(r[:3])
    out = []
    for i in range(4):
        p = G._inter(newlines[i], newlines[(i + 1) % 4])
        if p is None:
            return None
        out.append(p)
    return np.array(out)


# ---------------- 合成自测 ----------------

def _project_rect(W, H, long_edge="01"):
    """造一个已知 K、R、t 的相机，把 2.74×1.525 的台面投到画面上。→ (corners, K)"""
    f = 0.8 * max(W, H)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], float)
    # 相机在台面斜上方，从端线外看过去
    rvec = np.array([np.deg2rad(62), np.deg2rad(3), np.deg2rad(8)], float)
    tvec = np.array([-1.1, -1.3, 4.2], float)
    obj = np.array([[0, 0, 0], [G.L, 0, 0], [G.L, G.W_, 0], [0, G.W_, 0]], float)
    pr, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    return pr.reshape(-1, 2), K


def _draw_mask(corners, W, H, ss=4):
    """把四边形画成掩膜。ss=超采样倍数：掩膜边界精度 ~1/ss 像素。

    为什么要超采样：合成自测量的应该是**拟合本身**的误差，不是 fillPoly 的栅格化误差。
    真实掩膜也有 1 px 的栅格化下限（这一点在结果里写明）。
    """
    m = np.zeros((H * ss, W * ss), np.uint8)
    poly = (np.asarray(corners, float) * ss).astype(np.int32)
    cv2.fillPoly(m, [poly], 1)
    if ss == 1:
        return m
    small = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
    return (small > 0.5).astype(np.uint8)


def _fit_scaled(corners, W, H, cfg, ss=4):
    """在 ss 倍超采样的掩膜上拟合，再把角点缩回原图坐标。"""
    m = np.zeros((H * ss, W * ss), np.uint8)
    cv2.fillPoly(m, [(np.asarray(corners, float) * ss).astype(np.int32)], 1)
    r = quad_from_mask(m, W * ss, H * ss, cfg)
    if r.get("corners") is not None:
        r["corners"] = (np.array(r["corners"]) / ss).tolist()
    for k in ("focal",):
        if r.get(k):
            r[k] = r[k] / ss
    r["out_of_frame"] = r.get("out_of_frame", 0)
    return r


def self_test():
    ok = True
    W, H = 1280, 720

    def report(name, cond, extra=""):
        nonlocal ok
        print("%-46s %s %s" % (name, "PASS" if cond else "FAIL", extra))
        ok = ok and cond

    q, K = _project_rect(W, H)

    # 1) 完整矩形，四角还原 < 1 px
    r = _fit_scaled(q, W, H, {"white_refine": False})
    if r["ok"]:
        d = _corner_err(np.array(r["corners"]), q, W, H)
        report("1 完整矩形：四角 < 1 px", d < 1.0, "最大 %.3f px" % d)
    else:
        report("1 完整矩形：四角 < 1 px", False, r["reason"])

    # 2) 近边中间被挡 20%（人站在近边前面，两端还在）→ 四角仍要 < 2 px
    near = np.argsort(q[:, 1])[-2:]
    order = np.argsort(q[:, 1])
    n1, n2 = order[-2], order[-1]
    m2 = np.zeros((H * 4, W * 4), np.uint8)
    cv2.fillPoly(m2, [(q * 4).astype(np.int32)], 1)
    p1, p2 = q[n1] * 4, q[n2] * 4
    mid = (p1 + p2) / 2
    u = (p2 - p1) / np.linalg.norm(p2 - p1)
    nrm = np.array([-u[1], u[0]])
    L = np.linalg.norm(p2 - p1)
    gap = [(mid - u * L * 0.10 + nrm * 40).astype(np.int32),
           (mid + u * L * 0.10 + nrm * 40).astype(np.int32),
           (mid + u * L * 0.10 - nrm * 40).astype(np.int32),
           (mid - u * L * 0.10 - nrm * 40).astype(np.int32)]
    cv2.fillPoly(m2, [np.array(gap)], 0)
    r2 = quad_from_mask(m2, W * 4, H * 4, {"white_refine": False})
    if r2.get("corners") is not None:
        r2["corners"] = (np.array(r2["corners"]) / 4).tolist()
    if r2["ok"]:
        d2 = _corner_err(np.array(r2["corners"]), q, W, H)
        report("2 近边中间被挡 20%：四角 < 2 px", d2 < 2.0, "最大 %.3f px" % d2)
    else:
        report("2 近边中间被挡 20%：四角 < 2 px", False, r2.get("reason", ""))

    # 3) 一个角移到画面外 → 报"没拍全"
    q3 = q.copy()
    q3[near[0]] = q3[near[0]] + (q3[near[0]] - q.mean(axis=0)) * 1.6
    r3 = _fit_scaled(q3, W, H, {"white_refine": False})
    report("3 角出画：判「没拍全」", r3.get("out_of_frame", 0) > 0,
           "out=%d" % r3.get("out_of_frame", -1))

    # 4) 只给半张台 → 长宽比检查不过
    half = np.array([q[0], (q[0] + q[1]) / 2, (q[3] + q[2]) / 2, q[3]], float)
    r4 = _fit_scaled(half, W, H, {"white_refine": False})
    if r4["ok"] and r4.get("aspect") is not None:
        rel = min(abs(r4["aspect"] - 1.797), abs(r4["aspect"] - 1 / 1.797)) / 1.797
        report("4 半张台：长宽比检查不过", rel > 0.18,
               "aspect=%.3f 相对误差 %.0f%%" % (r4["aspect"], rel * 100))
    else:
        report("4 半张台：长宽比检查不过", True, "连四边形都没拟出来")

    # 5) 反算焦距接近真值
    if r["ok"] and r.get("focal"):
        report("5 完整矩形：反算焦距与真值差 < 5%",
               abs(r["focal"] - 0.8 * max(W, H)) / (0.8 * max(W, H)) < 0.05,
               "%.1f vs %.1f" % (r["focal"], 0.8 * max(W, H)))
    else:
        report("5 完整矩形：反算焦距与真值差 < 5%", False, "焦距反算不出")

    # 6) 桌腿+球网：真实 SAM 掩膜常把桌腿、球网连进来，边界不是四边形。
    #    深度平面内点应能把台面剥出来，四角仍要准。
    f6 = 0.8 * max(W, H)
    K6 = np.array([[f6, 0, W / 2], [0, f6, H / 2], [0, 0, 1]], float)
    rv6 = np.array([np.deg2rad(62), np.deg2rad(3), np.deg2rad(8)])
    tv6 = np.array([-1.1, -1.3, 4.2])
    R6, _ = cv2.Rodrigues(rv6)
    mleg = _draw_mask(q, W, H).copy()
    qd = np.asarray(q, float)
    Kinv = np.linalg.inv(K6)

    def _Z(u, v):                      # 台面平面上像素 (u,v) 的相机系深度
        kk = Kinv @ np.array([u, v, 1.0])
        return float((R6.T @ tv6)[2] / (R6.T @ kk)[2])

    dep = np.zeros((H, W), np.float32)
    yy, xx = np.where(mleg > 0)
    for a, b in zip(xx, yy):          # 逐像素反深度
        dep[b, a] = 1.0 / _Z(a, b)
    scale = 400.0 / dep.max()
    dep *= scale
    # 桌腿：每个角下面一条 12 px 宽、0.22H 长的竖条，深度=角点处台面深度（常数）
    for cx, cy in qd:
        x0, y0 = int(cx), int(cy)
        cv2.rectangle(mleg, (x0 - 6, y0 + 2), (x0 + 6, min(H - 1, y0 + int(0.22 * H))), 1, -1)
        zc = 1.0 / _Z(cx, cy) * scale
        mseg = mleg[y0 + 2:min(H, y0 + int(0.22 * H)), max(0, x0 - 6):x0 + 7] > 0
        dep[y0 + 2:min(H, y0 + int(0.22 * H)), max(0, x0 - 6):x0 + 7][mseg] = zc
    # 球网：长边中点连线上方 0.10H 的竖带，深度=网底中点处台面深度（常数）
    e01 = np.linalg.norm(qd[1] - qd[0])
    e12 = np.linalg.norm(qd[2] - qd[1])
    if e01 >= e12:
        a, b = (0, 1), (2, 3)         # 长边是 01 和 23
    else:
        a, b = (1, 2), (3, 0)
    mA, mB = (qd[a[0]] + qd[a[1]]) / 2, (qd[b[0]] + qd[b[1]]) / 2
    upv = np.array([0, -0.10 * H])
    netp = np.array([mA + upv, mB + upv, mB, mA], np.int32)
    znet = 1.0 / _Z(*((mA + mB) / 2)) * scale
    mnet = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mnet, [netp], 1)
    mleg |= mnet
    dep[mnet > 0] = znet

    tr = table_region_by_depth(mleg, dep, W, H, {"white_refine": False})
    report("6 桌腿+球网：深度内点剥出台面", tr["ok"] and tr["inlier_frac"] > 0.30,
           "内点 %.0f%%" % (100 * tr["inlier_frac"]) if tr["ok"] else tr["reason"])
    if tr["ok"]:
        r6 = quad_from_mask(tr["mask"], W, H, {"white_refine": False},
                            pts_override=tr["points"],
                            init_lines=tr["init_lines"])
        if r6["ok"]:
            d6 = _corner_err(np.array(r6["corners"]), q, W, H)
            report("6 桌腿+球网：四角 < 3 px", d6 < 3.0, "最大 %.2f px" % d6)
        else:
            report("6 桌腿+球网：四角 < 3 px", False, r6["reason"])

    print("\n%s" % ("自测全部通过" if ok else "自测有失败项"))
    return ok


def _corner_err(a, b, W, H):
    """两套四角按 8 种对应取最小，返回最大单角误差（px@原图）。"""
    best = 1e9
    for s in range(4):
        c = np.roll(a, s, axis=0)
        for rev in (False, True):
            cc = c[::-1] if rev else c
            d = np.linalg.norm(cc - b, axis=1).max()
            best = min(best, float(d))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    print(__doc__)
