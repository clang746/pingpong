#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044：只用米制深度，**自动**从整幅画面里找出台面（不需要标注、不训练）。

## 为什么这条路有戏

上面 `depcheck` 已经量出来：台面区域的点云平面拟合残差只有 5–7 mm，
法向稳定在 (0,−1,0) 附近。也就是说**深度图确实把台面拍成了"一块干净的平面"**。

唯一的问题是 DepthPro 的**绝对尺度偏小 30–40%**（f 准、深度不准）。但这件事对
"找台面"没有影响：我们只要**知道哪一坨像素属于同一块离相机较近的水平平面**，
尺寸最后由 2.74×1.525 这个已知量定（PnP）。

## 判据（全部来自几何，不靠外观）

1. **平面**：RANSAC 内点占比够高；
2. **法向**：n_y 明显为负（台面朝上，相机在上方），|n_x| 小（相机 roll 小）；
3. **高度**：相机到该平面的垂直距离 = |d|，台面应该在 0.2–1.6 m（相机高出台面）；
4. **面积**：占画面 1%–25%（地板、墙会大得多）；
5. **矩形性**：内点在平面上投影后，最小外接矩形的"填充率"高（矩形/凸包面积比接近 1）。

逐条打分，取最高分那块；同时把候选都打出来，方便人核对。

    python analysis/tbl44_depplanes.py --depth depth/f000024_dp.npy --f 1623
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G       # noqa: E402
import tbl44_index as IDX    # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def pointcloud(D, f, cx, cy, stride=3):
    H, W = D.shape
    ys, xs = np.mgrid[0:H:stride, 0:W:stride]
    Z = D[ys, xs]
    ok = np.isfinite(Z) & (Z > 0.15) & (Z < 40)
    xs, ys, Z = xs[ok], ys[ok], Z[ok]
    P = np.stack([(xs - cx) / f * Z, (ys - cy) / f * Z, Z], axis=1)
    return P, xs, ys


def plane_iter(P, xs, ys, thr=0.025, iters=400, min_frac=0.01, seed=0):
    """迭代 RANSAC：返回 [(n, d, mask_indices), ...]。"""
    rng = np.random.RandomState(seed)
    alive = np.ones(len(P), bool)
    out = []
    for _ in range(8):
        idx = np.nonzero(alive)[0]
        if len(idx) < 300:
            break
        best = (0, None, None)
        for _ in range(iters):
            s = rng.choice(idx, 3, replace=False)
            p0, p1, p2 = P[s]
            n = np.cross(p1 - p0, p2 - p0)
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n = n / ln
            d = -float(n @ p0)
            inl = np.abs(P[idx] @ n + d) < thr
            c = int(inl.sum())
            if c > best[0]:
                best = (c, n, d)
        if best[1] is None or best[0] < min_frac * len(P):
            break
        n, d = best[1], best[2]
        sel = idx[np.abs(P[idx] @ n + d) < thr]
        # 最小二乘精修
        c0 = P[sel].mean(0)
        Q = P[sel] - c0
        # 3x3 协方差特征分解（对 (N,3) 直接 SVD 会分配 NxN）
        w, v = np.linalg.eigh((Q.T @ Q) / max(len(Q), 1))
        n = v[:, 0]
        d = -float(n @ c0)
        sel = idx[np.abs(P[idx] @ n + d) < thr]
        out.append((n, d, sel))
        alive[sel] = False
    return out


def plane_features(n, d, sel, xs, ys, D, W, H):
    """一块平面 → 特征 + 在图像上的掩膜。"""
    m = np.zeros((H, W), np.uint8)
    m[ys[sel], xs[sel]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c)) / (W * H)
    if area < 0.004:
        return None
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull))
    fill = area * W * H / max(hull_area, 1e-6)
    rect = cv2.minAreaRect(hull)
    box = cv2.boxPoints(rect)
    rw, rh = rect[1]
    rect_area = rw * rh
    rect_fill = hull_area / max(rect_area, 1e-6)
    # 该平面上的点在平面上投影的 3D 尺寸
    e1, e2 = plane_basis(n)
    uv = np.stack([np.asarray([[0, 0, 0.0]])], axis=0)  # 占位
    return dict(n=n, d=d, area=area, fill=fill, rect_fill=rect_fill,
                box=box, long=max(rw, rh), short=min(rw, rh),
                hull=hull, mask=m, cnt=c)


def plane_basis(n):
    a = np.array([1.0, 0, 0])
    if abs(float(n @ a)) > 0.9:
        a = np.array([0, 1.0, 0])
    e1 = a - (a @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2



def quad_from_plane(feat, mask_cnt, f, cx, cy, W, H):
    """把"平面掩膜"变成台面四角：先在**平面坐标系**里拟合矩形（那里台面是真矩形），
    再把尺寸强制成 2.74×1.525，最后投回图像。

    为什么必须在平面上做：图像上看到的是**梯形**，直接在图像上拟合矩形是错的；
    而 DepthPro 的绝对尺度会偏小 30–40%，所以尺寸不能信它的，只能用它的**形状**。
    """
    n = np.asarray(feat["n"], float)
    d = float(feat["d"])
    if n[1] > 0:
        n, d = -n, -d
    e1, e2 = plane_basis(n)
    # 掩膜边界像素 → 射线 → 与平面交点
    cnt = np.asarray(mask_cnt, float).reshape(-1, 2)
    rays = np.stack([(cnt[:, 0] - cx) / f, (cnt[:, 1] - cy) / f, np.ones(len(cnt))], axis=1)
    nr = rays @ n
    ok = np.abs(nr) > 1e-6
    t = -d / nr[ok]
    ok3 = t > 0
    P3 = rays[ok][ok3] * t[ok3][:, None]
    if len(P3) < 8:
        return None
    uv = np.stack([P3 @ e1, P3 @ e2], axis=1)
    rect = cv2.minAreaRect(uv.astype(np.float32))
    box = cv2.boxPoints(rect)                     # (4,2) 平面 2D 的四角
    c2 = box.mean(0)
    # 直接看哪条边最长 —— 不依赖 minAreaRect 的 (w,h,angle) 约定（那个容易搞反）
    edges = np.array([box[(i + 1) % 4] - box[i] for i in range(4)], float)
    lens = np.linalg.norm(edges, axis=1)
    i_long = int(np.argmax(lens))
    i_short = (i_long + 1) % 4
    if lens[i_short] >= lens[(i_long + 3) % 4]:
        i_short = (i_long + 3) % 4
    u_long = edges[i_long] / max(lens[i_long], 1e-9)
    u_short = edges[i_short] / max(lens[i_short], 1e-9)
    # 正交化（最小外接矩形本就该正交，这里只是防数值误差）
    u_short = u_short - (u_short @ u_long) * u_long
    u_short /= max(np.linalg.norm(u_short), 1e-9)
    p_long = u_long * (G.L_TABLE / 2.0)
    p_short = u_short * (G.W_TABLE / 2.0)
    corners2 = np.array([c2 - p_long - p_short, c2 + p_long - p_short,
                         c2 + p_long + p_short, c2 - p_long + p_short])
    # 平面上的点 = 离原点最近的点 + u*e1 + v*e2
    #   （漏掉这一步，四角会全落在 y=0 平面上，投影后挤成一条水平线）
    P0 = -d * n
    P3corners = P0[None, :] + np.outer(corners2[:, 0], e1) + np.outer(corners2[:, 1], e2)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
    uv_img, _ = cv2.projectPoints(P3corners, np.zeros(3), np.zeros(3), K, None)
    return uv_img.reshape(4, 2)

def score(feat, W, H):
    """给一块平面打分。判据全部来自几何，且互相独立。

    踩过的坑：一开始给「矩形性」很高权重，结果选中一块 0.8% 面积的小方片
    （墙上的告示牌），而真正的台面（面积 8.8%、法向几乎完美 (0,-1,0)、
    相机高出台面 0.45 m）因为被球员挡掉一角、矩形性只有 0.60 反而落选。
    所以现在：法向/高度/面积是硬指标，矩形性只作小幅加权。
    """
    n = feat["n"]
    if n[1] > 0:
        n = -n
    nd = abs(feat["d"])
    a = feat["area"]
    s = 0.0
    why = []
    if abs(n[1]) > 0.85 and abs(n[0]) < 0.30:
        s += 3.0
        why.append("法向朝上(%.2f)" % n[1])
    elif abs(n[1]) > 0.60:
        s += 1.0
        why.append("法向偏上(%.2f)" % n[1])
    if 0.15 <= nd <= 1.60:
        s += 2.0
        why.append("相机高出台面%.2fm" % nd)
    if 0.04 <= a <= 0.25:
        s += 2.0
        why.append("面积%.1f%%像台面" % (a * 100))
    elif 0.02 <= a < 0.04:
        s += 0.5
        why.append("面积偏小%.1f%%" % (a * 100))
    else:
        s -= 2.0
        why.append("面积%.1f%%不像" % (a * 100))
    s += 0.5 * feat["rect_fill"]
    s += 0.3 * feat["fill"]
    feat["score"] = s
    feat["why"] = why
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", required=True)
    ap.add_argument("--f", type=float, required=True)
    ap.add_argument("--session", default=None, help="给了就顺便和人标比一下")
    ap.add_argument("--out", default="diag/planes")
    a = ap.parse_args()
    D = np.load(a.depth).astype(np.float32)
    H, W = D.shape
    cx, cy = W / 2.0, H / 2.0
    P, xs, ys = pointcloud(D, a.f, cx, cy)
    print("点云 %d 点（下采样 2），f=%.0f" % (len(P), a.f))
    planes = plane_iter(P, xs, ys)
    print("找到 %d 块平面：" % len(planes))
    feats = []
    for i, (n, d, sel) in enumerate(planes):
        ft = plane_features(n, d, sel, xs, ys, D, W, H)
        if ft is None:
            continue
        score(ft, W, H)
        feats.append(ft)
        print("  #%d 内点%6d 法向(%+.2f,%+.2f,%+.2f) |d|=%.2fm 面积%.1f%% 矩形性%.2f 填充%.2f 分%.1f  %s"
              % (i, len(sel), ft["n"][0], ft["n"][1], ft["n"][2], abs(ft["d"]),
                 ft["area"] * 100, ft["rect_fill"], ft["fill"], ft["score"],
                 ",".join(ft["why"])))
    if not feats:
        print("没有可用平面")
        return
    feats.sort(key=lambda f: -f["score"])
    best = feats[0]
    print("\n最像台面：#分数 %.1f  面积 %.1f%%  矩形性 %.2f" % (best["score"], best["area"] * 100, best["rect_fill"]))
    qp = quad_from_plane(best, best["cnt"], a.f, W / 2.0, H / 2.0, W, H)
    if qp is None:
        print("平面矩形拟合失败")
        return
    order = IDX.canon(qp)
    print("  矩形四角（2D，像素）：\n%s" % np.round(order, 1))
    if a.session:
        idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
        v = idx[a.session]
        q = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        em, ex, d_each = G.corner_err_px(q, order)
        print("  与人标四角比：均 %.1f px 最大 %.1f px（台长 %.0f px，占 %.2f%%）"
              % (em, ex, float(v["quad"]["len"]) * W / v["W"], em / (float(v["quad"]["len"]) * W / v["W"]) * 100))
        # 画图
        img_p = os.path.join(OUT, "data", G.dir_of(a.session))
        import glob
        fs = sorted(glob.glob(os.path.join(img_p, "f*.jpg")))
        # 找对应帧（按深度文件名猜）
        stem = os.path.basename(a.depth).replace("_dp.npy", "").replace("_d.npy", "")
        cand = [x for x in fs if stem in os.path.basename(x)]
        img = G.imread_safe(cand[0] if cand else fs[0])
        vis = img.copy()
        cv2.polylines(vis, [q.astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.polylines(vis, [order.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        for i in range(len(feats)):
            pass
        G.imwrite_safe(os.path.join(OUT, a.out, os.path.basename(a.depth).replace(".npy", ".jpg")), vis, 92)


if __name__ == "__main__":
    main()
