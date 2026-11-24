# -*- coding: utf-8 -*-
"""任务-044 路线 F：颜色区域生长找台面。

为什么
------
乒乓球台是**一整块纯色**（深蓝/绿/深灰）。不管白线看不看得清，这块颜色的
边界就是台面边界。前面所有失败都在"靠边缘证据找轮廓"，而这里改靠**区域**：
   种子（检测框中上部） → 颜色距离生长 → 最大连通域 → 凸包 → 四边形

这比边际证据稳得多：台面内部有几千个像素投票，而边缘只有几十个。
"""
import argparse
import glob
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


def seeds_from_bbox(img, bbox, ny=3, nx=3, y_lo=0.10, y_hi=0.75):
    """在检测框内取一组种子。

    实测单点种子很脆：`lessons__023` 的框上部落在绿墙上，一生长就整墙全绿。
    所以撒一组（默认 3x3），每个都生长，再按"几何像不像台面"挑。
    y 只在 10%–75% 之间取（框含桌腿，台面不会在最底下）。
    """
    x0, y0, x1, y1 = [float(v) for v in bbox]
    H, W = img.shape[:2]
    x0, x1 = max(0.0, x0), min(W - 1.0, x1)
    y0, y1 = max(0.0, y0), min(H - 1.0, y1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return []
    out = []
    r = max(3, int(min(x1 - x0, y1 - y0) * 0.04))
    for i in range(ny):
        for j in range(nx):
            fy = y_lo + (y_hi - y_lo) * ((i + 0.5) / ny)
            fx = 0.12 + 0.76 * ((j + 0.5) / nx)
            cy = int(y0 + (y1 - y0) * fy)
            cx = int(x0 + (x1 - x0) * fx)
            patch = img[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].reshape(-1, 3)
            if len(patch) < 9:
                continue
            out.append((np.median(patch, axis=0), (cx, cy)))
    return out


def grow(img, seed, thr=34.0, max_pix=400000):
    """颜色距离阈值生长（Lab 空间，对光照更稳）。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    s = cv2.cvtColor(np.uint8([[seed]]), cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    d = np.linalg.norm(lab - s[None, None, :], axis=2)
    mk = (d < thr).astype(np.uint8)
    # 开闭去掉细碎
    mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(mk, 8)
    if n <= 1:
        return None
    areas = st[1:, cv2.CC_STAT_AREA]
    big = [(int(a), i + 1) for i, a in enumerate(areas) if a <= max_pix]
    if not big:
        return None
    big.sort(reverse=True)
    return (lb == big[0][1]).astype(np.uint8), big[0][0]


def quad_from_mask(mk, eps_list=(0.02, 0.03, 0.04, 0.055, 0.07)):
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in eps_list:
        ap = cv2.approxPolyDP(hull, eps * peri, True).reshape(-1, 2)
        if len(ap) == 4 and cv2.isContourConvex(ap.astype(np.int32)):
            return IDX.canon(ap.astype(float)), "poly"
    r = cv2.minAreaRect(hull)
    return IDX.canon(cv2.boxPoints(r)), "rect"


def region_quality(mk, q, W, H):
    """给"这块区域是不是台面"打分，全部用几何/拓扑判据（不需要人标）。"""
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return -9.0, {}
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    a_hull = cv2.contourArea(hull)
    a_q = abs(cv2.contourArea(q.astype(np.float32)))
    if a_hull < 1:
        return -9.0, {}
    rect = a_q / a_hull                     # 四边形对凸包的覆盖率（矩形度）
    area_rel = cv2.contourArea(c) / (W * H)
    # 区域不能贴着画面边界（墙/天花板/地板一定贴边）
    ys, xs = np.nonzero(mk)
    on_border = ((xs <= 1) | (xs >= W - 2) | (ys <= 1) | (ys >= H - 2)).mean()
    # 长宽比（图像上）
    Ls = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    ar = float(Ls.max() / max(np.sort(Ls)[2], 1e-6))
    s = 0.0
    if 0.012 <= area_rel <= 0.35:
        s += 2.0
    else:
        s -= 3.0
    s += 3.0 * max(0.0, (rect - 0.70)) / 0.30      # 越接近四边形越好
    s -= 6.0 * on_border                            # 贴边的区域基本不可能是台面
    if 1.05 <= ar <= 5.0:
        s += 0.8
    else:
        s -= 1.5
    return s, dict(rect=rect, area_rel=area_rel, on_border=float(on_border), ar=ar)


def run_one(img, bbox, thr_list=(26.0, 34.0, 45.0, 58.0)):
    """多种子 × 多阈值 → 按几何质量选最优。"""
    sm = cv2.medianBlur(img, 5)          # 弱化白线/中线，避免把台面切成几块
    seeds = seeds_from_bbox(img, bbox)
    if not seeds:
        return None
    best = None
    for seed, c in seeds:
        for thr in thr_list:
            g = grow(sm, seed, thr)
            if g is None:
                continue
            mk, area = g
            q, how = quad_from_mask(mk)
            if q is None:
                continue
            H, W = mk.shape[:2]
            sc, det = region_quality(mk, q, W, H)
            if best is None or sc > best[0]:
                best = (sc, dict(quad=q, mask=mk, area=area, how=how,
                                 seed=seed, score=sc, **det))
    return None if best is None else best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default="grow.json")
    ap.add_argument("--thr", type=float, default=34.0)
    ap.add_argument("--save_diag", action="store_true")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    bb = {r["sk"]: r for r in json.load(open(os.path.join(OUT, "diag", "bbox.json"),
                                             encoding="utf-8")) if r.get("ok")}
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %7s %6s %7s %6s %8s" % ("场次", "质量", "面积%", "矩形度", "贴边", "误差%"))
    for sk in sks:
        if sk not in bb:
            print("%-26s 无检测框" % sk)
            continue
        d = os.path.join(OUT, "data", G.dir_of(sk))
        fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:1]
        if not fs:
            continue
        img = G.imread_safe(fs[0])
        if img is None:
            continue
        if img.shape[1] > 960:
            s = 960 / img.shape[1]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        s2 = W / bb[sk]["W"]
        b = [x * s2 for x in bb[sk]["bbox"]]
        r = run_one(img, b)
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        if r is None:
            print("%-26s %7s %6s %7s %6s %8s" % (sk, "-", "-", "-", "-", "失败"))
            rows.append(dict(sk=sk, ok=False, L=L))
            continue
        em, ex, _ = G.corner_err_px(qt, r["quad"])
        print("%-26s %7.2f %6.2f %7.2f %6.3f %8.2f"
              % (sk, r["score"], r["area_rel"] * 100, r["rect"], r["on_border"], em / L * 100))
        rows.append(dict(sk=sk, ok=True, L=L, W=W, H=H, err_px=float(em),
                         err_rel=float(em / L), quad=r["quad"].tolist(),
                         quad_truth=qt.tolist(), score=float(r["score"]),
                         rect=float(r["rect"]), on_border=float(r["on_border"]),
                         area_rel=float(r["area_rel"]), bbox=b))
        if a.save_diag:
            od = os.path.join(OUT, "diag", "grow")
            os.makedirs(od, exist_ok=True)
            im = img.copy()
            im[r["mask"] > 0] = (0.55 * im[r["mask"] > 0] + 0.45 * np.array([0, 200, 0])).astype(np.uint8)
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
