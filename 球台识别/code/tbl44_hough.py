# -*- coding: utf-8 -*-
"""任务-044 路线 G：长直线 → 四边形组合 → 矩形投影验证。

为什么这条可能管用
------------------
球台的四条边都是**几百像素的长直线**（白线 + 桌沿）。Hough / LSD 对**遮挡和
弱对比都不敏感**（只要求"有一段共线的边缘"），这正是前面"逐点采样"做不到的：
球员挡住一条边的一段，逐点法会以为整条边不在那里，而直线拟合能把断掉的两段接上。

流程：Canny → HoughLinesP → 按方向分两组（平行对）→ 每对取最长 4 条 →
组合成四边形 → 用"2.74×1.525 的矩形投影"约束（PnP 残差）验证 → 输出。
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


def seg_angle(line):
    x1, y1, x2, y2 = line
    return float(np.arctan2(y2 - y1, x2 - x1)) % np.pi     # 0..pi（无向）


def seg_len(line):
    x1, y1, x2, y2 = line
    return float(np.hypot(x2 - x1, y2 - y1))


def lines_to_hull_lines(lines, img_shape, ang_tol=0.20):
    """把线段延长成无限长直线 ax+by+c=0，并按方向聚成两组。"""
    H, W = img_shape[:2]
    diag = float(np.hypot(W, H))
    uniq = []
    for L in lines:
        a = seg_angle(L)
        n = np.array([np.sin(a), -np.cos(a)])           # 法向
        p = np.array([L[0], L[1]], float)
        c = -float(n @ p)
        uniq.append(dict(n=n, c=c, a=a, len=seg_len(L), line=L))
    # 方向聚类（简单分箱）
    groups = {}
    for u in uniq:
        key = int(round(u["a"] / ang_tol)) % int(round(np.pi / ang_tol))
        groups.setdefault(key, []).append(u)
    merged = []
    for k, g in groups.items():
        g = sorted(g, key=lambda z: -z["len"])
        merged.extend(g[:6])
    return merged


def intersect(l1, l2):
    A = np.stack([l1["n"], l2["n"]])
    b = -np.array([l1["c"], l2["c"]])
    det = np.linalg.det(A)
    if abs(det) < 1e-9:
        return None
    return np.linalg.solve(A, b)


def build_quads(lines, W, H, max_out=600):
    """组两组方向 → 每组取最长 4 条 → 组合成四边形（4 条线两两相交）。"""
    out = []
    if len(lines) < 4:
        return out
    angs = np.array([l["a"] for l in lines])
    best = None
    for k in range(len(lines)):
        # 以这条线的方向为基准，分成"平行组"和"垂直组"
        d = np.abs(((angs - angs[k] + np.pi / 2) % np.pi) - np.pi / 2)
        par = [lines[i] for i in range(len(lines)) if d[i] < 0.22]
        per = [lines[i] for i in range(len(lines)) if abs(d[i] - np.pi / 2) < 0.35]
        par = sorted(par, key=lambda z: -z["len"])[:4]
        per = sorted(per, key=lambda z: -z["len"])[:4]
        if len(par) < 2 or len(per) < 2:
            continue
        for a1, a2 in itertools.combinations(par, 2):
            for b1, b2 in itertools.combinations(per, 2):
                for order in ((a1, b1, a2, b2), (a1, b2, a2, b1)):
                    p1 = intersect(order[0], order[1])
                    p2 = intersect(order[1], order[2])
                    p3 = intersect(order[2], order[3])
                    p4 = intersect(order[3], order[0])
                    if any(p is None for p in (p1, p2, p3, p4)):
                        continue
                    q = np.array([p1, p2, p3, p4], float)
                    if not np.isfinite(q).all():
                        continue
                    # 交点不能跑到画面外太远
                    if (np.abs(q[:, 0] - W / 2) > 2.5 * W).any() or \
                       (np.abs(q[:, 1] - H / 2) > 2.5 * H).any():
                        continue
                    qc = IDX.canon(q)
                    if not cv2.isContourConvex(qc.astype(np.float32)):
                        continue
                    a = abs(cv2.contourArea(qc.astype(np.float32)))
                    rel = a / (W * H)
                    if not (0.01 < rel < 0.85):
                        continue
                    out.append((a, qc))
                    if len(out) >= max_out:
                        return out
    return out


def score_quad(q, W, H, f_list=None):
    """用"必须是 2.74x1.525 矩形的投影"打分：PnP 残差 + 面积 + 长宽比。"""
    best = None
    for f in (f_list or [None]):
        cands = G.pose_candidates(q, f, W, H, G.L_TABLE, G.W_TABLE, top_n=1)
        if not cands:
            continue
        c = cands[0]
        rms = c["rms"]
        R = cv2.Rodrigues(np.asarray(c["rvec"], float))[0]
        C = -R.T @ np.asarray(c["tvec"], float)
        ch = C[2]
        if not (-0.3 < ch < 4.0):
            continue
        s = -rms / 3.0 + min(ch, 2.0) * 0.5
        if best is None or s > best[0]:
            best = (s, q, f, rms, ch)
    return best


def run_one(gray, f_list=None, canny=(40, 120)):
    H, W = gray.shape[:2]
    Lpx = 0.4 * max(W, H)             # 台长下限，作为 Hough 的 minLineLength
    edges = cv2.Canny(gray, canny[0], canny[1])
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=45,
                            minLineLength=int(Lpx * 0.6), maxLineGap=40)
    if lines is None:
        return None, dict(ok=False, reason="没检出长直线")
    lines = [l[0] for l in lines]
    ml = lines_to_hull_lines(lines, gray.shape)
    quads = build_quads(ml, W, H)
    if not quads:
        return None, dict(ok=False, reason="组不出四边形")
    fl = f_list or [0.6 * max(W, H), 0.8 * max(W, H), 1.0 * max(W, H),
                    1.3 * max(W, H), 1.7 * max(W, H), 2.2 * max(W, H)]
    scored = [score_quad(q, W, H, fl) for _, q in quads]
    scored = [s for s in scored if s is not None]
    if not scored:
        return None, dict(ok=False, reason="投影矩形验证全失败")
    scored.sort(key=lambda z: -z[0])
    s, q, f, rms, ch = scored[0]
    return dict(quad=q, f=f, rms=rms, cam_h=ch, n_quads=len(quads),
                n_lines=len(lines)), dict(ok=True, n_quads=len(quads))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default="hough.json")
    ap.add_argument("--save_diag", action="store_true")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %6s %6s %8s %6s %8s %8s"
          % ("场次", "直线", "四边", "PnP残差", "台高m", "误差px", "误差%"))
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
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        r, info = run_one(gray)
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        if r is None:
            print("%-26s %s" % (sk, info.get("reason")))
            rows.append(dict(sk=sk, ok=False, reason=info.get("reason"), L=L))
            continue
        em, ex, _ = G.corner_err_px(qt, r["quad"])
        print("%-26s %6d %6d %8.2f %6.2f %8.1f %8.2f"
              % (sk, r["n_lines"], r["n_quads"], r["rms"], r["cam_h"], em, em / L * 100))
        rows.append(dict(sk=sk, ok=True, L=L, W=W, H=H, err_px=float(em),
                         err_rel=float(em / L), quad=r["quad"].tolist(),
                         quad_truth=qt.tolist(), f=float(r["f"]),
                         rms=float(r["rms"]), cam_h=float(r["cam_h"])))
        if a.save_diag:
            od = os.path.join(OUT, "diag", "hough")
            os.makedirs(od, exist_ok=True)
            im = bgr.copy()
            cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
            cv2.polylines(im, [r["quad"].astype(np.int32)], True, (0, 255, 0), 2)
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
