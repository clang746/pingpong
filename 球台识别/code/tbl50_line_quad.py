# -*- coding: utf-8 -*-
"""050：用白线（LSD）重定球台四角 —— 替掉 minAreaRect 这个结构性错误。

为什么
----
minAreaRect 返回的是**平面矩形**，像平面上永远是矩形；而球台在画面里是透视梯形。
掩膜被网/人切断时，外接矩形还会内缩。v8 实测：下边只覆盖真实台边的 30%，
右下角比真值少 202px（台长的 29%）。四角误差中位 16% 主要不是"检测不到台子"，
而是这一步的几何表达错了。

做法
----
1. LSD 检全部线段（CPU，几十毫秒）；
2. 以给定粗四边形的四条边为"门"，各挑候选：角度差 <25°、中点到该边 <0.22L、
   且投影落在这条边的延长段内；
3. 每条边做加权 RANSAC 直线（权重=线段长度），迭代剔外点；
4. 相邻直线求交 → 四角；校验凸性 + 面积 + 长宽比（rect_aspect 应为 1.797±15%）；
5. 不过校验就退回原四角，并标记原因。

用法
  python tbl50_line_quad.py --vid 8 --fno 206 --gt --out /tmp/lq8.jpg
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl56_calib import rect_aspect  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
OUTW = 960
TABLE_A = 2.74 / 1.525


def read_frame(vid, fno, W=OUTW):
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    H = int(round(H0 * W / W0 / 2.0)) * 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(fno) - 1, 0))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)


def lsd_segs(gray, minlen):
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(gray)[0]
    out = []
    if lines is None:
        return out
    for l in lines[:, 0, :]:
        p1 = np.array([l[0], l[1]], float)
        p2 = np.array([l[2], l[3]], float)
        L = float(np.linalg.norm(p2 - p1))
        if L < minlen:
            continue
        out.append((p1, p2, L, (p1 + p2) / 2.0))
    return out


def line_from_pts(pts, w):
    """加权总体最小二乘 → (a,b,c) 满足 ax+by+c=0, a²+b²=1。"""
    if len(pts) < 2:
        return None
    P = np.asarray(pts, float)
    ww = np.asarray(w, float)
    c = np.average(P, axis=0, weights=ww)
    Q = P - c
    # 加权协方差的最小特征向量 = 法向
    C = (Q * ww[:, None]).T @ Q
    ev, evec = np.linalg.eigh(C)
    n = evec[:, 0]
    n = n / max(np.linalg.norm(n), 1e-9)
    return float(n[0]), float(n[1]), float(-n @ c)


def inter(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return None
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


def fit_edge(segs, p, q, max_ang=33.0, max_dist=0.26, min_keep=3):
    """给一条粗边 p→q，挑线段并拟合直线。"""
    d = q - p
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return None, 0
    u = d / L
    n = np.array([-u[1], u[0]])
    ang0 = np.degrees(np.arctan2(u[1], u[0])) % 180.0
    cand, wts = [], []
    for p1, p2, sl, mid in segs:
        v = p2 - p1
        ang = np.degrees(np.arctan2(v[1], v[0])) % 180.0
        da = abs(ang - ang0) % 180.0
        da = min(da, 180.0 - da)
        if da > max_ang:
            continue
        # 中点到这条边的有符号距离
        dist = abs(float(n @ (mid - p)))
        if dist > max_dist * L:
            continue
        # 投影范围：允许向两端各延伸 0.25L
        t1 = float(u @ (p1 - p))
        t2 = float(u @ (p2 - p))
        if max(t1, t2) < -0.25 * L or min(t1, t2) > 1.25 * L:
            continue
        cand += [p1, p2]
        wts += [sl, sl]
    if len(cand) < min_keep:
        return None, len(cand) // 2
    line = line_from_pts(cand, wts)
    if line is None:
        return None, len(cand) // 2
    # 迭代剔外点
    keep = list(range(len(cand)))
    for _ in range(3):
        res = np.array([abs(line[0] * cand[i][0] + line[1] * cand[i][1] + line[2]) for i in keep])
        thr = max(2.0, float(np.percentile(res, 70)) * 2.5)
        keep2 = [i for i, r in zip(keep, res) if r <= thr]
        if len(keep2) < min_keep:
            break
        keep = keep2
        line = line_from_pts([cand[i] for i in keep], [wts[i] for i in keep])
    return line, len(keep)


def quad_area(q):
    s = 0.0
    for i in range(4):
        s += q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1]
    return abs(s) / 2.0


def convex(q):
    cr = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cr.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(x > 0 for x in cr) or all(x < 0 for x in cr)


def refine(q0, segs, W, H, verbose=False, fix_weak=True, weak_n=6):
    """四条边各自拟合 → 相交。支持度不足的边用「球台长宽比」补位置（遮挡帧）。"""
    q0 = np.asarray(q0, float).reshape(4, 2)
    lines, info = [], []
    for i in range(4):
        ln, nk = fit_edge(segs, q0[i], q0[(i + 1) % 4])
        lines.append(ln)
        info.append(nk)
        if verbose:
            print("  边%d 候选 %d 条 拟合 %s" % (i, nk, "ok" if ln else "无"))
    # 缺线时，先给一条"从初值来"的直线，让后面的补边有东西可平移
    for i in range(4):
        if lines[i] is None:
            p, q = q0[i], q0[(i + 1) % 4]
            d = q - p
            L = max(float(np.linalg.norm(d)), 1e-6)
            n = np.array([-d[1], d[0]]) / L
            lines[i] = (float(n[0]), float(n[1]), float(-n @ p))
            info[i] = -1          # -1 = 完全没证据
    if any(l is None for l in lines):
        return None, dict(reason="某条边无候选", nk=info)

    def quads_from(lines_):
        q = []
        for i in range(4):
            pt = inter(lines_[i - 1], lines_[i])
            if pt is None:
                return None
            q.append(pt)
        return np.array(q, float)

    q = quads_from(lines)
    if q is None:
        return None, dict(reason="平行", nk=info)

    # —— 补边：支持度低的边，沿法向平移，让长宽比回到球台的 1.797 ——
    #    触发条件有两个：① 这条边的白线证据太少；② 整体长宽比已经不合球台比例
    #    （掩膜/白线把某条边拉内缩时，长宽比会明显偏大）。
    fixed = []
    if fix_weak:
        for it in range(2):
            ratio0, _f0 = rect_aspect(q, W, H)
            ar0 = None if ratio0 is None else max(ratio0, 1.0 / ratio0)
            weak = [i for i in range(4) if info[i] < weak_n]
            if ar0 is not None and abs(ar0 - TABLE_A) <= TABLE_A * 0.05:
                if not weak:
                    break
            # 挑最该修的一条：证据最少的
            i = min(range(4), key=lambda j: (info[j], -abs(np.linalg.norm(q0[(j + 1) % 4] - q0[j]))))
            if i in [f["edge"] for f in fixed]:
                break
            L = float(np.linalg.norm(q0[(i + 1) % 4] - q0[i]))
            best, bq, bd = None, None, 0.0
            for delta in np.linspace(-0.35, 0.35, 71) * L:
                cand = list(lines)
                a_, b_, c_ = cand[i]
                cand[i] = (a_, b_, c_ + delta)
                qq = quads_from(cand)
                if qq is None or not convex(qq):
                    continue
                ratio, _f = rect_aspect(qq, W, H)
                if ratio is None:
                    continue
                ar = max(ratio, 1.0 / ratio)
                sc = abs(ar - TABLE_A)
                if best is None or sc < best:
                    best, bq, bd = sc, qq, float(delta)
            if bq is None or best is None or best >= TABLE_A * 0.06:
                fixed.append(dict(edge=i, delta=None, miss=None if best is None else round(best, 3)))
                break
            q = bq
            a_, b_, c_ = lines[i]
            lines[i] = (a_, b_, c_ + bd)
            fixed.append(dict(edge=i, delta=round(bd, 1), miss=round(best, 3)))

    q = np.array(q, float)
    if not convex(q):
        return None, dict(reason="非凸", nk=info, fixed=fixed)
    area = quad_area(q) / (W * H)
    if not (0.005 < area < 0.6):
        return None, dict(reason="面积%.3f" % area, nk=info, fixed=fixed)
    ratio, f = rect_aspect(q, W, H)
    if ratio is None:
        return None, dict(reason="rect_aspect空", nk=info, fixed=fixed)
    ar = max(ratio, 1.0 / ratio)
    if not (TABLE_A * 0.82 <= ar <= TABLE_A * 1.18):
        return None, dict(reason="长宽比%.2f" % ar, nk=info, fixed=fixed)
    return q, dict(ok=True, nk=info, fixed=fixed, area=round(area, 4), ratio=round(ar, 3),
                   ratio_ok=round(ar / TABLE_A, 3), f=round(float(f), 1))


def longest(q):
    return max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))


def corner_err(q, g):
    q = np.asarray(q, float)
    g = np.asarray(g, float).reshape(4, 2)
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            d = float(np.mean(np.linalg.norm(q - np.roll(gg, s, axis=0), axis=1)))
            if best is None or d < best:
                best = d
    return 100.0 * best / max(longest(g), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", required=True)
    ap.add_argument("--fno", type=int, required=True)
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_stab.json"))
    ap.add_argument("--gt", default=os.path.join(D, "gt_quad.json"))
    ap.add_argument("--out", default="/tmp/lq.jpg")
    ap.add_argument("--minlen", type=float, default=40)
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    img = read_frame(a.vid, a.fno)
    if img is None:
        print("读帧失败")
        return
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    T = json.load(open(a.tracks, encoding="utf-8"))
    T = T.get("videos", T)
    q0 = T[a.vid]["frames"].get(str(a.fno))
    if q0 is None:
        print("无初值")
        return
    segs = lsd_segs(g, a.minlen)
    print("线段 %d 条（>=%.0fpx）" % (len(segs), a.minlen))
    q1, info = refine(q0, segs, W, H, verbose=True)
    print("结果", info)
    vis = img.copy()
    cv2.polylines(vis, [np.asarray(q0, np.int32).reshape(-1, 1, 2)], True, (60, 200, 60), 2)
    if q1 is not None:
        cv2.polylines(vis, [np.asarray(q1, np.int32).reshape(-1, 1, 2)], True, (40, 40, 230), 2)
        for p in q1:
            cv2.circle(vis, (int(p[0]), int(p[1])), 4, (0, 255, 255), -1)
    gt = None
    try:
        GT = json.load(open(a.gt, encoding="utf-8"))
        fid = "v%04d_f%07d" % (int(a.vid), a.fno)
        gt = GT.get(fid)
    except Exception:
        pass
    if gt is not None:
        cv2.polylines(vis, [np.asarray(gt, np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 2)
        if q1 is not None:
            print("误差：初值 %.1f%% → 白线 %.1f%%" % (corner_err(q0, gt), corner_err(q1, gt)))
        else:
            print("误差：初值 %.1f%%" % corner_err(q0, gt))
    cv2.putText(vis, "v%s f%d  green=old red=white-line magenta=gt" % (a.vid, a.fno),
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(a.out, vis)
    if a.dump:
        json.dump(dict(q0=np.asarray(q0, float).tolist(), q1=None if q1 is None else q1.tolist(),
                       info=info), open(a.dump, "w"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
