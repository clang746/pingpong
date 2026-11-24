# -*- coding: utf-8 -*-
"""任务-060 达标攻坚：沿粗边法向找掩膜 0.5 等值线 → RANSAC 拟合实体边 → 求交。

为什么能达标（已量的事实）
--------------------------
101 帧上「沿 GT 四边法向找掩膜 0.5 等值线」离组员画线只差 1.09px（0.45% 台长）。
所以掩膜边界本身就是准的；错的是「从掩膜取四角」的方式：
  - minAreaRect 给平面矩形，画不出透视梯形；
  - 凸包分段（ordered）会被人挡住的凸起污染，v19 的角沿边滑移。
本算法直接在每条粗边的法向条带里采掩膜边界点，RANSAC 拟合直线，四条线求交，
再迭代收紧搜索带。角是「相邻两条实体边的投影交点」，不是拖进掩膜的点。

输出 /gemini/data-1/tbl50_human/task060/edgefit_eval.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"


def bilinear(m, x, y):
    h, w = m.shape[:2]
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        return 0.0
    x0, y0 = int(x), int(y)
    fx, fy = x - x0, y - y0
    return float((m[y0, x0] * (1 - fx) * (1 - fy) + m[y0, x0 + 1] * fx * (1 - fy) +
                  m[y0 + 1, x0] * (1 - fx) * fy + m[y0 + 1, x0 + 1] * fx * fy))


def cross_offset(m, p, n, lo, hi, step=0.5):
    """沿法向找最靠近 0 的 0.5 等值线穿越，返回有符号偏移。"""
    ss = np.arange(lo, hi + 1e-6, step)
    vals = [bilinear(m, p[0] + s * n[0], p[1] + s * n[1]) for s in ss]
    best = None
    for i in range(1, len(ss)):
        a, b = vals[i - 1], vals[i]
        if (a - 0.5) * (b - 0.5) <= 0 and abs(a - b) > 1e-6:
            s = ss[i - 1] + (0.5 - a) / (b - a) * (ss[i] - ss[i - 1])
            if best is None or abs(s) < abs(best):
                best = float(s)
    return best


def ransac_line(pts, thr=2.0, iters=60, rng=None):
    rng = rng or np.random.RandomState(0)
    if len(pts) < 5:
        return None, 0
    pts = np.asarray(pts, float)
    best, bestn = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        L = float(np.linalg.norm(d))
        if L < 8:
            continue
        n = np.array([-d[1], d[0]]) / L
        res = np.abs((pts - pts[i]) @ n)
        inl = res < thr
        if inl.sum() > bestn:
            bestn, best = int(inl.sum()), (pts[i], n, inl)
    if best is None or bestn < 5:
        return None, bestn
    p1, n, inl = best
    sel = pts[inl]
    c = sel.mean(axis=0)
    ev, evec = np.linalg.eigh((sel - c).T @ (sel - c))
    nn = evec[:, 0]
    nn = nn / max(float(np.linalg.norm(nn)), 1e-9)
    return (float(nn[0]), float(nn[1]), float(-nn @ c)), bestn


def inter(l1, l2):
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return None
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


def corners_from_lines(lines):
    q = []
    for i in range(4):
        p = inter(lines[i - 1], lines[i])
        if p is None:
            return None
        q.append(p)
    return np.array(q, float)


def convex(q):
    cr = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        cr.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(x > 0 for x in cr) or all(x < 0 for x in cr)


def area(q):
    s = 0.0
    for i in range(4):
        s += q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1]
    return abs(s) / 2.0


def edgefit(m, q0, W, H, n_iter=4, n_sample=20, band0=0.14):
    """沿粗边法向采掩膜边界 → RANSAC 拟合 → 求交 → 迭代收紧。"""
    q = np.asarray(q0, float).copy()
    L0 = max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))
    last = None
    for it in range(n_iter):
        band = max(3.0, band0 * L0 * (0.65 ** it))
        lines, nk, edge_res = [], [], []
        for i in range(4):
            p0, p1 = q[i], q[(i + 1) % 4]
            d = p1 - p0
            L = float(np.linalg.norm(d))
            if L < 10:
                return None, dict(why="边太短")
            u = d / L
            n = np.array([-u[1], u[0]])
            pts = []
            for t in np.linspace(0.10, 0.90, n_sample):
                p = p0 + t * d
                s = cross_offset(m, p, n, -band, band, step=0.6)
                if s is not None:
                    pts.append(p + s * n)
            if len(pts) < 6:
                return None, dict(why="边界点不足", edge=i, n=len(pts))
            ln, k = ransac_line(pts, thr=max(1.2, 0.003 * L0))
            if ln is None:
                return None, dict(why="直线拟合失败", edge=i, n=len(pts))
            parr = np.asarray(pts, float)
            res = np.abs(parr[:, 0] * ln[0] + parr[:, 1] * ln[1] + ln[2])
            edge_res.append(round(float(np.median(res)), 2))
            if abs(ln[0] * n[0] + ln[1] * n[1]) < 0.65:
                return None, dict(why="方向不符", edge=i)
            lines.append(ln); nk.append(k)
        qq = corners_from_lines(lines)
        if qq is None or not convex(qq):
            return None, dict(why="非凸")
        a = area(qq) / (W * H)
        if not (0.005 < a < 0.5):
            return None, dict(why="面积异常", area=round(a, 4))
        q = qq
        last = dict(nk=nk, it=it + 1, edge_res=edge_res, worst_res=max(edge_res))
    return q, last


def quad_err(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            e = np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)
            if best is None or e.mean() < best[0]:
                best = (float(e.mean()), float(e.max()))
    return 100.0 * best[0] / max(L, 1e-6), 100.0 * best[1] / max(L, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(D, "mq2_eval.json"))
    ap.add_argument("--gt", default=os.path.join(D, "gt_quad.json"))
    ap.add_argument("--out", default=os.path.join(D, "task060", "edgefit_eval.json"))
    ap.add_argument("--vids", default="")
    ap.add_argument("--conf", type=float, default=0.10)
    a = ap.parse_args()
    EVAL = {r["fid"]: r for r in json.load(open(a.eval, encoding="utf-8"))}
    GTj = json.load(open(a.gt, encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    from ultralytics import YOLO
    model = YOLO(MODEL)
    caps, rows = {}, {}
    for fid, g in sorted(GTj.items()):
        e = EVAL.get(fid)
        if not e or not e.get("q"):
            continue
        vid = str(int(fid[1:].split("_f")[0]))
        if only and vid not in only:
            continue
        fno = int(fid.split("_f")[1])
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        cap = caps[vid]
        meta = M[vid]
        W0, H0 = float(meta["W"]), float(meta["H"])
        W = 960; H = int(round(H0 * W / W0 / 2.0)) * 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=a.conf, verbose=False, device=0, max_det=3)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        m = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        q0 = np.asarray(e["q"], float).reshape(4, 2)
        q1, info = edgefit(m, q0, W, H)
        e0, e0w = quad_err(q0, g)
        if q1 is None:
            rows[fid] = dict(vid=vid, fno=fno, e0=round(e0, 2), e1=None, why=info.get("why"))
            continue
        e1, e1w = quad_err(q1, g)
        rows[fid] = dict(vid=vid, fno=fno, e0=round(e0, 2), e1=round(e1, 2),
                         e0w=round(e0w, 2), e1w=round(e1w, 2), info=info,
                         q=[[round(x, 1), round(y, 1)] for x, y in q1])
        if len(rows) % 20 == 0:
            print("已评", len(rows), flush=True)
    for c in caps.values():
        c.release()
    ok = [r for r in rows.values() if r.get("e1") is not None]
    import statistics as st
    e0 = sorted(r["e0"] for r in ok); e1 = sorted(r["e1"] for r in ok)
    print("\n== edgefit 99 帧 ==")
    print("原单帧  中位 %.2f%% p90 %.2f%% ≤2%% %d ≤5%% %d >10%% %d"
          % (st.median(e0), e0[int(.9*(len(e0)-1))], sum(x<=2 for x in e0), sum(x<=5 for x in e0), sum(x>10 for x in e0)))
    print("edgefit 中位 %.2f%% p90 %.2f%% ≤2%% %d ≤5%% %d >10%% %d"
          % (st.median(e1), e1[int(.9*(len(e1)-1))], sum(x<=2 for x in e1), sum(x<=5 for x in e1), sum(x>10 for x in e1)))
    print("有解 %d/%d  变好 %d  变差 %d" % (len(ok), len(rows),
          sum(1 for r in ok if r["e1"] < r["e0"] - 0.5), sum(1 for r in ok if r["e1"] > r["e0"] + 0.5)))
    for fid in ("v0019_f0000604", "v0019_f0001869"):
        if fid in rows:
            print(fid, rows[fid])
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
