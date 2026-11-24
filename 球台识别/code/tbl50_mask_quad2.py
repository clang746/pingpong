# -*- coding: utf-8 -*-
"""050：从掩膜取四边形的正确做法（v2）。

已量的事实（101 个标注帧）：掩膜边界离组员画的线只差 1.09px（0.45% 台长），
随帧抖动 1.41px。也就是说**掩膜是准的**，6–13% 的四角误差全在「取四边形」这一步。

v1 的两个毛病
------------
1. `approxPolyDP` 取"第一个 4 点近似" —— 4 个点经常落在边的中段，不是角，误差大；
2. 选优用"长宽比最接近 1.797" —— 这个量对噪声极敏感，反而偏爱凑巧比例对的错四边形。

v2 的做法
--------
- 候选：① 轮廓点按粗边分配 + RANSAC 拟合直线（初值用旧框）；② 同上（初值用 poly4）；
  ③ eps 扫描的 4 点近似（取面积最大的那个）；④ 旧框本身。
- 打分：**每条边到掩膜 0.5 等值线的距离**（找不到穿越就重罚）—— 直接优化「贴不贴」。
  掩膜很准时，这个量就是四角的真实误差代理。
- 只在"分数够低 + 凸 + 面积合理 + 长宽比 1.797±20%"里选。

用法
  python tbl50_mask_quad2.py --vids 6,8,9 --out /tmp/mq2.json
  python tbl50_mask_quad2.py --out ...        # 全量 101 帧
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
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960
TABLE_A = 2.74 / 1.525


# ---------- 基础几何 ----------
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


def bilinear(m, x, y):
    h, w = m.shape[:2]
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        return 0.0
    x0, y0 = int(x), int(y)
    fx, fy = x - x0, y - y0
    return float((m[y0, x0] * (1 - fx) * (1 - fy) + m[y0, x0 + 1] * fx * (1 - fy) +
                  m[y0 + 1, x0] * (1 - fx) * fy + m[y0 + 1, x0 + 1] * fx * fy))


def cross_offset(m, p, n, lo=-30.0, hi=30.0, step=0.5):
    ss = np.arange(lo, hi + 1e-6, step)
    vals = [bilinear(m, p[0] + s * n[0], p[1] + s * n[1]) for s in ss]
    best = None
    for i in range(1, len(ss)):
        a, b = vals[i - 1], vals[i]
        if (a - 0.5) * (b - 0.5) <= 0 and abs(a - b) > 1e-6:
            t = (0.5 - a) / (b - a)
            s = ss[i - 1] + t * (ss[i] - ss[i - 1])
            if best is None or abs(s) < abs(best):
                best = s
    return best


def edge_score(m, q, n_sample=13, search=25.0, detail=False):
    """每条边各自算「到掩膜 0.5 等值线的距离中位」，**取最差的那条边**。

    为什么取最差而不是全体中位：用户的判断就是「左边两个点不对、右边两个对了」——
    一半边贴、一半边错时，全体中位会把错的那半平均掉（实测旧框 16.9% 误差却只有
    1.97px 分数）。四条边里最差的那条才代表「这一段到底贴没贴」。
    """
    per = []
    q = np.asarray(q, float)
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            return (99.0, [99.0] * 4) if detail else 99.0
        u = d / L
        nn = np.array([-u[1], u[0]])
        ds = []
        for t in np.linspace(0.15, 0.85, n_sample):
            p = p0 + t * d
            s = cross_offset(m, p, nn, lo=-search, hi=search)
            ds.append(abs(s) if s is not None else search)
        per.append(float(np.median(ds)))
    sc = float(max(per))
    return (sc, per) if detail else sc


# ---------- 候选 1/2：轮廓点分配 + RANSAC ----------
def line_ransac(pts, thr=2.0, iters=60, rng=None):
    rng = rng or np.random.RandomState(0)
    if len(pts) < 6:
        return None
    best, bestn = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        p1, p2 = pts[i], pts[j]
        d = p2 - p1
        L = float(np.linalg.norm(d))
        if L < 8:
            continue
        n = np.array([-d[1], d[0]]) / L
        res = np.abs((pts - p1) @ n)
        inl = res < thr
        if inl.sum() > bestn:
            bestn, best = int(inl.sum()), (p1, n, inl)
    if best is None or bestn < 6:
        return None
    p1, n, inl = best
    sel = pts[inl]
    c = sel.mean(axis=0)
    Q = sel - c
    ev, evec = np.linalg.eigh(Q.T @ Q)
    nn = evec[:, 0]
    nn = nn / max(float(np.linalg.norm(nn)), 1e-9)
    return (float(nn[0]), float(nn[1]), float(-nn @ c)), bestn


def lines_by_assign(pts, q0, n_iter=6):
    """轮廓点按「最近的边」分配 → 每边 RANSAC 拟合 → 求交 → 用新四角重新分配。"""
    q = np.asarray(q0, float).copy()
    L0 = max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))
    out_lines = None
    for it in range(n_iter):
        # 带宽从宽到窄：初值可能整条边偏 20–30% 台长
        band = max(4.0, 0.30 * L0 * (0.62 ** it))
        lines = []
        okall = True
        for i in range(4):
            p, r = q[i], q[(i + 1) % 4]
            d = r - p
            L = float(np.linalg.norm(d))
            if L < 1e-6:
                return None
            u = d / L
            n = np.array([-u[1], u[0]])
            dist = (pts - p) @ n
            t = (pts - p) @ u
            m = (np.abs(dist) < band) & (t > -0.15 * L) & (t < 1.15 * L)
            sel = pts[m]
            if len(sel) < 6:
                okall = False
                break
            got = line_ransac(sel, thr=max(1.2, 0.004 * L0))
            if got is None:
                okall = False
                break
            ln, nk = got
            # 方向必须和粗边一致（防拟合到垂直碎边）
            if abs(ln[0] * n[0] + ln[1] * n[1]) < 0.7:
                okall = False
                break
            lines.append(ln)
        if not okall:
            break
        qq = corners_from_lines(lines)
        if qq is None or not convex(qq):
            break
        q, out_lines = qq, lines
    return out_lines


# ---------- 候选 3：eps 扫描的 4 点近似（取面积最大） ----------
def poly4_best(cnt):
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    best, best_a = None, -1
    for eps in np.arange(0.004, 0.09, 0.002):
        ap = cv2.approxPolyDP(hull, float(eps) * peri, True)
        if len(ap) != 4:
            continue
        q = ap.reshape(4, 2).astype(float)
        a = quad_area(q)
        if a > best_a and convex(q):
            best_a, best = a, q
    return best


def quad_from_hull_ordered(cnt, q_init, n_iter=6):
    """凸包点按**顺序**分段拟合 4 条边 —— 不会把相邻边的点混进来。

    掩膜轮廓是有序闭合的，所以「哪段点属于哪条边」是明确的分割问题，
    不需要靠距离带宽猜。初值只用来决定 4 个分割点，之后迭代收敛。
    """
    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(float)
    n = len(hull)
    if n < 16 or q_init is None:
        return None
    def near(p):
        return int(np.argmin(np.linalg.norm(hull - np.asarray(p, float), axis=1)))
    idx = [near(q_init[i]) for i in range(4)]
    if len(set(idx)) < 4:
        return None
    idx = sorted(idx)
    q = np.asarray(q_init, float)
    for _ in range(n_iter):
        lines = []
        for i in range(4):
            a, b = idx[i], idx[(i + 1) % 4]
            if b <= a:
                b += n
            if b - a < 3:
                return None
            pts = hull[[k % n for k in range(a, b + 1)]]
            c = pts.mean(axis=0)
            Q = pts - c
            ev, evec = np.linalg.eigh(Q.T @ Q)
            nn = evec[:, 0]
            nn = nn / max(float(np.linalg.norm(nn)), 1e-9)
            lines.append((float(nn[0]), float(nn[1]), float(-nn @ c)))
        qq = corners_from_lines(lines)
        if qq is None or not convex(qq):
            return None
        new_idx = sorted(near(qq[i]) for i in range(4))
        if len(set(new_idx)) < 4:
            break
        if new_idx == idx:
            q = qq
            break
        idx, q = new_idx, qq
    return q


# ---------- 主流程 ----------
def quad_from_mask(mask, q_hint, W, H):
    """返回 (quad, score, tag, detail)。mask 是 960x540 的概率图。"""
    mk = (mask > 0.5).astype(np.uint8) * 255
    mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 99.0, "无轮廓", {}
    cnt = max(cnts, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2).astype(float)
    cands = [("old", np.asarray(q_hint, float))]
    p4 = poly4_best(cnt)
    if p4 is not None:
        cands.append(("poly4", p4))
    for tag, init in (("ordered_old", q_hint), ("ordered_p4", p4)):
        if init is None:
            continue
        qq = quad_from_hull_ordered(cnt, init)
        if qq is not None and convex(qq):
            cands.append((tag, qq))
    for tag, init in (("assign_old", q_hint), ("assign_p4", p4)):
        if init is None:
            continue
        lns = lines_by_assign(pts, init)
        if lns is None:
            continue
        qq = corners_from_lines(lns)
        if qq is not None and convex(qq):
            cands.append((tag, qq))
    # 旧框自己的贴合度：旧框本来就贴的段（如 v20 有一帧 3.2%），
    # 新候选只是「分数略好」时不要动它 —— 实测有 6 帧被这样弄坏。
    old_sc = edge_score(mask, np.asarray(q_hint, float))
    best = None
    for tag, q in cands:
        q = np.asarray(q, float)
        if not convex(q):
            continue
        a = quad_area(q) / (W * H)
        if not (0.008 < a < 0.45):
            continue
        ratio, f = rect_aspect(q, W, H)
        ar = None if ratio is None else max(ratio, 1.0 / ratio)
        sc, per = edge_score(mask, q, detail=True)
        # 长宽比只当"像不像球台"的软判据：极端不对（<1.2 或 >2.8）才淘汰
        if ar is not None and not (1.2 <= ar <= 2.8):
            continue
        if best is None or sc < best[1]:
            best = (q, sc, tag, dict(area=round(a, 4), ratio=None if ar is None else round(ar, 3),
                                     per_edge=[round(x, 1) for x in per]))
    if best is None:
        return None, 99.0, "全不合格", {}
    # 保守规则：旧框已经够贴（≤6px），而新候选没明显更贴（<30% 改善），保留旧框
    if best[2] != "old" and old_sc <= 6.0 and best[1] > 0.70 * old_sc:
        qo = np.asarray(q_hint, float)
        if convex(qo):
            ao = quad_area(qo) / (W * H)
            if 0.008 < ao < 0.45:
                return qo, old_sc, "keep_old", dict(area=round(ao, 4), guard="old_ok")
    return best


def longest(q):
    return max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))


def corner_err(q, g):
    q = np.asarray(q, float).reshape(4, 2)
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
    ap.add_argument("--vids", default="")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/mq2_eval.json")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--save-img", default="")
    a = ap.parse_args()
    T = json.load(open(os.path.join(D, "tracks_stab.json"), encoding="utf-8"))
    T = T.get("videos", T)
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    byv = {}
    for fid in GT:
        vtxt, fno = fid[1:].split("_f")
        vid = str(int(vtxt))
        if only and vid not in only:
            continue
        byv.setdefault(vid, []).append((fid, int(fno)))
    from ultralytics import YOLO
    model = YOLO(MODEL)
    rows = []
    for vid in sorted(byv, key=int):
        if vid not in T or not T[vid].get("ok") or not T[vid].get("frames"):
            continue
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            continue
        W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        W = OUTW
        H = int(round(H0 * W / W0 / 2.0)) * 2
        for fid, fno in sorted(byv[vid], key=lambda x: x[1]):
            q0 = T[vid]["frames"].get(str(fno))
            if q0 is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            r = model.predict(fr, imgsz=960, conf=a.conf, verbose=False, device=0, max_det=3)[0]
            if r.masks is None or len(r.masks.data) == 0:
                rows.append(dict(fid=fid, ok=False, why="no mask", e0=round(corner_err(q0, GT[fid]), 2)))
                continue
            ms = r.masks.data.cpu().numpy()
            areas = [float((x > 0.5).sum()) for x in ms]
            m = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            q, sc, tag, info = quad_from_mask(m, q0, W, H)
            e0 = corner_err(q0, GT[fid])
            e1 = None if q is None else corner_err(q, GT[fid])
            rows.append(dict(fid=fid, ok=q is not None, e0=round(e0, 2),
                             e1=None if e1 is None else round(e1, 2),
                             score=None if q is None else round(sc, 2), tag=tag, info=info,
                             q=None if q is None else np.asarray(q).round(1).tolist()))
            print("%s  %5.1f%% → %s   tag=%-10s edgeScore=%5.2fpx"
                  % (fid, e0, "-" if e1 is None else "%5.1f%%" % e1, tag, sc), flush=True)
            if a.save_img and q is not None:
                vis = fr.copy()
                cv2.polylines(vis, [np.asarray(q0, np.int32).reshape(-1, 1, 2)], True, (60, 200, 60), 2)
                cv2.polylines(vis, [np.asarray(q, np.int32).reshape(-1, 1, 2)], True, (0, 220, 255), 2)
                cv2.polylines(vis, [np.asarray(GT[fid], np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 2)
                cv2.imwrite(os.path.join(a.save_img, "%s_%s.jpg" % (fid, tag)), vis)
        cap.release()
    ok = [r for r in rows if r.get("e1") is not None]
    if ok:
        e0 = sorted(r["e0"] for r in ok)
        e1 = sorted(r["e1"] for r in ok)
        print("\n—— 有结果 %d/%d ——" % (len(ok), len(rows)))
        print("旧框   中位 %5.2f%%  p90 %6.2f%%  ≤5%% %d" % (np.median(e0), np.percentile(e0, 90), sum(1 for x in e0 if x <= 5)))
        print("新拟合 中位 %5.2f%%  p90 %6.2f%%  ≤5%% %d  ≤2%% %d  ≤1%% %d"
              % (np.median(e1), np.percentile(e1, 90), sum(1 for x in e1 if x <= 5),
                 sum(1 for x in e1 if x <= 2), sum(1 for x in e1 if x <= 1)))
        print("变好 %d/%d" % (sum(1 for r in ok if r["e1"] < r["e0"] - 0.2), len(ok)))
        from collections import Counter
        print("选中的候选：", Counter(r["tag"] for r in ok))
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
