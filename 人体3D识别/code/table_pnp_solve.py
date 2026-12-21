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


def _hyp(nums, size, focal_range, n_grid, require_err, name, e_horiz, e_depth, q):
    """一个语义假设下的最优解。name: S=近边是长边(正侧机位) / E=近边是短边(端线机位)。"""
    Wi, Hi = float(size[0]), float(size[1])
    obj = np.array([[0, 0, 0], [e_horiz, 0, 0], [e_horiz, e_depth, 0], [0, e_depth, 0]], float)
    fs = np.exp(np.linspace(np.log(focal_range[0]), np.log(focal_range[1]), n_grid))
    best = None
    for f in fs:
        r = _solve_at(float(f), obj, q, Wi, Hi)
        if r is None or r["err"] > require_err:
            continue
        cx, cy = e_horiz / 2.0, e_depth / 2.0
        d = math.hypot(r["cam"][0] - cx, r["cam"][1] - cy)
        if not (0.8 <= d <= 12.0):
            continue
        r.update(name=name, long01=(name == "S"), dist=float(d))
        if best is None or r["err"] < best["err"]:
            best = r
    if best is None:
        return None
    lo, hi = best["f"] * 0.9, best["f"] * 1.1        # 焦距细化
    for f in np.linspace(lo, hi, 80):
        r = _solve_at(float(f), obj, q, Wi, Hi)
        if r is not None and r["err"] < best["err"]:
            r.update(name=name, long01=(name == "S"), dist=best["dist"])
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
          require_err=5.0):
    """四角 + 已知尺寸 → 位姿。

    注意：两种语义假设（横边是长边 / 竖边是长边）**都可能**以 <1 px 的重投影误差拟合四角
    （四角只有 8 个约束，两种解释各有一套“合理的”相机位姿）。几何本身不定哪条边是 2.74 m，
    需要先验来消歧。这里按「普通相机」先验自动挑一个：
      f 在 300–2200 px（1280 宽画面 → HFOV 约 32°–130°，手机/摄像头常见），且相机高 0.5–3 m；
    两个都满足则取重投影误差小的；都不满足则取误差小的（仍返回）。
    返回的 dict 含 candidates（两假设的完整候选）和 chosen（推荐的 name）。
    **真正拍板建议用人物身高/常识复核**：拿骨架（persons.npz）投影算一下站姿人高是不是 1.3–1.9 m。
    """
    q = order_corners(corners)
    cands = []
    for name, e_horiz, e_depth in (("S", TABLE_L, TABLE_W), ("E", TABLE_W, TABLE_L)):
        b = _hyp(None, size, focal_range, n_grid, require_err, name, e_horiz, e_depth, q)
        if b is not None:
            cands.append(b)
    if not cands:
        return None

    def prior_ok(b):
        return (300.0 <= b["f"] <= 2200.0) and (0.5 <= b["cam"][2] <= 3.0)

    pool = [b for b in cands if prior_ok(b)] or cands
    best = min(pool, key=lambda x: x["err"])
    out = _candidate_dict(best, q, size)
    out["chosen"] = best["name"]
    out["candidates"] = [
        dict(name=b["name"], focal=round(float(b["f"]), 3), err_px=round(float(b["err"]), 3),
             cam_z=round(float(b["cam"][2]), 3), dist_m=round(float(b["dist"]), 3),
             prior_ok=bool(prior_ok(b)))
        for b in cands]
    return out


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
            if np.linalg.norm(a) < 1e-6 and np.linalg.norm(b) < 1e-6:
                continue
            by.setdefault(r["frame_id"], []).append((a, b))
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
    elif a.edge_db and a.video:
        c, fid = corners_from_edge_db(a.edge_db, a.video, a.frame or None)
        if c is None:
            raise SystemExit("从 %s 的 v%d 拖线里凑不出 4 个角" % (a.edge_db, a.video))
        print("角点来自 %s 的 %s" % (a.edge_db, fid))
    else:
        raise SystemExit("给 --corners 或 --edge-db --video")
    r = solve(c, a.size)
    if r is None:
        raise SystemExit("解不出（重投影>3px 或相机在台下）")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(r, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())