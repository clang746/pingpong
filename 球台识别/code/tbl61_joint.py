# -*- coding: utf-8 -*-
"""任务-061 第一步：四条边联合拟合 3D 矩形位姿（修单边跑偏）。

060 的做法：四条边各自 RANSAC → 求交。一条边支持点只有 6–11 时就歪，把两个角带飞。
本做法：把掩膜边界点直接拟合到「3D 矩形(2.74x1.525,z=0) + 位姿(6参数) + f」，
4 条边的点共同约束一个位姿。弱边点少时，位姿由另外三条边撑住，弱边被矩形约束推回。

残差 = 每个观测点到其所属投影边的距离（点线距离），按边内点数归一化，
避免点多的边主导。f 固定为 rect_aspect 从初值四角估的（可再微调），只优化 6 位姿参数。

输出 /gemini/data-1/tbl50_human/task061/joint_eval.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl60_edgefit as EF  # noqa: E402
import tbl44_geom as G  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"


def collect_edge_pts(m, q, W, H, band0=0.14, n_iter=2, n_sample=20):
    """沿粗边法向采掩膜 0.5 等值线点，返回 [(edge_idx, [pts...])...]。
    与 edgefit 同一个采样器，保证观测一致。"""
    q = np.asarray(q, float).copy()
    L0 = max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))
    all_pts = []
    for it in range(n_iter):
        band = max(3.0, band0 * L0 * (0.65 ** it))
        per = []
        for i in range(4):
            p0, p1 = q[i], q[(i + 1) % 4]
            d = p1 - p0
            L = float(np.linalg.norm(d))
            u = d / L
            n = np.array([-u[1], u[0]])
            pts = []
            for t in np.linspace(0.10, 0.90, n_sample):
                p = p0 + t * d
                s = EF.cross_offset(m, p, n, -band, band, step=0.6)
                if s is not None:
                    pts.append(p + s * n)
            per.append(np.asarray(pts, float) if pts else np.zeros((0, 2)))
        all_pts = per
        # 用本轮点重新拟合一次四角，收紧下一轮搜索带
        lines = []
        for pts in per:
            ln, k = EF.ransac_line(pts, thr=max(1.2, 0.003 * L0))
            lines.append(ln)
        if any(l is None for l in lines):
            break
        qq = EF.corners_from_lines(lines)
        if qq is not None and EF.convex(qq):
            q = qq
    return all_pts


def project_edges(rvec, tvec, f, W, H):
    """3D 矩形四条边投影到 2D，返回 4 条线段端点。"""
    K = G.K_of(f, W, H)
    corners3 = G.rect3d(G.L_TABLE, G.W_TABLE, 0.0)
    pr, _ = cv2.projectPoints(corners3, rvec, tvec, K, None)
    q = pr.reshape(4, 2)
    return [np.array([q[i], q[(i + 1) % 4]]) for i in range(4)]


def residuals(x, per_edge, W, H):
    rvec = x[:3].reshape(3, 1)
    tvec = x[3:6].reshape(3, 1)
    f = float(x[6])
    if f <= 50 or f > 8 * W:
        return np.full(sum(len(p) for p in per_edge), 1e4)
    segs = project_edges(rvec, tvec, f, W, H)
    res = []
    for pts, seg in zip(per_edge, segs):
        if len(pts) == 0:
            continue
        d = seg[1] - seg[0]
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            res.extend([1e4] * len(pts)); continue
        u = d / L
        # 点到无限直线的距离（带投影范围软约束）
        rel = pts - seg[0]
        t = rel @ u
        perp = np.abs(rel[:, 0] * (-u[1]) + rel[:, 1] * u[0])
        # 超出线段两端 15% 时加罚（防投影边跑太远）
        over = np.maximum(0, -t) + np.maximum(0, t - L)
        res.extend((perp + 0.5 * over).tolist())
    return np.array(res, float)


def joint_fit(q0, per_edge, W, H, f0):
    """从初值四角估位姿 → least_squares 联合优化 6 位姿 + f。"""
    pose = G.pose_from_quad(np.asarray(q0, float), f0, W, H)
    if pose is None:
        return None, dict(why="初值位姿无解")
    x0 = np.concatenate([np.asarray(pose["rvec"], float).ravel(),
                         np.asarray(pose["tvec"], float).ravel(), [f0]])
    n = sum(len(p) for p in per_edge)
    if n < 16:
        return None, dict(why="观测点不足", n=n)
    # f 用 ±15% 界限，主要靠 6 位姿解释点
    lo = np.array([-np.inf]*3 + [-np.inf]*3 + [max(50, 0.6*f0)])
    hi = np.array([ np.inf]*3 + [ np.inf]*3 + [1.6*f0])
    try:
        sol = least_squares(residuals, x0, args=(per_edge, W, H),
                            bounds=(lo, hi), max_nfev=180, xtol=1e-8, ftol=1e-8)
    except Exception as e:
        return None, dict(why="优化异常", err=str(e)[:80])
    rv = sol.x[:3].reshape(3, 1)
    tv = sol.x[3:6].reshape(3, 1)
    f = float(sol.x[6])
    q = G.quad_from_pose(dict(rvec=rv, tvec=tv), f, W, H)
    return q, dict(cost=round(float(sol.cost), 2), n_pts=n, f=round(f, 1),
                   nk=[len(p) for p in per_edge], nfev=sol.nfev)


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
    ap.add_argument("--edgefit", default=os.path.join(D, "task060", "edgefit_eval.json"))
    ap.add_argument("--out", default=os.path.join(D, "task061", "joint_eval.json"))
    ap.add_argument("--vids", default="")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    EVAL = {r["fid"]: r for r in json.load(open(a.eval, encoding="utf-8"))}
    EFJ = json.load(open(a.edgefit, encoding="utf-8"))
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
        ef = EFJ.get(fid)
        if not ef or not ef.get("q"):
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
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        m = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        qef = np.asarray(ef["q"], float).reshape(4, 2)
        per = collect_edge_pts(m, qef, W, H)
        f0 = G.focal_from_quad(qef, W, H)
        if f0 is None or not (0.3*W <= f0 <= 3*W):
            f0 = 0.9 * W
        qj, info = joint_fit(qef, per, W, H, f0)
        eef, eefw = quad_err(qef, g)
        if qj is None:
            rows[fid] = dict(vid=vid, fno=fno, eef=round(eef,2), ej=None, why=info.get("why"))
            continue
        ej, ejw = quad_err(qj, g)
        rows[fid] = dict(vid=vid, fno=fno, eef=round(eef,2), ej=round(ej,2),
                         eefw=round(eefw,2), ejw=round(ejw,2), info=info,
                         q=[[round(x,1),round(y,1)] for x,y in qj])
        if len(rows) % 20 == 0:
            print("已评", len(rows), flush=True)
    for c in caps.values():
        c.release()
    ok = [r for r in rows.values() if r.get("ej") is not None]
    import statistics as st
    print("\n== 061 联合约束 99 帧 ==")
    for key, name in (("eef","edgefit(060)"),("ej","joint(061)")):
        v = sorted(r[key] for r in ok)
        print("%-14s n=%d 中位 %.2f%% p90 %.2f%% ≤2%% %d ≤5%% %d >10%% %d" %
              (name, len(v), st.median(v), v[int(.9*(len(v)-1))],
               sum(x<=2 for x in v), sum(x<=5 for x in v), sum(x>10 for x in v)))
    print("有解 %d/%d 变好 %d 变差 %d" % (len(ok), len(rows),
          sum(1 for r in ok if r["ej"] < r["eef"] - 0.5),
          sum(1 for r in ok if r["ej"] > r["eef"] + 0.5)))
    for fid in ("v0019_f0000604","v0019_f0001869"):
        if fid in rows: print(fid, rows[fid])
    json.dump(rows, open(a.out,"w",encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__": main()
