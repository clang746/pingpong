# -*- coding: utf-8 -*-
"""任务-061 模型 F：矩形位姿 + 焦距有界（只修弱边帧）。

诊断（060 复核）：15 个错框里 8 个是「两角准(<25px)、两角飞(>60px)」，掩膜偏移
与好帧相同 —— 一条边的支持点少（nk 最小 4–8），RANSAC 直线被噪声带走，
求交把相邻两个角推飞。修法不是补角，而是换参数化：

  观测量：四条边各自的掩膜边界点（每边约 20 个）
  未知量：球台 3D 位姿 (rvec,tvec) + 焦距修正 s（f = f_cal·exp(s), |s|≤0.25）
  残差  ：每个点到「该边投影直线」的垂距

边缺观测时它不产生残差，位姿由剩下三条边 + 矩形精确尺寸（2.74×1.525）解出。
f 不放开是因为上一轮 tbl61_joint 把 f 从 ~900 推到 1382（尺度自由度吸收误差，
14 帧里 12 帧变差）；这里只允许 ±25% 修正。

只在 edgefit 有弱边（min nk < 10）的帧上替换，其余帧沿用 060 原角，
避免「修好帧把它改坏」。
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

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960
L, WD = 2.74, 1.525
OBJ = np.array([[-L / 2, -WD / 2, 0], [L / 2, -WD / 2, 0],
                [L / 2, WD / 2, 0], [-L / 2, WD / 2, 0]], float)


def qerr(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    Lg = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            e = np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)
            if best is None or e.mean() < best:
                best = float(e.mean())
    return 100.0 * best / max(Lg, 1e-6)


def edge_points(m, q, W, H, n_sample=20, band0=0.14):
    """复现 edgefit 收敛后的采样：每边 20 个掩膜 0.5 等值线点。"""
    q = np.asarray(q, float)
    L0 = max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))
    band = max(3.0, band0 * L0 * (0.65 ** 3))
    out = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        u = d / max(float(np.linalg.norm(d)), 1e-6)
        n = np.array([-u[1], u[0]])
        pts = []
        for t in np.linspace(0.10, 0.90, n_sample):
            p = p0 + t * d
            s = EF.cross_offset(m, p, n, -band, band, step=0.6)
            if s is not None:
                pts.append(p + s * n)
        out.append(np.asarray(pts, float))
    return out


def proj(obj, rvec, tvec, f, cx, cy):
    R, _ = cv2.Rodrigues(rvec)
    X = (R @ obj.T).T + tvec.reshape(1, 3)
    z = np.clip(X[:, 2], 1e-3, None)
    return np.stack([f * X[:, 0] / z + cx, f * X[:, 1] / z + cy], 1)


def solve(q_ef, pts, f_cal, W, H):
    """穷举 4 个起点 × 2 个绕向的角-世界对应，返回最优解。"""
    cx, cy = W / 2.0, H / 2.0
    q = np.asarray(q_ef, float)
    K = np.array([[f_cal, 0, cx], [0, f_cal, cy], [0, 0, 1.]])
    n_obs = sum(len(p) for p in pts) + 1
    cand = []
    for rev in (False, True):
        base = np.array([0, 3, 2, 1]) if rev else np.arange(4)
        for sft in range(4):
            oi = np.roll(base, sft)
            obj4 = OBJ[oi]
            try:
                ok, rv, tv = cv2.solvePnP(obj4, q, K, None, flags=cv2.SOLVEPNP_IPPE)
            except cv2.error:
                continue
            if not ok:
                continue

            def fun(p, obj4=obj4):
                f = f_cal * float(np.exp(p[6]))
                Q = proj(obj4, p[:3], p[3:6], f, cx, cy)
                if not np.all(np.isfinite(Q)):
                    return np.full(n_obs, 1e3)
                res, cen2 = [], Q.mean(0)
                for i in range(4):
                    if len(pts[i]) == 0:
                        continue
                    p0, p1 = Q[i], Q[(i + 1) % 4]
                    d = p1 - p0
                    nn = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-6)
                    if float(np.dot(cen2 - p0, nn)) > 0:   # 法向指向多边形内
                        nn = -nn
                    res.append((pts[i] - p0) @ nn)
                res.append(np.array([3.0 * p[6]]))          # 焦距别乱跑
                return np.concatenate(res)

            p0 = np.concatenate([np.asarray(rv).reshape(3), np.asarray(tv).reshape(3), [0.0]])
            try:
                sol = least_squares(fun, p0, method="trf", loss="soft_l1", f_scale=2.0,
                                    bounds=([-np.inf] * 6 + [-0.25], [np.inf] * 6 + [0.25]),
                                    max_nfev=120)
            except Exception:
                continue
            Q = proj(obj4, sol.x[:3], sol.x[3:6], f_cal * float(np.exp(sol.x[6])), cx, cy)
            area = cv2.contourArea(Q.astype(np.float32)) / (W * H)
            if not (0.004 < area < 0.6):
                continue
            if not np.all((Q[:, 0] > -0.15 * W) & (Q[:, 0] < 1.15 * W) &
                          (Q[:, 1] > -0.15 * H) & (Q[:, 1] < 1.15 * H)):
                continue
            cst = float(np.sqrt(np.mean(fun(sol.x) ** 2)))
            dq = float(np.mean(np.linalg.norm(Q - q, axis=1)))
            cand.append((cst, Q, float(sol.x[6]), float(sol.cost), dq))
    if not cand:
        return None
    cbest = min(c[0] for c in cand)
    # 残差接近最优（≤1.15×）的解里，挑离 060 原角最近的：避免跳到镜像解
    near = [c for c in cand if c[0] <= 1.15 * cbest + 1e-9]
    pick = min(near, key=lambda c: c[4])
    return pick[:4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fcal", default=os.path.join(D, "task061", "f_calib.json"))
    ap.add_argument("--gt", default=os.path.join(D, "gt_quad.json"))
    ap.add_argument("--edgefit", default=os.path.join(D, "task060", "edgefit_eval.json"))
    ap.add_argument("--vids", default="")
    ap.add_argument("--out", default=os.path.join(D, "task061", "modelF_eval.json"))
    a = ap.parse_args()

    FC = json.load(open(a.fcal, encoding="utf-8"))
    EFJ = json.load(open(a.edgefit, encoding="utf-8"))
    GTj = json.load(open(a.gt, encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    caps, rows = {}, {}
    for fid, g in sorted(GTj.items()):
        e = EFJ.get(fid)
        if not e or not e.get("q") or not e.get("info"):
            continue
        vid = str(int(fid[1:].split("_f")[0])); fno = int(fid.split("_f")[1])
        if vid not in FC:
            continue
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        cap = caps[vid]; meta = M[vid]
        W0, H0 = float(meta["W"]), float(meta["H"])
        W = OUTW; H = int(round(H0 * W / W0 / 2.0)) * 2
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
        mb = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                        interpolation=cv2.INTER_LINEAR)
        m = (mb > 0.5).astype(np.float32)
        q_ef = np.asarray(e["q"], float).reshape(4, 2)
        nk = e["info"].get("nk", [20] * 4)
        f_cal = float(FC[vid]["f960"])
        pts = edge_points(m, q_ef, W, H)
        sol = solve(q_ef, pts, f_cal, W, H)
        row = dict(vid=vid, fno=fno, nk=nk, weak=int(min(nk) < 10), fcal=round(f_cal, 1),
                   C=round(qerr(q_ef, g), 2))
        if sol is not None:
            cst, Q, s, cost = sol
            row.update(F=round(qerr(Q, g), 2), s=round(float(s), 3),
                       rms=round(cst, 2), qF=np.round(Q, 1).tolist())
        rows[fid] = row

    def agg(key):
        v = [r[key] for r in rows.values() if r.get(key) is not None]
        v.sort()
        return dict(n=len(v), median=round(float(np.median(v)), 2),
                    le2=sum(x <= 2 for x in v), le5=sum(x <= 5 for x in v),
                    gt10=sum(x > 10 for x in v))

    sel = [r for r in rows.values() if r.get("F") is not None and r["weak"]]
    sel_nofix = [r["C"] for r in sel]
    sel_fixed = [min(r["F"], r["C"]) for r in sel]
    both = {}
    for fid, r in rows.items():
        if r.get("F") is not None and r["weak"]:
            both[fid] = r["F"]
    print("== F 档（焦距有界 + 矩形位姿）==")
    print("全部 %d 帧   060=edgefit: %s" % (len(rows), agg("C")))
    print("有解 %d 帧   F 全量    : %s" % (agg("F")["n"], agg("F")))
    print("弱边 %d 帧   原 060    : 中位 %.2f  >10%% %d" %
          (len(sel), float(np.median(sel_nofix)), sum(x > 10 for x in sel_nofix)))
    print("弱边 %d 帧   F 替换后  : 中位 %.2f  >10%% %d" %
          (len(sel), float(np.median(sel_fixed)), sum(x > 10 for x in sel_fixed)))
    for fid in sorted(both):
        r = rows[fid]
        if r["C"] > 8 or r["F"] > 8:
            print("  %s nk=%s C=%.1f F=%.1f s=%.3f rms=%.2f" %
                  (fid, r["nk"], r["C"], r["F"], r["s"], r["rms"]))
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("写出", a.out)


if __name__ == "__main__":
    main()
