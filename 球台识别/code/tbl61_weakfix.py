# -*- coding: utf-8 -*-
"""任务-061 第一步（改）：只修弱边，不动强边。

联合位姿优化实测失败（14帧12帧变差）：优化器为贴合点把 f 推飞、位姿整体漂移。
改成局部修：
  1. edgefit 四条边 + 每条边 RANSAC 支持点数；
  2. 支持点 <10 的边判弱；
  3. 弱边用它自己的点重拟合一次，但**方向锁定为对边的平行方向**（矩形对边平行），
     位置用「相邻两条强边交点」约束；
  4. 四条线求交得四角。
强边一律不动，所以好框不会整体漂移。

输出 /gemini/data-1/tbl50_human/task061/weakfix_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl60_edgefit as EF  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"


def line_from_two(p, d):
    """过点 p、方向 d（已归一）→ (a,b,c) ax+by+c=0，法向单位化。"""
    u = np.asarray(d, float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    n = np.array([-u[1], u[0]])
    return (float(n[0]), float(n[1]), float(-n @ np.asarray(p, float)))


def line_parallel_through(ln, p):
    """与 ln 平行、过 p 的直线。"""
    n = np.array([ln[0], ln[1]])
    return (float(n[0]), float(n[1]), float(-n @ np.asarray(p, float)))


def fit_weak_edge(pts, strong_dir, anchor, W, H):
    """弱边：方向 = 对边方向 strong_dir，位置取所有点到该方向的加权中位。"""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return None
    u = np.asarray(strong_dir, float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    n = np.array([-u[1], u[0]])
    # 每条线 n·x + c = 0，用中位 c 抑制离群
    cs = -(pts @ n)
    c = float(np.median(cs))
    return (float(n[0]), float(n[1]), c)


def weak_fix(q0, m, W, H, weak_th=10, band0=0.14, n_sample=20, n_iter=3):
    """返回 (q_new, info)，info 含每条边支持数、方向、是否修。"""
    q = np.asarray(q0, float).copy()
    L0 = max(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))
    last_lines, last_nk, last_pts = None, None, None
    fixed = []
    for it in range(n_iter):
        band = max(3.0, band0 * L0 * (0.65 ** it))
        lines, nk, pts_all = [], [], []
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
            ln, k = EF.ransac_line(pts, thr=max(1.2, 0.003 * L0)) if len(pts) >= 6 else (None, len(pts))
            lines.append(ln); nk.append(k); pts_all.append(np.asarray(pts, float))
        if any(l is None for l in lines):
            return None, dict(why="边拟合失败", nk=nk)
        # 弱边修正：方向用对边，位置用本边点中位数；强边保持
        weak = [i for i in range(4) if nk[i] < weak_th]
        for i in weak:
            opp = (i + 2) % 4
            d_opp = np.array([-lines[opp][1], lines[opp][0]])  # 对边方向 = 法向转 90°
            ln_new = fit_weak_edge(pts_all[i], d_opp, q[i], W, H)
            if ln_new is not None:
                lines[i] = ln_new
                fixed.append(dict(edge=i, nk=nk[i]))
        qq = EF.corners_from_lines(lines)
        if qq is None or not EF.convex(qq):
            return None, dict(why="非凸", nk=nk)
        a = EF.area(qq) / (W * H)
        if not (0.005 < a < 0.5):
            return None, dict(why="面积异常", area=round(a,4), nk=nk)
        q = qq
        last_lines, last_nk, last_pts = lines, nk, pts_all
    return q, dict(nk=last_nk, fixed=fixed, it=n_iter)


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
    ap.add_argument("--out", default=os.path.join(D, "task061", "weakfix_eval.json"))
    ap.add_argument("--vids", default="")
    a = ap.parse_args()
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
        if not e or not e.get("q"): continue
        vid = str(int(fid[1:].split("_f")[0]))
        if only and vid not in only: continue
        ef = EFJ.get(fid)
        if not ef or not ef.get("q"): continue
        fno = int(fid.split("_f")[1])
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        cap = caps[vid]
        meta = M[vid]
        W0, H0 = float(meta["W"]), float(meta["H"])
        W = 960; H = int(round(H0 * W / W0 / 2.0)) * 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
        ok, fr = cap.read()
        if not ok: continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
        if pred.masks is None or len(pred.masks.data) == 0: continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        m = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        qef = np.asarray(ef["q"], float).reshape(4, 2)
        qf, info = weak_fix(qef, m, W, H)
        eef, eefw = quad_err(qef, g)
        if qf is None:
            rows[fid] = dict(vid=vid, fno=fno, eef=round(eef,2), ej=None, why=info.get("why"))
            continue
        ej, ejw = quad_err(qf, g)
        rows[fid] = dict(vid=vid, fno=fno, eef=round(eef,2), ej=round(ej,2),
                         eefw=round(eefw,2), ejw=round(ejw,2), info=info,
                         q=[[round(x,1),round(y,1)] for x,y in qf])
        if len(rows) % 20 == 0: print("已评", len(rows), flush=True)
    for c in caps.values(): c.release()
    import statistics as st
    ok = [r for r in rows.values() if r.get("ej") is not None]
    print("\n== 061 弱边修正 ==")
    for key,name in (("eef","edgefit(060)"),("ej","weakfix(061)")):
        v=sorted(r[key] for r in ok)
        print("%-14s n=%d 中位 %.2f%% ≤2%% %d ≤5%% %d >10%% %d" %
              (name,len(v),st.median(v),sum(x<=2 for x in v),sum(x<=5 for x in v),sum(x>10 for x in v)))
    print("有解 %d/%d 变好 %d 变差 %d"%(len(ok),len(rows),
          sum(1 for r in ok if r["ej"]<r["eef"]-0.5),sum(1 for r in ok if r["ej"]>r["eef"]+0.5)))
    for fid in ("v0019_f0000604","v0019_f0001869"):
        if fid in rows: print(fid,rows[fid])
    json.dump(rows,open(a.out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
    print("写出",a.out)


if __name__=="__main__": main()
