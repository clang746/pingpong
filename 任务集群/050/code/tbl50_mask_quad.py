# -*- coding: utf-8 -*-
"""050：用分割掩膜直接取「透视四边形」，替掉 minAreaRect。

minAreaRect 只会返回平面矩形，无法表达台面的透视梯形；掩膜被网/人切断时还会整体内缩。
本脚本对比三种从掩膜取四角的方式：
  A. minAreaRect（现状，作为基线）
  B. 凸包 + approxPolyDP 逼近 4 点
  C. 凸包上按四条粗边方向各找「最外支撑直线」→ 求交（对缺口更稳）
并把掩膜本身画出来，便于判断是"掩膜残缺"还是"取角方式错"。

用法
  python tbl50_mask_quad.py --vid 8 --fnos 206,639 --out /gemini/data-1/tbl50_human/mq_v8.jpg
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960


def read_frames(vid, fnos, W=OUTW):
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    H = int(round(H0 * W / W0 / 2.0)) * 2
    outs = {}
    for fno in fnos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(fno) - 1, 0))
        ok, fr = cap.read()
        if ok:
            outs[fno] = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
    cap.release()
    return outs


def poly4_from_hull(cnt):
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.015, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(float)
    # 退而求其次：取凸包上离质心最远的 4 个"角"（按角度分四象限）
    c = hull.reshape(-1, 2).mean(axis=0)
    ang = np.arctan2(hull.reshape(-1, 2)[:, 1] - c[1], hull.reshape(-1, 2)[:, 0] - c[0])
    idx = []
    for k in range(4):
        lo, hi = -np.pi + k * np.pi / 2, -np.pi + (k + 1) * np.pi / 2
        m = (ang >= lo) & (ang < hi)
        if not np.any(m):
            continue
        sel = np.where(m)[0]
        d = np.linalg.norm(hull.reshape(-1, 2)[sel] - c, axis=1)
        idx.append(sel[int(np.argmax(d))])
    if len(idx) == 4:
        return hull.reshape(-1, 2)[idx].astype(float)
    return None


def support_lines(cnt, q0):
    """沿粗四边形的四条边分配掩膜轮廓点 → 每条边拟合直线 → 迭代收紧。

    比"取最外 8% 点"稳：掩膜上人身上溢出的碎块不属于任何一条边，
    靠「点到边的距离 + 投影范围」自然被排除。
    """
    pts = cnt.reshape(-1, 2).astype(float)
    if len(pts) < 20:
        return None
    q = np.asarray(q0, float).copy()
    L0 = max(float(np.linalg.norm(np.asarray(q0, float)[(i + 1) % 4] - np.asarray(q0, float)[i])) for i in range(4))
    lines = None
    for _it in range(5):
        lines = []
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
            # 搜索带宽从宽到窄：初值可能整条边偏 20% 台长（v8 的右边偏 160px），
            # 一下收太紧就永远看不到真实边。0.20L → 0.10L → 0.05L → 0.025L
            band = max(6.0, 0.20 * L0 * (0.5 ** _it))
            m = (np.abs(dist) < band) & (t > -0.12 * L) & (t < 1.12 * L)
            sel = pts[m]
            if len(sel) < 8:
                # 放宽一次
                m = (np.abs(dist) < 2.5 * band) & (t > -0.2 * L) & (t < 1.2 * L)
                sel = pts[m]
            if len(sel) < 6:
                return None
            # 迭代重拟合，剔外点
            for _ in range(3):
                c = sel.mean(axis=0)
                Q = sel - c
                C = Q.T @ Q
                ev, evec = np.linalg.eigh(C)
                nn = evec[:, 0]
                nn = nn / max(np.linalg.norm(nn), 1e-9)
                res = np.abs((sel - c) @ nn)
                thr = max(2.5, 3.0 * float(np.median(res)))
                keep = res <= thr
                if keep.sum() < 6:
                    break
                sel = sel[keep]
            c = sel.mean(axis=0)
            Q = sel - c
            C = Q.T @ Q
            ev, evec = np.linalg.eigh(C)
            nn = evec[:, 0]
            nn = nn / max(np.linalg.norm(nn), 1e-9)
            # 直线方向应与粗边一致（避免拟合到垂直的碎边）
            if abs(float(nn @ n)) < 0.7:
                return None
            if float(nn @ n) < 0:
                nn = -nn
            lines.append((float(nn[0]), float(nn[1]), float(-nn @ c)))
        qq = corners_from_lines(lines)
        if qq is None:
            return None
        q = qq
    return lines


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", required=True)
    ap.add_argument("--fnos", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    fnos = [int(x) for x in a.fnos.split(",") if x.strip()]
    T = json.load(open(os.path.join(D, "tracks_stab.json"), encoding="utf-8"))
    T = T.get("videos", T)
    frames = read_frames(a.vid, fnos)
    if not frames:
        print("读帧失败")
        return
    from ultralytics import YOLO
    m = YOLO(MODEL)
    imgs = [frames[k] for k in sorted(frames)]
    res = m.predict(imgs, imgsz=960, conf=a.conf, verbose=False, device=0, max_det=5)
    out = {}
    for fno, r in zip(sorted(frames), res):
        img = frames[fno]
        H, W = img.shape[:2]
        record = dict(vid=a.vid, fno=fno, n_inst=0)
        vis = img.copy()
        if r.masks is None or len(r.masks.data) == 0:
            print("v%s f%d 无实例" % (a.vid, fno))
            cv2.imwrite(a.out, vis) if a.out and len(frames) == 1 else None
            out[fno] = record
            continue
        ms = r.masks.data.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(ms))
        # 选面积最大的实例（近处主台）
        areas = [float((x > 0.5).sum()) for x in ms]
        order = np.argsort(areas)[::-1]
        record["n_inst"] = len(ms)
        record["areas"] = [round(x / (W * H), 3) for x in areas]
        record["confs"] = [round(float(c), 3) for c in confs]
        mk = (ms[order[0]] > 0.5).astype(np.uint8) * 255
        mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            out[fno] = record
            continue
        cnt = max(cnts, key=cv2.contourArea)
        # A: minAreaRect
        box = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(float)
        # B: approxPolyDP
        qb = poly4_from_hull(cnt)
        # C: 支撑直线
        q0 = np.asarray(T[a.vid]["frames"].get(str(fno)), float) if T[a.vid]["frames"].get(str(fno)) else box
        lns = support_lines(cnt, q0)
        qc = corners_from_lines(lns) if lns else None
        record.update(area_mask=round(float(cv2.contourArea(cnt)) / (W * H), 3),
                      qA=box.round(1).tolist(),
                      qB=None if qb is None else qb.round(1).tolist(),
                      qC=None if qc is None else qc.round(1).tolist())
        # 叠加
        ov = img.copy()
        ov[mk > 0] = (0.55 * ov[mk > 0] + 0.45 * np.array([255, 0, 255])).astype(np.uint8)
        vis = cv2.addWeighted(ov, 0.55, img, 0.45, 0)
        cv2.polylines(vis, [box.astype(int).reshape(-1, 1, 2)], True, (60, 200, 60), 2)
        if qb is not None:
            cv2.polylines(vis, [qb.astype(int).reshape(-1, 1, 2)], True, (0, 220, 255), 2)
        if qc is not None:
            cv2.polylines(vis, [qc.astype(int).reshape(-1, 1, 2)], True, (255, 60, 60), 2)
        cv2.putText(vis, "v%s f%d green=rect yellow=poly4 blue=support" % (a.vid, fno),
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        # GT
        GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
        fid = "v%04d_f%07d" % (int(a.vid), fno)
        if fid in GT:
            cv2.polylines(vis, [np.asarray(GT[fid], np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 2)
        if a.out:
            dst = a.out.replace(".jpg", "_f%d.jpg" % fno) if len(frames) > 1 else a.out
            cv2.imwrite(dst, vis)
            print("写出", dst)
        out[fno] = record
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
