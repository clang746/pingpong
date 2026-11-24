# -*- coding: utf-8 -*-
"""从人工拖线/点角推算整台四角与单应矩阵（v2：自动解标签对应）。

做法：用户拖的线段**不带标签**；每帧拖 ≥4 条线段后，穷举「拖的线段 ↔ 台面边」
的对应关系（≤P(5,4)=120 种），每种用**线版线性 DLT**（台面线上采样点 →
「投影落在图像直线上」的线性方程，SVD）秒解，残差小的再用 YOLO 球台掩膜
IoU 裁决——投影出的台面必须盖住分割出的球台。

台面平面坐标（米，x=宽 0→1.525，y=长 0→2.74，近端 y=0）：
  near (0,0)-(1.525,0)   far (0,2.74)-(1.525,2.74)
  left (0,0)-(0,2.74)    right (1.525,0)-(1.525,2.74)
  net  (0,1.37)-(1.525,1.37)

输入 diag/click_corners.json：lines = 线段列表 [[p1,p2],...]（v3.1，无标签）
或 lines dict / quad / points（旧格式，quad 顺序 [近左,近右,远右,远左]）。
输出 diag/manual_infer.json：{sk: [{frame, quad, H, n_pts, ...}, ...]}

用法：python analysis/tbl44_infer.py
"""
import json
import os
import sys
from itertools import combinations, permutations, product

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
FRAMES = os.path.join(OUT, "点角页", "frames")

L, W = 2.74, 1.525
PLANE = {  # v2 点角页旧格式兼容
    "near_left":  (0.0, 0.0),
    "near_right": (W, 0.0),
    "far_right":  (W, L),
    "far_left":   (0.0, L),
    "net_left":   (0.0, L / 2),
    "net_right":  (W, L / 2),
}
CORNERS_PLANE = np.array([[0, 0], [W, 0], [W, L], [0, L]], float)
V1_ORDER = ["near_left", "near_right", "far_right", "far_left"]
LINES_PLANE = {
    "net":  ((0.0, L / 2), (W, L / 2)),
    "near": ((0.0, 0.0), (W, 0.0)),
    "far":  ((0.0, L), (W, L)),
    "left": ((0.0, 0.0), (0.0, L)),
    "right": ((W, 0.0), (W, L)),
}
LINES_PLANE = {k: (np.asarray(a, float), np.asarray(b, float))
               for k, (a, b) in LINES_PLANE.items()}
LINE_IDS = list(LINES_PLANE.keys())


def line_residual(H, plane_seg, img_line):
    """平面线段采样点投影后到图像直线的距离（px）。"""
    p1, p2 = np.asarray(plane_seg, float)
    t = np.linspace(0.05, 0.95, 16)[:, None]
    seg = p1 + (p2 - p1) * t
    ph = np.c_[seg, np.ones(len(seg))] @ H.T
    w = ph[:, 2]
    xy = ph[:, :2] / np.where(np.abs(w) < 1e-9, 1e-9, w)[:, None]
    return xy @ img_line[:2] + img_line[2]


def dlt_from_pairs(plane_pts, img_pts):
    A = []
    for x, x2 in zip(plane_pts, img_pts):
        A.append([x[0], x[1], 1, 0, 0, 0, -x2[0] * x[0], -x2[0] * x[1], -x2[0]])
        A.append([0, 0, 0, x[0], x[1], 1, -x2[1] * x[0], -x2[1] * x[1], -x2[1]])
    _, _, vt = np.linalg.svd(np.array(A))
    return vt[-1].reshape(3, 3)


def quad_plausible(q, W, Hh):
    q = np.asarray(q, float)
    if np.any(q[:, 0] < -60) or np.any(q[:, 0] > W + 60):
        return False
    if np.any(q[:, 1] < -60) or np.any(q[:, 1] > Hh + 60):
        return False
    if abs(cv2.contourArea(q.astype(np.float32))) < 0.02 * W * Hh:
        return False
    cr = [np.cross(q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4])
          for i in range(4)]
    return min(cr) * max(cr) > 0


def mask_iou(q, masks):
    best = 0.0
    Hh, Ww = masks[0].shape[:2]
    m = np.zeros((Hh, Ww), np.uint8)
    cv2.fillPoly(m, [np.asarray(q, np.int32)], 1)
    for mk in masks:
        inter = (m & mk).sum()
        union = (m | mk).sum()
        if union:
            best = max(best, inter / union)
    return best


def solve_assignment(segs, verbose=True):
    """拖的线段（无标签）→ 穷举对应 → 线性 DLT → 残差过滤 → 候选列表。"""
    k = len(segs)
    results = []
    if k < 4:
        return results, "线段不足 4 条（%d），解不出 8 自由度单应" % k
    segs = [np.asarray(s, float) for s in segs]
    img_lines = []
    for s in segs:
        d = s[1] - s[0]
        l = np.array([d[1], -d[0], -(d[1] * s[0][0] - d[0] * s[0][1])])
        img_lines.append(l / np.hypot(l[0], l[1]))
    n_try = 0
    stop = False
    for plane_combo in combinations(LINE_IDS, 4):
        for seg_idx in combinations(range(k), 4):
            ch_segs = [segs[i] for i in seg_idx]
            ch_lines = [img_lines[i] for i in seg_idx]
            # 枚举拖动方向翻转（2^4）：用户拖的方向可能与台面坐标方向相反
            for fl in product((0, 1), repeat=4):
                s_use = [c[::-1] if f else c for c, f in zip(ch_segs, fl)]
                for perm in permutations(range(4)):
                    plane_pts, img_pts = [], []
                    for pi, si in zip(plane_combo, perm):
                        p1, p2 = LINES_PLANE[pi]
                        for t in np.linspace(0.15, 0.85, 4):
                            plane_pts.append(p1 + (p2 - p1) * t)
                        s = s_use[si]
                        for t in np.linspace(0.15, 0.85, 4):
                            img_pts.append(s[0] + (s[1] - s[0]) * t)
                    n_try += 1
                    if n_try > 6000:
                        stop = True
                        break
                    try:
                        H = dlt_from_pairs(np.array(plane_pts),
                                           np.array(img_pts))
                    except Exception:
                        continue
                    res = []
                    for pi, si in zip(plane_combo, perm):
                        res.extend(line_residual(H, LINES_PLANE[pi],
                                                 ch_lines[si]))
                    med = float(np.median(np.abs(res)))
                    if med < 12.0:
                        results.append(dict(H=H, res=med, ids=plane_combo,
                                            perm=perm, segs=seg_idx))
                    if stop:
                        break
                if stop:
                    break
            if stop:
                break
        if stop:
            break
    if verbose:
        print("  穷举 %d 种对应，%d 个残差<12px" % (n_try, len(results)),
              flush=True)
    return results, "穷举 %d，合法 %d" % (n_try, len(results))


def main():
    clicks = json.load(open(os.path.join(OUT, "diag", "click_corners.json"),
                            encoding="utf-8"))
    yolo = None
    need_yolo = any("lines" in e for ents in clicks.values() for e in ents)
    if need_yolo:
        cwd0 = os.getcwd()
        os.chdir(os.path.normpath(os.path.join(
            HERE, "..", "_repos", "LATTE-MV", "TableTracker")))
        from ultralytics import YOLO
        yolo = YOLO("models_yolo/yolov8n-seg-finetuned1.pt")
        os.chdir(cwd0)
        print("YOLO 已载入（用于对应关系裁决）", flush=True)

    out = {}
    for sk, entries in clicks.items():
        per = []
        # 同帧分几次保存的拖线自动合并（1~3 条先攒着，同帧凑满 4 条即可解算）
        line_acc, order, merged = {}, [], []
        for e in entries:
            if e.get("lines"):
                fb = os.path.basename(str(e.get("frame") or ""))
                segs = (e["lines"] if isinstance(e["lines"], list)
                        else list(e["lines"].values()))
                segs = [s for s in segs
                        if isinstance(s, (list, tuple)) and len(s) == 2]
                if fb not in line_acc:
                    line_acc[fb] = []
                    order.append(fb)
                line_acc[fb].extend(segs)
            else:
                merged.append(e)
        for fb in order:
            merged.append(dict(frame=fb, lines=line_acc[fb]))
        for e in merged:
            frame = str(e.get("frame") or "")
            fp = os.path.join(FRAMES, os.path.basename(frame))
            cim = G.imread_safe(fp)
            if cim is None:
                continue
            Hh, Ww = cim.shape[:2]
            H = quad = mode = None
            if e.get("lines"):
                segs = (e["lines"] if isinstance(e["lines"], list)
                        else list(e["lines"].values()))
                segs = [np.asarray(s, float) for s in segs
                        if isinstance(s, (list, tuple)) and len(s) == 2]
                res, info = solve_assignment(segs)
                print("  %s 线段 %d → %s" % (os.path.basename(frame),
                                             len(segs), info), flush=True)
                # 同帧有人工点角 → 交叉验证（正确对应必须复现那些点击）
                ref_pts = None
                for other in merged:
                    if other is e:
                        continue
                    of = str(other.get("frame") or "")
                    if os.path.basename(of) == os.path.basename(frame):
                        if other.get("quad"):
                            ref_pts = np.asarray(other["quad"], float)
                        elif other.get("points") and len(other["points"]) >= 4:
                            ref_pts = np.array(
                                [other["points"][k] for k in other["points"]],
                                float)
                masks = None
                if yolo is not None and res:
                    r = yolo(cim, verbose=False, conf=0.15)[0]
                    if r.masks is not None:
                        masks = [(r.masks.data[i].cpu().numpy() > 0.5)
                                 .astype(np.uint8)
                                 for i in range(len(r.boxes.cls))]
                        masks = [cv2.resize(m, (Ww, Hh),
                                            interpolation=cv2.INTER_NEAREST)
                                 for m in masks]
                scored = []
                for c in res:
                    q = cv2.perspectiveTransform(
                        CORNERS_PLANE.reshape(-1, 1, 2), c["H"]).reshape(-1, 2)
                    if not quad_plausible(q, Ww, Hh):
                        continue
                    # 物理硬约束：近端边（q[0],q[1]）必须比远端边（q[2],q[3]）
                    # 更靠画面下方（相机在球台上方俯拍）
                    near_y = (q[0][1] + q[1][1]) / 2
                    far_y = (q[2][1] + q[3][1]) / 2
                    if near_y < far_y - 10:
                        continue
                    if ref_pts is not None:
                        dmat = np.linalg.norm(
                            q[:, None, :] - ref_pts[None, :, :], axis=2)
                        if not (all(dmat.min(axis=0) < 35)
                                and all(dmat.min(axis=1) < 35)):
                            continue
                    iou = mask_iou(q, masks) if masks else None
                    scored.append((iou if iou is not None else -1,
                                   -c["res"], q, c))
                if scored:
                    scored.sort(key=lambda s: (-s[0], -s[1]))
                    iou, _nr, q, c = scored[0]
                    H, quad = c["H"], q
                    mode = ("穷举+IoU%.2f" % iou) if iou is not None \
                        else "穷举(无掩膜)"
                else:
                    mode = "无合法对应"
            elif e.get("points") or e.get("quad"):
                pts_img, pts_pl = [], []
                if e.get("points"):
                    for label, p in e["points"].items():
                        if label in PLANE and p and len(p) == 2:
                            pts_img.append([float(p[0]), float(p[1])])
                            pts_pl.append(PLANE[label])
                elif e.get("quad"):
                    q = np.asarray(e["quad"], float)
                    if q.shape == (4, 2):
                        pts_img = q.tolist()
                        pts_pl = [PLANE[lab] for lab in V1_ORDER]
                if len(pts_img) >= 4:
                    H, _ = cv2.findHomography(
                        np.array(pts_pl, float).reshape(-1, 1, 2),
                        np.array(pts_img, float).reshape(-1, 1, 2))
                    quad = np.array(pts_img, float)
                    mode = "点×%d" % len(pts_img)
            if H is not None:
                per.append(dict(
                    frame=os.path.basename(frame),
                    quad=np.asarray(quad).round(2).tolist(),
                    H=[[round(v, 8) for v in row] for row in H.tolist()],
                    W=Ww, H_img=Hh, mode=mode))
                print("  → 四角 %s" % np.round(np.asarray(quad), 0).astype(int).tolist(),
                      flush=True)
        if per:
            out[sk] = per

    json.dump(out, open(os.path.join(OUT, "diag", "manual_infer.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→ diag/manual_infer.json（%d 场）" % len(out))


if __name__ == "__main__":
    main()
