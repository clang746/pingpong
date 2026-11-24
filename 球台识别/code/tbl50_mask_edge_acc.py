# -*- coding: utf-8 -*-
"""050：先量上限 —— 分割掩膜的台面边界，离组员画的线到底有多远？

如果这个差距本身就有 8–10px（960 空间），那再好的四边形拟合也到不了 1% 台长，
必须换证据源（白线亚像素 / 更高分辨率 / 多帧联合）。
如果只差 2–3px，那问题在拟合算法，改算法就能大幅提升。

做法
----
对每个标注帧：YOLO 分割取最大实例 → 沿 GT 四边形的四条边各采 9 个点 →
在每个点沿法向 ±35px 扫掩膜概率，找 0.5 等值线（取离 0 最近的一个穿越）→
记录有符号偏移（正 = 掩膜边界在 GT 外侧）。

输出：每帧偏移中位、全体中位/MAD，单位 px（960 空间）和 % 台长。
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


def longest(q):
    return max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))


def bilinear(m, x, y):
    h, w = m.shape[:2]
    if x < 0 or y < 0 or x >= w - 1 or y >= h - 1:
        return 0.0
    x0, y0 = int(x), int(y)
    fx, fy = x - x0, y - y0
    return float((m[y0, x0] * (1 - fx) * (1 - fy) + m[y0, x0 + 1] * fx * (1 - fy) +
                  m[y0 + 1, x0] * (1 - fx) * fy + m[y0 + 1, x0 + 1] * fx * fy))


def cross_offset(m, p, n, lo=-35.0, hi=35.0, step=0.5):
    """沿法向找概率 0.5 的穿越点，返回离 0 最近的有符号偏移（正=沿 n 方向）。"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/mask_edge_acc.json")
    ap.add_argument("--conf", type=float, default=0.10)
    a = ap.parse_args()
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    fids = list(GT)
    if a.limit:
        fids = fids[:a.limit]
    from ultralytics import YOLO
    model = YOLO(MODEL)
    byv = {}
    for fid in fids:
        vtxt, fno = fid[1:].split("_f")
        byv.setdefault(str(int(vtxt)), []).append((fid, int(fno)))
    rows = []
    for vid in sorted(byv, key=int):
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            continue
        W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        W = OUTW
        H = int(round(H0 * W / W0 / 2.0)) * 2
        for fid, fno in sorted(byv[vid], key=lambda x: x[1]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            r = model.predict(fr, imgsz=960, conf=a.conf, verbose=False, device=0, max_det=3)[0]
            if r.masks is None or len(r.masks.data) == 0:
                rows.append(dict(fid=fid, ok=False, why="no mask"))
                continue
            ms = r.masks.data.cpu().numpy()
            areas = [float((x > 0.5).sum()) for x in ms]
            m = ms[int(np.argmax(areas))]
            m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
            q = np.asarray(GT[fid], float).reshape(4, 2)
            L = longest(q)
            offs = []
            for i in range(4):
                p0, p1 = q[i], q[(i + 1) % 4]
                d = p1 - p0
                nn = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-6)
                for t in np.linspace(0.12, 0.88, 9):
                    p = p0 + t * d
                    s = cross_offset(m, p, nn)
                    if s is not None:
                        offs.append(s)
            if not offs:
                rows.append(dict(fid=fid, ok=False, why="no crossing"))
                continue
            offs = np.array(offs)
            rows.append(dict(fid=fid, ok=True, med=float(np.median(offs)),
                             mad=float(np.median(np.abs(offs - np.median(offs)))),
                             p90=float(np.percentile(np.abs(offs), 90)),
                             pct=100.0 * float(np.median(np.abs(offs))) / L))
            print("%s  med %+6.2fpx  MAD %5.2f  p90|.| %5.2f  (%.2f%% 台长)  n=%d"
                  % (fid, rows[-1]["med"], rows[-1]["mad"], rows[-1]["p90"], rows[-1]["pct"], len(offs)), flush=True)
        cap.release()
    ok = [r for r in rows if r.get("ok")]
    if ok:
        med = np.array([r["med"] for r in ok])
        mad = np.array([r["mad"] for r in ok])
        pct = np.array([r["pct"] for r in ok])
        print("\n帧 %d/%d ｜ 系统偏移中位 %+.2fpx（四分位 %.2f）｜ 随帧抖动 MAD 中位 %.2fpx"
              " ｜ |偏移| 中位 %.2fpx = %.2f%% 台长"
              % (len(ok), len(rows), float(np.median(med)),
                 float(np.percentile(med, 75) - np.percentile(med, 25)),
                 float(np.median(mad)), float(np.median(np.abs(med))), float(np.median(pct))))
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
