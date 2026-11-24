# -*- coding: utf-8 -*-
"""任务-050 第十轮：给四角算「把握度」——只用图像证据，不靠拟合残差。

为什么重做
----------
零样本那版把握度（in5 + 拟合残差 + 检测分）实测是**反向**的：按它筛，中位误差从 3.7% 涨到
9–34%。原因是"拟合残差小"只说明四边贴住了**某个**轮廓，贴住一张小凳子也会很小。

真正的证据是两条（人眼看台子也是这两条）：
  1. **边上有没有边**：沿预测四边形四条边采样，看图像梯度是否真的在这里跳变
     （`edge`，用全图梯度 p90 归一化；台面边界对地板/墙的对比很强）；
  2. **里外是不是两种东西**：边两侧各取一条窄带，看颜色差（`sep`）。
错框通常压在地板/观众席上，这两项都会低。

用法（CPU，纯 cv2）：
  /gemini/code/envs/tbl36/bin/python tbl50_conf.py --pred /gemini/data-1/tbl50_human/pred_zs.json
"""
import argparse
import json
import os

import cv2
import numpy as np

HUMAN = "/gemini/data-1/tbl50_human/labels.json"


def edge_and_sep(gray, bgr, q, n_per_edge=48, band=7.0):
    H, W = gray.shape[:2]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    gscale = float(np.percentile(mag, 90)) + 1e-6
    q = np.asarray(q, float).reshape(4, 2)
    vals, seps = [], []
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 8:
            continue
        n = np.array([-d[1], d[0]]) / L
        for t in np.linspace(0.06, 0.94, n_per_edge):
            p = a + t * d
            # 梯度：在 ±1.5px 的法向上取最大（容忍 1–2px 的定位误差）
            best = 0.0
            for o in (-1.5, -0.75, 0.0, 0.75, 1.5):
                pp = p + n * o
                x, y = int(round(pp[0])), int(round(pp[1]))
                if 0 <= x < W and 0 <= y < H:
                    best = max(best, float(mag[y, x]))
            vals.append(best / gscale)
            # 里外颜色差：法向两侧各取 band 内的均值
            pa, pb = p + n * band, p - n * band
            ca = cb = None
            for pt, which in ((pa, 0), (pb, 1)):
                x, y = int(round(pt[0])), int(round(pt[1]))
                if 0 <= x < W and 0 <= y < H:
                    v = lab[max(0, y - 2):y + 3, max(0, x - 2):x + 3].reshape(-1, 3).mean(0)
                    if which == 0:
                        ca = v
                    else:
                        cb = v
            if ca is not None and cb is not None:
                seps.append(float(np.linalg.norm(ca - cb)))
    if not vals:
        return 0.0, 0.0
    return float(np.median(vals)), float(np.median(seps)) if seps else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="/gemini/data-1/tbl50_human/pred_zs.json")
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = {r["frame_id"]: r for r in json.load(open(a.human, encoding="utf-8"))}
    base = os.path.dirname(a.human)
    P = json.load(open(a.pred, encoding="utf-8"))
    frames = P["frames"] if isinstance(P, dict) and "frames" in P else P
    out = {}
    for fid, q in frames.items():
        r = rows.get(fid)
        if not r:
            continue
        bgr = cv2.imread(os.path.join(base, r["img"]))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        e, s = edge_and_sep(gray, bgr, q)
        out[fid] = dict(edge=e, sep=s, conf=0.6 * min(1.0, e / 0.5) + 0.4 * min(1.0, s / 60.0))
    dst = a.out or (os.path.splitext(a.pred)[0] + "_conf.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("CONF_OK %d 帧 → %s" % (len(out), dst))


if __name__ == "__main__":
    main()
