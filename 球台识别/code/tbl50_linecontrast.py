# -*- coding: utf-8 -*-
"""任务-050 第七轮 第 1 步：量「白线到底有多看得见」—— 给这个问题一个硬上限。

为什么
------
第七轮第 0 步做了对照：CLAHE 把边缘检出率（hit）从 0.61 拉到 0.71，
但残差中位一动不动（3.78 → 3.74）。说明差的不是"检不到"，而是"检到的位置是乱的"。
那就得回头问一个更基本的问题：**这些画面里，白线和台面的亮度差到底有多少？**
如果差值只有几个灰度级，任何梯度类算法都无从下手，这不是模型的问题。

做法
----
沿四角四条边采样，每点取法向 ±8px 的灰度剖面：
  peak   = 剖面最大值（白线峰）
  base   = 台面一侧的中位（取内法向 3–8px 范围）
  bg     = 外侧 3–8px 范围的中位
  contrast = peak - max(base, bg)      # 白线相对两侧的对比度
再统计「plateau」：白线是否为一条有宽度的平顶（真白线）还是单像素噪声尖。

判据（经验，写死在脚本里，便于复核）
  contrast ≥ 25 → 白线清楚，算法没理由失败
  12–25         → 弱，但可做
  < 12          → 接近极限，梯度类方法不可靠

用法：
  python tbl50_linecontrast.py --quads /gemini/data-1/tbl50_kp/quads_kp.json --n 6
"""
import argparse
import json
import os

import cv2
import numpy as np

import tbl44_geom as G

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
R = 8          # 法向采样半径
M = 48         # 每条边采样点数


def bilinear(img, xs, ys):
    h, w = img.shape[:2]
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    fx, fy = xs - x0, ys - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
            + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)


def edge_contrast(gray, quad, r=R, m=M):
    """→ (contrasts, plateau_frac)，每条边若干采样点。"""
    q = np.asarray(quad, float)
    ctr = q.mean(0)
    cons, plats = [], []
    d = np.arange(-r, r + 1, dtype=np.float32)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        L = float(np.linalg.norm(b - a))
        if L < 16:
            continue
        n_use = max(8, int(m * min(1.0, L / 150.0)))
        t = np.linspace(0.10, 0.90, n_use)
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        nx, ny = (b[1] - a[1]) / L, -(b[0] - a[0]) / L
        # 法向朝外（远离质心）
        if np.dot(np.array([nx, ny]), ctr - np.array([a[0], a[1]])) > 0:
            nx, ny = -nx, -ny
        xs = px[:, None] + nx * d[None, :]
        ys = py[:, None] + ny * d[None, :]
        prof = bilinear(gray.astype(np.float32), xs.ravel(), ys.ravel()).reshape(len(t), len(d))
        peak = prof.max(axis=1)
        inner = prof[:, d <= -2]              # 内侧（台面）
        outer = prof[:, d >= 2]               # 外侧（背景）
        base = np.maximum(np.median(inner, axis=1), np.median(outer, axis=1))
        cons.append(peak - base)
        # 平顶判据：峰值附近 ±1px 都接近峰值 = 有宽度的白线
        k = np.argmax(prof, axis=1)
        ok = 0
        for j, kk in enumerate(k):
            if 1 <= kk < len(d) - 1:
                nb = prof[j, [kk - 1, kk + 1]]
                ok += int(np.min(nb) >= peak[j] - 8)
        plats.append(ok / max(len(k), 1))
    if not cons:
        return np.zeros(0), 0.0
    return np.concatenate(cons), float(np.mean(plats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quads", default="/gemini/data-1/tbl50_kp/quads_kp.json")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/linecontrast.json")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.quads, encoding="utf-8"))
    out = []
    print("%-26s %-6s %8s %8s %8s %7s" % ("场次", "机位", "对比度中位", "p25", "p75", "平顶率"))
    print("-" * 74)
    for r in rows:
        if not r.get("ok"):
            continue
        sk = r["sk"]
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx[sk].get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s_f = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / float(r.get("W") or 960)
        q_vid = np.asarray(r["quad"], float) * s_f
        cons, plats = [], []
        for t in np.linspace(int(nfr * 0.08), int(nfr * 0.92), a.n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                continue
            c, p = edge_contrast(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), q_vid)
            if len(c):
                cons.append(c)
                plats.append(p)
        cap.release()
        if not cons:
            continue
        c = np.concatenate(cons)
        rec = dict(sk=sk, kind=r.get("kind"), med=float(np.median(c)),
                   p25=float(np.percentile(c, 25)), p75=float(np.percentile(c, 75)),
                   plateau=float(np.mean(plats)))
        out.append(rec)
        print("%-26s %-6s %8.1f %8.1f %8.1f %7.2f"
              % (sk[:24], r.get("kind"), rec["med"], rec["p25"], rec["p75"], rec["plateau"]),
              flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if out:
        meds = np.array([r["med"] for r in out])
        print()
        print("对比度中位：全局 %.1f   清楚(≥25) %d 场   弱(12–25) %d 场   极限(<12) %d 场"
              % (float(np.median(meds)), int((meds >= 25).sum()),
                 int(((meds >= 12) & (meds < 25)).sum()), int((meds < 12).sum())))
    print("LINECONTRAST_OK → %s" % a.out)


if __name__ == "__main__":
    main()
