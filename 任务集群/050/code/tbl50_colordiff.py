# -*- coding: utf-8 -*-
"""任务-050 第七轮 第 2 步：台面 vs 背景的颜色差（Lab ΔE）。

为什么量这个
------------
第 1 步量出白线对比度只有 3–5 个灰度级（17/20 场），这就是「一直卡在 2.4–2.9px」的根因。
既然白线看不见，就得看**台面本身**还剩下多少可用的信号：台面的颜色（绿/蓝）和地板/墙的差异
通常比白线大得多。如果 ΔE 足够大，「按颜色找台面区域 → 拟合四角」就是一条不依赖白线的路。

指标
----
ΔE(Lab) = 台面内部（四角缩到 72%）的平均色 与 角外 12–30% 环带的平均色 的欧氏距离。
  ≥ 30 → 颜色很分明，颜色分割大概率可用
  15–30 → 弱但可能够
  < 15 → 颜色也不分，只能靠形状/时序/上下文
"""
import json
import os

import cv2
import numpy as np

IDX = json.load(open("/gemini/data-1/tbl50_self/tbl44_index.json", encoding="utf-8"))
KP = {r["sk"]: r for r in json.load(open("/gemini/data-1/tbl50_kp/quads_kp.json",
                                         encoding="utf-8")) if r.get("ok")}
LC = {r["sk"]: r for r in json.load(open("/gemini/data-1/tbl50_kp/linecontrast.json",
                                         encoding="utf-8"))}


def poly(q, k):
    c = q.mean(0)
    p = (c + (q - c) * k).astype(np.int32)
    return p.reshape(-1, 1, 2)


def main():
    print("%-26s %-6s %8s %8s" % ("场次", "机位", "白线对比", "台面ΔE"))
    print("-" * 56)
    res = []
    for sk, r in KP.items():
        vp = os.path.join("/gemini/data-1/videos", "v%s.mp4" % IDX[sk]["ref_video_id"])
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 960.0
        q = np.asarray(r["quad"], float) * s
        des = []
        for t in np.linspace(int(n * 0.15), int(n * 0.85), 4).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                continue
            lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB).astype(np.float32)
            mi = np.zeros(fr.shape[:2], np.uint8)
            cv2.fillPoly(mi, [poly(q, 0.72)], 255)
            mo = np.zeros(fr.shape[:2], np.uint8)
            cv2.fillPoly(mo, [poly(q, 1.30)], 255)
            cv2.fillPoly(mo, [poly(q, 1.10)], 0)
            if int((mi > 0).sum()) < 200 or int((mo > 0).sum()) < 200:
                continue
            ci = lab[mi > 0].mean(0)
            co = lab[mo > 0].mean(0)
            des.append(float(np.linalg.norm(ci - co)))
        cap.release()
        if not des:
            continue
        de = float(np.median(des))
        lc = LC.get(sk, {}).get("med")
        res.append(dict(sk=sk, kind=r.get("kind"), line=lc, de=de))
        print("%-26s %-6s %8s %8.1f"
              % (sk[:24], r.get("kind"), ("%.1f" % lc) if lc is not None else "-", de),
              flush=True)
    json.dump(res, open("/gemini/data-1/tbl50_kp/colordiff.json", "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    arr = np.array([x["de"] for x in res])
    if len(arr):
        print()
        print("台面 vs 背景 ΔE：中位 %.1f   p25 %.1f   p75 %.1f"
              % (float(np.median(arr)), float(np.percentile(arr, 25)),
                 float(np.percentile(arr, 75))))
        print("  ≥30 %d 场   15–30 %d 场   <15 %d 场"
              % (int((arr >= 30).sum()), int(((arr >= 15) & (arr < 30)).sum()),
                 int((arr < 15).sum())))


if __name__ == "__main__":
    main()
