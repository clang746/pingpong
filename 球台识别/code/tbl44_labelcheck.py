# -*- coding: utf-8 -*-
"""任务-044：用人标的"几何自洽性"挑出可疑标注（不需要人眼看图）。

为什么需要
----------
实测 `matches__002` 的人标框只覆盖台面右侧约 60%（放大图核实），
`ball_trajectory__back` 只覆盖左侧约 60%。如果这类坏标注混在训练/评测里，
所有"误差"数字都是假的。

判据（全部可自动算，且互相独立）
  1. cover  = 人标框面积 / 检测框面积。台面通常占检测框（含桌架）的一半以上，
             明显偏小说明只标了一部分；
  2. inside = 人标框中心是否落在检测框内；
  3. shape  = 人标四边形的"对边平行度"和"对角线比"。矩形投影下两条对边应近似
             平行（透视只会让它略收敛），对角线比接近 1；明显超标说明角点顺序
             错了或标歪了；
  4. edge   = 四条边上有没有白线证据（复用 tbl44_truthcheck 的剖面法）。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tbl44_geom as G     # noqa: E402
import tbl44_index as IDX  # noqa: E402
from tbl44_posegrid import load_grays   # noqa: E402
import tbl44_truthcheck as TC          # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def diag_ratio(q):
    q = np.asarray(q, float)
    d = [float(np.linalg.norm(q[i] - q[(i + 2) % 4])) for i in range(2)]
    return max(d) / max(min(d), 1e-6)


def parallel_err(q):
    """对边方向的夹角（度）。矩形投影下应接近 0。"""
    q = np.asarray(q, float)
    out = []
    for i in range(2):
        v1 = q[(i + 1) % 4] - q[i]
        v2 = q[(i + 3) % 4] - q[(i + 2) % 4]      # 对边 i+2 的方向
        a1 = np.arctan2(v1[1], v1[0])
        a2 = np.arctan2(v2[1], v2[0])
        d = abs(a1 - a2) % np.pi
        d = min(d, np.pi - d)                     # 无向夹角，折到 [0, 90°]
        out.append(np.degrees(d))
    return float(max(out))


def bbox_of(q):
    return [float(q[:, 0].min()), float(q[:, 1].min()),
            float(q[:, 0].max()), float(q[:, 1].max())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="labelcheck.json")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    bb = {r["sk"]: r for r in json.load(open(os.path.join(OUT, "diag", "bbox.json"),
                                             encoding="utf-8")) if r.get("ok")}
    rows = []
    print("%-26s %7s %7s %8s %8s %6s  %s"
          % ("场次", "覆盖比", "中心在内", "对角比", "平行差°", "白线边", "结论"))
    for sk, v in sorted(idx.items()):
        if not v.get("corners"):
            continue
        gs = load_grays(sk, 1)
        if not gs:
            continue
        H, W = gs[0].shape
        q = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        qb = bbox_of(q)
        cov, inside = None, None
        if sk in bb:
            b = bb[sk]["bbox"]
            s = W / bb[sk]["W"]
            b = [x * s for x in b]
            A1 = (qb[2] - qb[0]) * (qb[3] - qb[1])
            A2 = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
            cov = A1 / A2
            cx, cy = (qb[0] + qb[2]) / 2, (qb[1] + qb[3]) / 2
            inside = bool(b[0] - 0.1 * (b[2] - b[0]) <= cx <= b[2] + 0.1 * (b[2] - b[0])
                          and b[1] - 0.1 * (b[3] - b[1]) <= cy <= b[3] + 0.1 * (b[3] - b[1]))
        # 白线证据
        n_ok = 0
        try:
            lp = TC.long_pair(q)
            for e in range(4):
                r = TC.edge_profile(gs[0], q, e, lp=lp)
                if r is None:
                    continue
                offs, prof, ppm, L = r
                i = int(np.argmax(prof))
                base = 0.5 * (np.median(prof[:6]) + np.median(prof[-6:]))
                con = float(prof[i] - base)
                if con >= 12.0 and abs(float(offs[i])) <= 4.0:
                    n_ok += 1
        except Exception:
            pass
        dr = diag_ratio(q)
        pe = parallel_err(q)
        bad = []
        if cov is not None and cov < 0.45:
            bad.append("只标了一部分")
        if inside is False:
            bad.append("中心偏出检测框")
        if dr > 2.5:
            bad.append("对角比异常")
        if pe > 12.0:
            bad.append("对边不平行")
        if n_ok <= 1:
            bad.append("边上无白线")
        verdict = "可信" if not bad else ("可疑：" + "、".join(bad))
        print("%-26s %7s %7s %8.2f %8.1f %6d  %s"
              % (sk, "-" if cov is None else "%.2f" % cov,
                 "-" if inside is None else ("是" if inside else "否"),
                 dr, pe, n_ok, verdict))
        rows.append(dict(sk=sk, cov=cov, inside=inside, diag=float(dr), par=float(pe),
                         n_edge_ok=int(n_ok), bad=bad, verdict=verdict,
                         quad_truth=q.tolist(), L=float(np.mean(
                             [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in (0, 2)]))))
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    ok = [r for r in rows if not r["bad"]]
    print("\n可信 %d / %d" % (len(ok), len(rows)))
    if ok:
        print("可信场次：" + "、".join(r["sk"] for r in ok))


if __name__ == "__main__":
    main()
