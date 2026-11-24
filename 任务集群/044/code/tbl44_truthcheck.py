# -*- coding: utf-8 -*-
"""任务-044：人标四角体检。

为什么需要
----------
`ball_trajectory__back` 的人标框只覆盖球台左侧约 60%（放大图核实）。
如果这种坏标注不止一处，所有"相对人标"的误差数字都不可信。
所以先用**图像证据本身**量每条边：白线峰在哪、偏离标注多少、峰够不够强。

输出
----
每场次每条边：
  off_cm  白线峰沿外法向相对标注边的偏移（正=往外）
  contrast 峰的对比度（峰 - 两侧中位）
  ok      这条边是否"证据可信且标注基本对"
"""
import argparse
import glob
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
from tbl44_posegrid import load_grays, sample_many   # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def long_pair(q):
    """判断哪一对对边对应物理长边（2.74 m）。

    不能假设「边 0/2 就是长边」：`canon` 只保证边 0 是最长的**单条**边，
    而斜视时近端的短边可能比远端的长边还长。用「对边平均长度」比较才稳。
    返回 True 表示 (0,2) 是长边对。
    """
    q = np.asarray(q, float)
    L = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    return (L[0] + L[2]) >= (L[1] + L[3])


def edge_profile(gray, q, e, ppm_min=40.0, span_cm=(-12, 10), step_cm=0.4, n_s=16,
                 lp=None):
    """第 e 条边的亮度剖面 → (offs_cm, prof, ppm, L_edge)。"""
    q = np.asarray(q, float)
    p0, p1 = q[e], q[(e + 1) % 4]
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 12:
        return None
    tv = v / L
    nrm = np.array([-tv[1], tv[0]])
    ctr = q.mean(0)
    mid = 0.5 * (p0 + p1)
    if np.dot(ctr - mid, nrm) < 0:
        nrm = -nrm                      # 指向内
    u = -nrm                            # 外法向
    lp = long_pair(q) if lp is None else lp
    is_long = (e % 2 == 0) == lp
    elm = G.L_TABLE if is_long else G.W_TABLE
    ppm = max(L / elm, ppm_min)
    ss = (np.arange(n_s) + 0.5) / n_s
    base = p0[None, :] + v[None, :] * ss[:, None]
    offs_cm = np.arange(span_cm[0], span_cm[1] + 1e-9, step_cm)
    pts = base[:, None, :] + (offs_cm[None, :, None] / 100.0) * ppm * u[None, None, :]
    I = sample_many(gray.astype(np.float32), pts.reshape(-1, 2)).reshape(len(ss), len(offs_cm))
    return offs_cm, np.median(I, axis=0), ppm, L


def analyse(sk, idx, n_frames=4, max_w=960):
    v = idx[sk]
    grays = load_grays(sk, n_frames, max_w=max_w)
    if not grays:
        return None
    H, W = grays[0].shape[:2]
    q = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
    rows = []
    for e in range(4):
        profs = []
        lp = long_pair(q)
        for g in grays:
            r = edge_profile(g, q, e, lp=lp)
            if r is None:
                continue
            offs, prof, ppm, L = r
            profs.append(prof)
        if not profs:
            rows.append(dict(edge=e, ok=False, why="边太短"))
            continue
        prof = np.median(np.stack(profs), axis=0)
        # 白线是"局部亮峰"：找最大峰，并要求两侧都明显更暗
        i = int(np.argmax(prof))
        base = 0.5 * (np.median(prof[:6]) + np.median(prof[-6:]))
        contrast = float(prof[i] - base)
        # 峰两侧要各暗至少 30%（否则是"整片亮区"，不是白线）
        lo = prof[max(0, i - 8):max(1, i - 2)].mean() if i > 3 else prof[0]
        hi = prof[min(len(prof) - 1, i + 8):][:6].mean() if i < len(prof) - 3 else prof[-1]
        both_dark = bool(min(lo, hi) < prof[i] - 0.35 * contrast)
        # 峰的半高宽（换算成 cm）
        half = prof[i] - 0.5 * contrast
        k = i
        while k > 0 and prof[k] > half:
            k -= 1
        k2 = i
        while k2 < len(prof) - 1 and prof[k2] > half:
            k2 += 1
        width_cm = float((k2 - k) * 0.4)
        off_cm = float(offs[i])
        ok = bool(contrast >= 12.0 and both_dark and abs(off_cm) <= 4.0)
        rows.append(dict(edge=e, off_cm=off_cm, contrast=contrast, width_cm=width_cm,
                         ok=ok, ppm=ppm, L=L,
                         why="" if ok else
                         ("弱对比" if contrast < 12 else
                          ("非白线(无两侧暗)" if not both_dark else "偏移过大"))))
    good = [r for r in rows if r.get("ok")]
    return dict(sk=sk, W=v["W"], H=v["H"], rows=rows,
                n_ok=len(good), n_edge=len(rows),
                off_med=float(np.median([r["off_cm"] for r in good])) if good else None,
                verdict=("好" if len(good) == 4 else ("可用" if len(good) >= 3 else
                         ("弱" if len(good) >= 2 else "坏"))),
                L_px=float(np.mean([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in (0, 2)])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default="truthcheck.json")
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    out = []
    print("%-26s %5s %-5s %8s %8s  %s" % ("场次", "台长", "结论", "偏移cm", "有效边", "各边"))
    for sk in sks:
        if not idx.get(sk, {}).get("corners"):
            continue
        r = analyse(sk, idx)
        if r is None:
            continue
        out.append(r)
        per = " ".join("%s%+5.1f/%3.0f%s" % (
            "NE"[r["rows"][i]["edge"] % 2] if False else str(r["rows"][i]["edge"]),
            r["rows"][i].get("off_cm", 0), r["rows"][i].get("contrast", 0),
            "" if r["rows"][i].get("ok") else "×") for i in range(len(r["rows"])))
        print("%-26s %5.0f %-5s %8s %5d/4  %s"
              % (sk, r["L_px"], r["verdict"],
                 "-" if r["off_med"] is None else "%+.1f" % r["off_med"],
                 r["n_ok"], per))
    json.dump(out, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print()
    cnt = {}
    for r in out:
        cnt[r["verdict"]] = cnt.get(r["verdict"], 0) + 1
    print("结论分布：", cnt)
    offs = [r["off_med"] for r in out if r["off_med"] is not None]
    if offs:
        print("人标相对白线峰的整体偏移：中位 %+.2f cm（正=人标在白线外侧）" % float(np.median(offs)))


if __name__ == "__main__":
    main()
