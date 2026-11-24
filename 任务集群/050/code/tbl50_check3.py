# -*- coding: utf-8 -*-
"""验证 3 线帧的「指派歧义」：对一个 3 线帧枚举全部 60 种世界线指派，
看有多少种能精确拟合（med≈0）、它们的四角差多远。
"""
import json
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_ident import CORNERS, LINE_KEYS, project, rodrigues, pt_line_dist, gauss_newton, line_res_factory, lookat

A = "/gemini/data-1/tbl50_human_all"
ident = json.load(open(A + "/ident.json"))
lab = {r["frame_id"]: r for r in json.load(open(A + "/labels.json"))}

fid = "v0173_f0000401"
v = ident[fid]
f = v["f"]
W, H = v["W"], v["H"]
segs = [np.asarray(s, float) for s in lab[fid]["lines"]]
print("帧 %s，%d 条线，f=%.0f" % (fid, len(segs), f))

import itertools
sols = []
for keys in itertools.permutations(LINE_KEYS, len(segs)):
    rf = line_res_factory(segs, keys, f, W / 2.0, H / 2.0)
    best = None
    for d in (2.5, 4.0, 6.5, 10.0):
        th0 = np.concatenate([np.zeros(3), np.array([0, 0, d])])
        r0 = rf(th0)
        if float(np.median(np.abs(r0))) > 300:
            continue
        th, rr, cost = gauss_newton(rf, th0)
        med = float(np.median(np.abs(rr)))
        if best is None or med < best[0]:
            best = (med, th)
    if best and best[0] < 1.0:
        th = best[1]
        proj = project(CORNERS, rodrigues(th[:3]), th[3:], f, W / 2.0, H / 2.0)
        sols.append((keys, best[0], proj))
print("60 种指派里精确拟合（med<1px）的有 %d 种" % len(sols))
if sols:
    ref = np.array(sols[0][2])
    for keys, med, proj in sols[:12]:
        dmax = float(np.max(np.linalg.norm(np.asarray(proj) - ref, axis=1)))
        print("  %s med %.2fpx  与第一种解的最大角差 %.0fpx" % (keys, med, dmax))
