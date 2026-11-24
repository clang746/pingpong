# -*- coding: utf-8 -*-
"""调试一帧：rect_aspect 的 f + IPPE 两支解的相机位置与残差。"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl56_calib import L, WDT, rect_aspect, cam_center  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
quads = json.load(open(A + "/gt_quad_all.json"))
lab = {r["frame_id"]: r for r in json.load(open(A + "/labels.json"))}
fid = [k for k in quads if k.startswith("v0070")][0]
q = np.asarray(quads[fid], float).reshape(4, 2)
W, H = lab[fid]["W"], lab[fid]["H"]
cx, cy = W / 2, H / 2
a, f = rect_aspect(q, W, H)
print("帧 %s a=%.3f f=%.1f" % (fid, a, f))
K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
for long01 in (True, False):
    e1, e2 = (L, WDT) if long01 else (WDT, L)
    obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, e2, 0], [0, e2, 0]], float)
    sols, rvs, tvs, reproj = cv2.solvePnPGeneric(
        obj, q.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
    for i, (r_, t_) in enumerate(zip(rvs, tvs)):
        r_ = np.asarray(r_).flatten()
        t_ = np.asarray(t_).flatten()
        R, _ = cv2.Rodrigues(r_)
        t = t_
        C = cam_center(R, t)
        pr, _ = cv2.projectPoints(obj, r_, t, K, None)
        err = np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1))
        print("long01=%s 解%d cam=(%.2f,%.2f,%.2f) err=%.1fpx"
              % (long01, i, C[0], C[1], C[2], err))
