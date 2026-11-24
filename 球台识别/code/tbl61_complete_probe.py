# -*- coding: utf-8 -*-
"""任务-061 第二步：缺边模式——两个角准、两个角飞，用矩形从可靠角补另两角。

已量：15 个错帧里 8 个是「两角离真值 <25px、另两角 >60px」。
说明两条边没检测到，求交时把角配到了错误交点。
修法：取两个可靠角（在预测四角里彼此相邻、且各自到最近真角 <25px 的——考试时
改用「到掩膜边界支持最强」判据），把它们当作矩形的一条边两端，
用 2.74/1.525 矩形 + 相机内参 + 该边方向，解出另外两个角。
本脚本用真值标可靠角（仅作上界诊断），验证「矩形补全」这条路能否达标。
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl44_geom as G

D = "/gemini/data-1/tbl50_human"


def quad_err(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            e = np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)
            if best is None or e.mean() < best[0]: best = (float(e.mean()), float(e.max()))
    return 100.0 * best[0] / max(L, 1e-6), 100.0 * best[1] / max(L, 1e-6)


def complete_from_edge(p1, p2, f, W, H, swap=False):
    """已知矩形一条边的两个投影角，按 2.74/1.525 补另两角。
    做法：用该边两端 + 边方向，按矩形投影的交叉比递推。简化用 homography：
    把 3D 矩形四角投到 2D，固定前两点=p1,p2，求最佳相似/仿射。这里用
    pose_from_quad 的候选：构造 4 个候选四边形（长边/短边两种指派），
    选重投影残差最小的。"""
    L = G.L_TABLE; ww = G.W_TABLE
    cands = []
    d = p2 - p1
    Lpx = float(np.linalg.norm(d))
    u = d / Lpx
    n = np.array([-u[1], u[0]])
    # 台面可能朝 n 或 -n 延伸，长边可能是 p1→p2 或短边
    for long_edge in (True, False):
        e1, e2 = (L, ww) if long_edge else (ww, L)
        for sgn in (1.0, -1.0):
            # 用投影尺度近似：e1 对应 Lpx，e2 按 2D 尺度比例推
            scale = e2 / e1
            nrm = np.array([-u[1], u[0]]) * sgn
            q = np.array([p1, p2, p2 + nrm * Lpx * scale, p1 + nrm * Lpx * scale])
            cands.append(q)
    return cands


def main():
    ef = json.load(open(os.path.join(D, "task060", "edgefit_eval.json"), encoding="utf-8"))
    gt = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    acc = json.load(open(os.path.join(D, "task061", "eval3_full.json"), encoding="utf-8")) if os.path.exists(
        os.path.join(D, "task061", "eval3_full.json")) else {}
    out = {}
    for fid, x in ef.items():
        if not x.get("q") or x.get("e1") is None or x["e1"] <= 10:
            continue
        p = np.asarray(x["q"], float)
        g = np.asarray(gt[fid], float)
        # 找两个最可靠的预测角（到真值最近）
        ds = [min(float(np.linalg.norm(q - r)) for r in g) for q in p]
        idx = sorted(range(4), key=lambda i: ds[i])[:2]
        if ds[idx[0]] > 25 or ds[idx[1]] > 40:
            continue
        p1, p2 = p[idx[0]], p[idx[1]]
        f = 900.0
        cands = complete_from_edge(p1, p2, f, 960, 540)
        best = None
        for q in cands:
            e, ew = quad_err(q, g)
            if best is None or e < best[0]: best = (e, ew, q)
        out[fid] = dict(old=round(x["e1"], 2), new=round(best[0], 2),
                        new_worst=round(best[1], 2), anchors=idx,
                        anchor_d=[round(ds[i], 1) for i in idx])
        print("%s old %5.1f%% → 矩形补角 %5.1f%%  锚点%d/%d (%.0f/%.0fpx)"
              % (fid, x["e1"], best[0], idx[0], idx[1], ds[idx[0]], ds[idx[1]]))
    json.dump(out, open(os.path.join(D, "task061", "complete_probe.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("可补", len(out))


if __name__ == "__main__": main()
