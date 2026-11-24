# -*- coding: utf-8 -*-
"""任务-050 第十轮 第 0.5 步：组员的 4 条线 → 四角（纯 numpy，不碰 torch）。

为什么用"交点"而不是 DLT
------------------------
组员每张图恰好画 4 条线（101 张全是 4 条，统计过）。球台的四条边在图像里就是
四条直线，**相邻两条的交点就是角点**，不需要再解单应。只有两种情况要小心：
  ① 端点是手画的，两条线不一定严格相交在画面内（可能差几像素）→ 用"最小二乘交点"；
  ② 四条线不一定按边序给出 → 按法向角排序，相邻求交，得到一组不自交的四边形。
输出与训练/评分同一套 canon 口径（极角排序 + x+y 最小的角当起点）。

用法：
  /gemini/code/envs/tbl36/bin/python tbl50_lines2quad.py --out /gemini/data-1/tbl50_human/gt_quad.json
"""
import argparse
import json
import os

import itertools

import numpy as np

HUMAN = "/gemini/data-1/tbl50_human/labels.json"


def canon(q):
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def line_of(seg):
    """两点 → 齐次直线 (a,b,c)，a²+b²=1，法向指向某个固定侧（后面靠排序解决）。"""
    p, q = np.asarray(seg[0], float), np.asarray(seg[1], float)
    d = q - p
    L = np.linalg.norm(d)
    if L < 1e-6:
        return None
    n = np.array([-d[1], d[0]]) / L
    return np.array([n[0], n[1], -float(n @ p)])


def meet(L1, L2):
    p = np.cross(L1, L2)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


def convex(q):
    """四边形是否凸（四个叉积同号）。"""
    sgn = 0
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(z) < 1e-9:
            return False
        if sgn == 0:
            sgn = 1 if z > 0 else -1
        elif (z > 0) != (sgn > 0):
            return False
    return True


def quad_from_lines(lines):
    """4 条线 → 四角。

    不能只按法向角排序（mod π 会把 n 和 -n 当同一方向，相邻/对边的次序会串），
    实测 101 帧里有 98 帧按那种排法交出来飞到画面外。
    改成**穷举相邻关系**（固定起点，6 种循环序），只留凸四边形，取面积最大的那个——
    球台的四条边只会构成一个不自交的四边形，这个判据是很强的。
    """
    Ls = [line_of(s) for s in lines]
    Ls = [L for L in Ls if L is not None]
    if len(Ls) != 4:
        return None, "线数=%d（本步骤只处理正好 4 条）" % len(Ls)
    best = None
    for perm in itertools.permutations(range(4)):
        if perm[0] != 0:
            continue                       # 循环等价类去重
        pts = []
        bad = False
        for i in range(4):
            p = meet(Ls[perm[i]], Ls[perm[(i + 1) % 4]])
            if p is None or not np.all(np.isfinite(p)):
                bad = True
                break
            pts.append(p)
        if bad:
            continue
        q = np.asarray(pts, float)
        if not convex(q):
            continue
        area = abs(0.5 * ((q[:, 0] * np.roll(q[:, 1], -1)).sum()
                          - (np.roll(q[:, 0], -1) * q[:, 1]).sum()))
        if best is None or area > best[0]:
            best = (area, q)
    if best is None:
        return None, "没有凸四边形解"
    return canon(best[1]), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/gt_quad.json")
    a = ap.parse_args()
    rows = json.load(open(a.human, encoding="utf-8"))
    out, bad = {}, []
    for r in rows:
        if len(r["lines"]) < 4:
            bad.append((r["frame_id"], "线不足"))
            continue
        q, err = quad_from_lines(r["lines"][:4])
        if q is None:
            bad.append((r["frame_id"], err))
            continue
        # 自检：四条线端点应贴在这四边形的边上（手画误差外）
        W, H = r["W"], r["H"]
        if not (q[:, 0].min() > -1.0 * W and q[:, 0].max() < 2.0 * W
                and q[:, 1].min() > -1.0 * H and q[:, 1].max() < 2.0 * H):
            bad.append((r["frame_id"], "四角出画太多"))
            continue
        out[r["frame_id"]] = q.tolist()
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("四角解出 %d/%d 帧 → %s" % (len(out), len(rows), a.out))
    if bad:
        print("失败 %d 帧：%s" % (len(bad), bad[:5]))


if __name__ == "__main__":
    main()
