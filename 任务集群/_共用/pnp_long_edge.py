# -*- coding: utf-8 -*-
"""球台哪条边是长边:用 rect_aspect 的焦距固定 K,再比两种长边假设的 PnP 残差。

任务-011 里 WorkBuddy 认为"四个角定不出长边",理由是"4 个共面点对单应性正好 8 个约束,
怎么假设都有精确解"。**那个论证只在焦距(K)也自由时成立。** 这里 K 是固定的
(焦距由 rect_aspect 从四角反算一次,之后不再动),solvePnP 只解 6 个位姿自由度,
4 个点给 8 个约束 —— 多出 2 个,所以错的那种长边假设对不上,残差会大很多。

做法(全部写死,照着跑就能复现):
  1. 四个角按绕质心的角度排成环,从 x+y 最小的那个(左上)起,图像里顺时针 —— 不管用户点的顺序;
  2. rect_aspect(环) → (0→1 边) ÷ (0→3 边) 的真实长度比 a,和焦距 f;
  3. K = [[f,0,W/2],[0,f,H/2],[0,0,1]],**固定**;
  4. 两种假设:0→1 边是 2.74 米 / 0→1 边是 1.525 米。台面点 z=0,
     物体点 [0,0,0],[e1,0,0],[e1,e2,0],[0,e2,0];两种手性(y 取正或负)都试,
     **只留相机在台面上方的那个解**;
  5. cv2.solvePnP(SOLVEPNP_IPPE),报平均重投影误差和相机离台面的高度。

用法:
  python analysis/pnp_long_edge.py                      # 默认任务-011 那 12 个场次
  python analysis/pnp_long_edge.py matches__001_e6d12a  # 指定场次
只读库;背景帧用平台缓存 table_bg/<参考视频id>.jpg(只取宽高)。
"""
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD  # noqa: E402

DB = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform\pingpong.db")
BG = os.path.join(os.path.dirname(DB), "table_bg")
L, W_ = 2.74, 1.525
DEFAULT = ["ball_trajectory__side", "联调测试", "ball_trajectory__back",
           "ball_trajectory__front_side", "matches__009_8dc3d0", "matches__010_d3938c",
           "matches__007_c93429", "matches__006_944c3d", "matches__002_7fa8c6",
           "matches__008_6f0887", "matches__001_e6d12a", "lessons__023_35fdd2"]


def ring(pts):
    """四个角排成环:左上起,图像里顺时针(图像 y 向下,按角度升序就是顺时针)。"""
    p = np.asarray(pts, float)
    c = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p[:, 0] + p[:, 1])), axis=0)


def fit(q, K, long01):
    """一种长边假设下的最好解。→ (误差px, 相机离台面高度m) ;相机都在台面下方则 (inf, None)"""
    e1, e2 = (L, W_) if long01 else (W_, L)
    best = (float("inf"), None)
    for s in (1.0, -1.0):                              # 两种手性
        obj = np.array([[0, 0, 0], [e1, 0, 0], [e1, s * e2, 0], [0, s * e2, 0]], float)
        ok, rv, tv = cv2.solvePnP(obj, q.astype(np.float64), K, None,
                                  flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rv)
        cam = (-R.T @ tv).ravel()
        # 物体坐标 z 轴固定朝上;相机必须在台面上方(z>0)。
        # 只有一种手性能让"图像里顺时针"和"从上往下看顺时针"对上,另一种解出来相机在台下
        h = float(cam[2])
        if h <= 0:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        err = float(np.mean(np.linalg.norm(pr.reshape(-1, 2) - q, axis=1)))
        if err < best[0]:
            best = (err, h)
    return best


def main():
    names = sys.argv[1:] or DEFAULT
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    print("%-28s %7s %6s | %-22s | %-22s | %s" % (
        "场次", "长宽比", "焦距", "0→1 当长边 误差/高", "0→1 当短边 误差/高", "判定"))
    for sk in names:
        r = con.execute("SELECT corners, ref_video_id FROM table_calib WHERE session_key=?",
                        (sk,)).fetchone()
        if not r:
            print("%-28s 库里没有四角" % sk)
            continue
        im = cv2.imread(os.path.join(BG, "%d.jpg" % r[1]))
        if im is None:
            print("%-28s 没有背景帧缓存" % sk)
            continue
        H, W = im.shape[:2]
        q = ring(json.loads(r[0]))
        a, f = TD.rect_aspect(q, W, H)
        if a is None:
            print("%-28s 退化:对边近平行,焦距反算不出,长边定不了" % sk)
            continue
        K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])
        A, B = fit(q, K, True), fit(q, K, False)
        fmt = lambda x: "%7.2fpx %5.2fm" % (x[0], x[1]) if x[1] is not None else "  相机在台下(无解)"
        verdict = ("0→1 是长边" if A[0] < B[0] else "0→3 是长边")
        ratio = max(A[0], B[0]) / max(min(A[0], B[0]), 1e-6)
        print("%-28s %7.3f %6.0f | %-22s | %-22s | %s(差 %.0f 倍)" % (
            sk, a, f, fmt(A), fmt(B), verdict, ratio))


if __name__ == "__main__":
    main()
