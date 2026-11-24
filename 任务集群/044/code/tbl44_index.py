#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044 第 0 步：把球台标定的全部素材整理成一份索引 + 分组（冻结）。

只读平台库（`mode=ro`），不写库、不改平台。

产物（`<DATA_ROOT>/_wb_044\\`）：
    tbl44_index.json   每场次：video_id / 宽高 / 背景帧路径 / 人标四角（原始顺序）/ 分组
    tbl44_cfg.json     分组与验收口径（写死一次，之后只读）
    diag/*.jpg         诊断图（只有 train/val 组）

四角原始顺序不可靠（平台上是点击顺序，不同场次不一样）。本文件给出
`canon`：几何规范化后的顺序，定义为**近左、远左、远右、近右**（图像上看
是一个顺时针环，第 0 个点是离画面底边最近、且在同侧里靠左的那个）。

用法：
    python analysis/tbl44_index.py            # 建索引 + 诊断图
    python analysis/tbl44_index.py --no-diag  # 只建索引
"""
import argparse
import json
import os
import sqlite3

import cv2
import numpy as np
from paths import DATA_ROOT

DB = DATA_ROOT + "/platform/pingpong.db"
BG_DIR = DATA_ROOT + "/platform/table_bg"
OUT = DATA_ROOT + "/_wb_044"

# 12 个固定机位（036 第一轮的定义）
FIXED12 = ["ball_trajectory__side", "联调测试", "ball_trajectory__back",
           "ball_trajectory__front_side", "matches__009_8dc3d0", "matches__010_d3938c",
           "matches__007_c93429", "matches__006_944c3d", "matches__002_7fa8c6",
           "matches__008_6f0887", "matches__001_e6d12a", "lessons__023_35fdd2"]
MOVING8 = ["school_team__closeup", "students__001_d2287b", "students__005_c18390",
           "students__009_aa5f3f", "students__010_95227e", "students__011_d51e49",
           "students__013_318c14", "matches__004_17961f"]

# 分组：test 组只在最后报数时跑，调参/看图一律只用 train+val
TEST = ["ball_trajectory__front_side", "matches__001_e6d12a",
        "matches__006_944c3d", "matches__007_c93429",
        "matches__004_17961f", "school_team__closeup"]
VAL = ["matches__009_8dc3d0", "students__011_d51e49", "students__013_318c14"]

RULES = {
    "version": "tbl44-accept-1",
    "note": "开工前写死。误差一律同时报 px@原生分辨率 与 相对台长百分比（= px / 台面最长边 px）。",
    # 主指标：四个角到真值的距离，取 95 分位（比 max 稳、比中位严）
    "corner_p95_px1920": 6.0,
    "corner_max_px1920": 12.0,
    "frac_len_p95": 0.006,          # 0.6% 台长
    # 3D：台面四角在相机系下的距离误差（尺度由 2.74x1.525 定）
    "corner_3d_cm_p95": 2.5,
    # 姿态：台面法向与真值的夹角
    "normal_deg_p95": 1.0,
    # 自检门槛
    "reproj_rms_px": 3.0,
    "pass_min_sessions_fixed": 10,   # 12 个固定机位里至少 10 个过
    "severe_px1920": 30.0,
}


def load_db():
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    calib = {}
    for sk, corners, ref, note, at in con.execute(
            "SELECT session_key, corners, ref_video_id, note, at FROM table_calib"):
        calib[sk] = dict(corners=json.loads(corners), ref=ref, note=note, at=at)
    unus = {r[0]: r[1] for r in con.execute("SELECT session_key, reason FROM table_unusable")}
    vids = {}
    for r in con.execute("SELECT id,session_key,width,height,fps,n_frames,stored_path,status FROM videos"):
        vids[r[0]] = dict(sk=r[1], W=r[2], H=r[3], fps=r[4], n=r[5], path=r[6], status=r[7])
    con.close()
    return calib, unus, vids


def canon(q):
    """四角 → 唯一确定的顺时针环序（起点 = 最长边的起点）。

    **不能用"y 大=近、y 小=远"来分组**：斜视机位下台面长边是斜的，同一端的两个角
    y 差很大，按 y 分两两会把对角线连错。实测 matches__006/007/008/009/010 的
    对角线比达到 4.0–4.5（矩形投影应该接近 1），就是排序错了。

    改成纯几何：先取凸包（4 点的凸包天然是环序），再统一成顺时针，
    最后旋转到"最长边为第一条边"。这样同一个四边形不管你从哪个点开始给，
    输出完全一样。
    """
    q = np.asarray(q, float).reshape(4, 2)
    hull = None
    try:
        h = cv2.convexHull(q.astype(np.float32)).reshape(-1, 2)
        if len(h) == 4:
            hull = h
    except Exception:
        pass
    if hull is None:
        ctr = q.mean(0)
        ang = np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0])
        hull = q[np.argsort(ang)]
    # 统一成顺时针（图像坐标 y 向下，叉积和 < 0 表示顺时针）
    s = 0.0
    for i in range(4):
        a, b = hull[i], hull[(i + 1) % 4]
        s += a[0] * b[1] - b[0] * a[1]
    if s > 0:
        hull = hull[::-1]
    sides = np.array([np.linalg.norm(hull[(i + 1) % 4] - hull[i]) for i in range(4)])
    i0 = int(np.argmax(sides))
    return np.roll(hull, -i0, axis=0)

def quad_stats(q):
    e = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    d = [float(np.linalg.norm(q[i] - q[(i + 2) % 4])) for i in range(2)]
    # 凸性：四个叉积同号
    cr = []
    for i in range(4):
        v1 = q[(i + 1) % 4] - q[i]
        v2 = q[(i + 2) % 4] - q[(i + 1) % 4]
        cr.append(float(v1[0] * v2[1] - v1[1] * v2[0]))
    return dict(sides=e, diags=d, len=max(e), convex=bool(min(cr) > 0 or max(cr) < 0))


def group_of(sk):
    if sk in TEST:
        return "test"
    if sk in VAL:
        return "val"
    return "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-diag", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "diag"), exist_ok=True)

    calib, unus, vids = load_db()
    idx = {}
    for sk, c in sorted(calib.items()):
        ref = c["ref"]
        v = vids.get(ref)
        if v is None:
            # 有的场次 ref_video_id 指向已删的视频，退而求其次取该场次第一个有宽高的
            cand = [x for x in vids.values() if x["sk"] == sk and x["W"]]
            v = cand[0] if cand else None
            ref = None if v is None else [k for k, x in vids.items() if x is v][0]
        if v is None:
            continue
        W, H = v["W"], v["H"]
        q = np.asarray(c["corners"], dtype=float).reshape(4, 2)
        if W and H:
            q = np.clip(q, [0, 0], [W - 1, H - 1])
        qc = canon(q)
        st = quad_stats(qc)
        bg = os.path.join(BG_DIR, "%d.jpg" % ref) if ref else None
        idx[sk] = dict(
            session_key=sk, ref_video_id=ref, W=W, H=H, fps=v["fps"], n_frames=v["n"],
            video_path=v["path"], bg=bg if (bg and os.path.exists(bg)) else None,
            corners_raw=q.tolist(), corners=qc.tolist(),
            kind="fixed" if sk in FIXED12 else ("moving" if sk in MOVING8 else "other"),
            group=group_of(sk), quad=st,
            truth_note=(c["note"] or "")[:120], truth_at=c["at"],
        )
    for sk, reason in unus.items():
        if sk in idx:
            continue
        idx[sk] = dict(session_key=sk, kind="unusable", group="unusable", reason=reason)

    with open(os.path.join(OUT, "tbl44_index.json"), "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "tbl44_cfg.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rules=RULES, test=TEST, val=VAL,
                       fixed12=FIXED12, moving8=MOVING8,
                       frozen_at="2026-11-10 23:40"), f, ensure_ascii=False, indent=1)

    # ---- 汇总 ----
    rows = [v for v in idx.values() if v.get("corners")]
    print("有真值场次 %d / 全部 %d" % (len(rows), len(idx)))
    for r in sorted(rows, key=lambda x: (x["kind"], x["group"], x["session_key"])):
        print("%-8s %-6s %-30s %4dx%-4d 台长%4.0fpx 对角%4.0fpx 凸=%s bg=%s"
              % (r["kind"], r["group"], r["session_key"], r["W"], r["H"],
                 r["quad"]["len"], max(r["quad"]["diags"]), r["quad"]["convex"],
                 "Y" if r["bg"] else "N"))

    if a.no_diag:
        return
    # ---- 诊断图：只画 train/val ----
    tiles = []
    for r in sorted(rows, key=lambda x: (x["group"], x["session_key"])):
        if r["group"] == "test" or not r["bg"]:
            continue
        img = cv2.imread(r["bg"])
        if img is None:
            continue
        q = np.asarray(r["corners"])
        ov = img.copy()
        cv2.fillPoly(ov, [q.astype(np.int32)], (0, 140, 255))
        img = cv2.addWeighted(ov, 0.22, img, 0.78, 0)
        cv2.polylines(img, [q.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        for i, p in enumerate(q):
            cv2.circle(img, tuple(np.int32(p)), 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(img, str(i), tuple(np.int32(p) + np.array([7, -7])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        # 长边标注
        s = r["quad"]["sides"]
        li = int(np.argmax(s))
        m = (q[li] + q[(li + 1) % 4]) / 2
        cv2.putText(img, "L=%.0fpx" % s[li], tuple(np.int32(m)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img, "%s [%s]" % (r["session_key"], r["group"]),
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
        h, w = img.shape[:2]
        sc = 640.0 / w
        img = cv2.resize(img, (640, int(h * sc)))
        tiles.append(img)

    if tiles:
        cols = 4
        th = max(t.shape[0] for t in tiles)
        rows_n = (len(tiles) + cols - 1) // cols
        sheet = np.full((rows_n * th, cols * 640, 3), 30, np.uint8)
        for i, t in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * th:r_ * th + t.shape[0], c_ * 640:(c_ + 1) * 640] = t
        p = os.path.join(OUT, "diag", "corners_train.jpg")
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("诊断图 ->", p, sheet.shape)


if __name__ == "__main__":
    main()
