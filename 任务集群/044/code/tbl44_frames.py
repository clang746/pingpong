#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044 第 1 步：从原视频抽「清晰帧」建数据集。

## 为什么不用平台现成的背景帧

实测 `<DATA_ROOT>/platform\\table_bg\\<id>.jpg` 有一半是**糊的**
（动镜头场次用中值合成，人一动就是重影；matches__002 那张连白线都看不出）。
在糊图上做任何检测/配准都是在拿噪声当信号。所以改成**从原视频里挑最清晰的帧**。

## 选帧规则

1. 均匀撒 N0=60 个候选帧；
2. 每帧算清晰度（灰度 Laplacian 方差，按面积归一）；
3. 取清晰度最高的 60% 里均匀铺 12 帧 + 全局最清晰的 6 帧 + 均匀铺的 4 帧（去重）；
4. 每帧记：帧号、清晰度、人标四角的「边缘对齐分」（标注在这帧上到底贴不贴）。

## 用法

    python analysis/tbl44_frames.py --build --n 16          # 全部场次
    python analysis/tbl44_frames.py --build --session xxx
    python analysis/tbl44_frames.py --session xxx --n 8     # 只出诊断图（旧模式）

产物：
    data/<场次>/f000123.jpg
    data/<场次>/index.json   [{frame, sharp, align, align_edges}, ...]
    diag/<场次>_frames.jpg   叠加图（绿=人标，黄字=帧号/清晰度/对齐分）
"""
import argparse
import json
import os
import sqlite3

import cv2
import numpy as np

import tbl44_geom as G
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_044"
DB = DATA_ROOT + "/platform/pingpong.db"


# ---------------------------------------------------------------- 小工具

def _sobel_norm(gray):
    g = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy


def edge_align_score(gray, q, search=6, n_samples=48):
    """四条边各自「法向梯度最强位置」到标注线的有符号距离（中位数, px）。

    返回 (每边距离, 平均绝对距离)。只用来看「人标在这帧上贴不贴」。
    """
    gx, gy = _sobel_norm(gray)
    q = np.asarray(q, float).reshape(4, 2)
    H, W = gray.shape[:2]
    ds = []
    ctr = q.mean(axis=0)
    for i in range(4):
        p, r = q[i], q[(i + 1) % 4]
        v = r - p
        L = float(np.linalg.norm(v))
        if L < 20:
            continue
        t = v / L
        n = np.array([-t[1], t[0]])
        if np.dot(ctr - (p + r) / 2, n) < 0:
            n = -n                      # 朝内
        u = -n                          # 朝外
        ss = np.linspace(0.08, 0.92, n_samples)
        offs = np.arange(-search, search + 0.5, 0.5)
        base = (p[None, :] + ss[:, None] * v[None, :])          # (S,2)
        P = base[:, None, :] + offs[None, :, None] * u[None, None, :]
        Pf = P.reshape(-1, 2)
        xs = np.clip(Pf[:, 0], 0, W - 1).astype(np.float32)
        ys = np.clip(Pf[:, 1], 0, H - 1).astype(np.float32)
        gxs = cv2.remap(gx, xs.reshape(-1, 1), ys.reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        gys = cv2.remap(gy, xs.reshape(-1, 1), ys.reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        prof = np.abs(gxs * u[0] + gys * u[1]).reshape(len(ss), len(offs))
        k = np.argmax(prof, axis=1)
        kk = np.clip(k, 1, len(offs) - 2)
        rows = np.arange(len(ss))
        a, b, c = prof[rows, kk - 1], prof[rows, kk], prof[rows, kk + 1]
        den = a - 2 * b + c
        sub = np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0)
        ds.append(float(np.median(offs[k] + sub * 0.5)))
    if not ds:
        return [], 999.0
    return ds, float(np.mean(np.abs(ds)))


def sharpness(gray):
    """按面积归一的 Laplacian 方差（不同分辨率可横向比）。"""
    v = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    h, w = gray.shape[:2]
    return v * (1280.0 * 720.0) / float(h * w)


def grab(video_path, frames):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = {}
    for f in frames:
        if 0 <= f < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = cap.read()
            if ok and img is not None:
                out[int(f)] = img
    cap.release()
    return out, total


def pick_frames(video_path, n_target=16, n_scan=64):
    """抽候选帧 → 按清晰度挑 n_target 帧。返回 [(frame, sharp, img)]。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 4:
        cap.release()
        return []
    cand = np.unique(np.linspace(int(total * 0.03), int(total * 0.97), n_scan).astype(int))
    rows = []
    for f in cand:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if not ok or img is None:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rows.append((int(f), sharpness(g), img))
    cap.release()
    if not rows:
        return []
    sh = np.array([r[1] for r in rows])
    thr = np.percentile(sh, 25)          # 丢掉最糊的 25%
    good = [r for r in rows if r[1] >= thr]
    good_sorted = sorted(good, key=lambda r: -r[1])
    picked = {}
    # 1) 最清晰的 40%
    for r in good_sorted[:max(2, int(n_target * 0.4))]:
        picked[r[0]] = r
    # 2) 在剩下的好帧里均匀铺
    rest = [r for r in good if r[0] not in picked]
    rest.sort(key=lambda r: r[0])
    need = n_target - len(picked)
    if need > 0 and rest:
        idx = np.linspace(0, len(rest) - 1, need).astype(int)
        for i in idx:
            picked[rest[i][0]] = rest[i]
    return [picked[k] for k in sorted(picked)]


# ---------------------------------------------------------------- 主流程

def load_index():
    return json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))


def build_session(sk, n_target=16, write_img=True, diag=True):
    idx = load_index()
    v = idx.get(sk)
    if not v or not v.get("corners"):
        return None
    ref = v.get("ref_video_id")
    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
    row = con.execute("SELECT stored_path,n_frames,width,height FROM videos WHERE id=?", (ref,)).fetchone()
    con.close()
    if not row or not row[0] or not os.path.exists(row[0]):
        print("%-30s 视频不存在" % sk)
        return None
    path, nfr, W, H = row
    q = np.asarray(v["corners"], float)
    tw, th = (W or v["W"]), (H or v["H"])
    if (tw, th) != (v["W"], v["H"]):
        q = q * np.array([tw / v["W"], th / v["H"]])
    picks = pick_frames(path, n_target=n_target)
    if not picks:
        print("%-30s 抽帧失败" % sk)
        return None
    d = os.path.join(OUT, "data", G.dir_of(sk))
    os.makedirs(d, exist_ok=True)
    recs = []
    tiles = []
    for f, sh, img in picks:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ds, align = edge_align_score(g, q)
        recs.append(dict(frame=int(f), sharp=round(sh, 1), align=round(align, 2),
                         align_edges=[round(x, 2) for x in ds], size=[img.shape[1], img.shape[0]]))
        if write_img:
            G.imwrite_safe(os.path.join(d, "f%06d.jpg" % f), img, 95)
        if diag and len(tiles) < 12:
            vis = img.copy()
            cv2.polylines(vis, [q.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, "f%d sharp=%.0f align=%.2f" % (f, sh, align),
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            sc = 640.0 / vis.shape[1]
            tiles.append(cv2.resize(vis, (640, int(vis.shape[0] * sc))))
    json.dump(recs, open(os.path.join(d, "index.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    al = [r["align"] for r in recs]
    print("%-30s %3d 帧  清晰度 %6.0f..%6.0f  人标对齐 中位%.2f 最大%.2f px"
          % (sk, len(recs), min(r["sharp"] for r in recs), max(r["sharp"] for r in recs),
             float(np.median(al)), float(np.max(al))))
    if tiles:
        cols = 4
        th_ = max(t.shape[0] for t in tiles)
        rn = (len(tiles) + cols - 1) // cols
        sheet = np.full((rn * th_, cols * 640, 3), 30, np.uint8)
        for i, t in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * th_:r_ * th_ + t.shape[0], c_ * 640:(c_ + 1) * 640] = t
        G.imwrite_safe(os.path.join(OUT, "diag", "%s_frames.jpg" % G.dir_of(sk)), sheet, 92)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--build", action="store_true", help="建数据集（抽清晰帧）")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--groups", default="train,val")
    ap.add_argument("--no-img", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "diag"), exist_ok=True)

    idx = load_index()
    if a.session:
        todo = [a.session]
    else:
        gs = set(a.groups.split(","))
        todo = [k for k, v in idx.items() if v.get("corners") and v.get("group") in gs]
    for sk in sorted(todo):
        build_session(sk, n_target=a.n, write_img=not a.no_img)


if __name__ == "__main__":
    main()
