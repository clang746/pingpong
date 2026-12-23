#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 3 步：把骨架画成统一样式（本机和服务器都能跑，纯 CPU）。

为什么统一：给看图模型的图，除了「骨架准不准」以外不能有别的差别，否则它会按
颜色、点的多少、摆放位置来选。所以：
  - 三个候选**同一套颜色**：左侧肢体一种颜色、右侧一种、中间白；
  - 只画三家共有的 17 个身体点（鼻、双眼、双耳、双肩、双肘、双腕、双髋、双膝、双踝），
    wholebody 的手指/脚/脸点一律不画；
  - 同一行的裁剪区域完全相同：以平台跟踪那个人的框为锚点外扩 12%（照任务-025）。

命令（本机给补判页出图，或服务器给路线 V 出图，都用这一个）：

    python analysis/judge34_render.py --csv <挑中的画面.csv> --out <目录> \
        --work025 E:\\pingpong_data\\_wb_025 --videos <视频根> [--frames 全部|--only f1,f2]

输出：<out>/<stem>__raw.jpg、__balanced.jpg、__performance.jpg、__wholebody.jpg、
      __arm_raw.jpg、__arm_<model>.jpg，以及 <out>/render_index.json（每帧的框、锚点、
      文件名、灰度均值、8×8 哈希，供帧对齐自检用）。
"""

import argparse
import csv
import hashlib
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from video_io import open_video   # noqa: E402

# 17 个共有身体点（Halpe26 编号）
P17 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
LEFT = {1, 3, 5, 7, 9, 11, 13, 15}
RIGHT = {2, 4, 6, 8, 10, 12, 14, 16}
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6), (0, 1), (0, 2),
         (1, 3), (2, 4)]
C_LEFT = (255, 170, 60)      # BGR：左 偏橙蓝
C_RIGHT = (60, 120, 255)     # BGR：右 偏蓝红
C_MID = (255, 255, 255)
THR = 0.3


def load_npz(path):
    d = np.load(path)
    return {"files": [str(x) for x in d["files"]],
            "k": d["kpts"].astype(np.float64), "s": d["scores"].astype(np.float64)}


def index_of(res):
    return {f: i for i, f in enumerate(res["files"])}


def draw17(img, kp, sc, color_scale=1.0):
    """按统一样式画 17 点（左右不同色、中间白）。"""
    k = kp * color_scale
    for a, b in BONES:
        if sc[a] >= THR and sc[b] >= THR:
            col = C_LEFT if b in LEFT else (C_RIGHT if b in RIGHT else C_MID)
            cv2.line(img, (int(k[a][0]), int(k[a][1])), (int(k[b][0]), int(k[b][1])),
                     col, 2, cv2.LINE_AA)
    for j in P17:
        if sc[j] < THR:
            continue
        col = C_LEFT if j in LEFT else (C_RIGHT if j in RIGHT else C_MID)
        if j in (0,):
            col = C_MID
        cv2.circle(img, (int(k[j][0]), int(k[j][1])), 3, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(img, (int(k[j][0]), int(k[j][1])), 2, col, -1, cv2.LINE_AA)
    return img


def read_frames(video_path, wanted):
    """顺序读到最大目标帧，返回 {frame: img}。不用跳帧读。"""
    cap = open_video(video_path)
    out = {}
    if not cap.isOpened():
        return out, (0, 0)
    mx = max(wanted)
    i = 0
    size = (int(cap.get(3)), int(cap.get(4)))
    while i <= mx:
        ok, fr = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = fr.copy()
            if size == (0, 0):
                size = (fr.shape[1], fr.shape[0])
        i += 1
    cap.release()
    return out, size


def hash8(gray):
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float64)
    med = float(np.median(small))
    bits = "".join("1" if v > med else "0" for v in small.flatten())
    return round(float(gray.mean()), 3), hashlib.md5(bits.encode()).hexdigest()[:16]


def crop_box(anchor_k, anchor_s, W, H, margin=0.12):
    ok = anchor_s > THR
    if ok.sum() < 4:
        return None
    P = anchor_k[ok]
    x0, y0 = P.min(axis=0); x1, y1 = P.max(axis=0)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1 = int(min(W, x1 + mx)); y1 = int(min(H, y1 + my))
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None
    return x0, y0, x1, y1


def torso_len(kp, sc):
    """两肩中点到两髋中点的距离（用 5/6/11/12 的可信点）。"""
    if min(sc[5], sc[6], sc[11], sc[12]) < THR:
        return None
    s = (kp[5] + kp[6]) / 2; h = (kp[11] + kp[12]) / 2
    return float(np.hypot(*(s - h)))


def synth_wrong(kp, sc, frac, rng):
    """复制一份骨架，把一只手腕或手肘挪开 frac 个躯干长（方向随机）。返回新的 kp。"""
    tl = torso_len(kp, sc)
    k2 = kp.copy()
    if tl is None:
        return k2
    cand = [j for j in (9, 10, 7, 8) if sc[j] >= THR]
    if not cand:
        cand = [9, 10]
    j = cand[rng.randrange(len(cand))]
    ang = rng.uniform(0, 2 * np.pi)
    k2[j] = k2[j] + np.array([np.cos(ang), np.sin(ang)]) * frac * tl
    return k2


def render_one(img, box, cands, anchor, file):
    """画一帧：raw + 三个候选 + 手臂放大 + 合成错题（wholebody 挪开 0.25/0.10 躯干长）。"""
    import random
    x0, y0, x1, y1 = box
    H = 420
    W = int((x1 - x0) * H / (y1 - y0))
    scale = H / float(max(1, y1 - y0))
    base = cv2.resize(img[y0:y1, x0:x1].copy(), (W, H))
    out = {"raw": base.copy()}
    off = np.array([x0, y0], float)

    def put(name, kp, sc, canvas=None, off2=None, sc2=None, scale2=1.0):
        c = (canvas if canvas is not None else base).copy()
        o = off if off2 is None else off2
        k = (kp - o) * scale2
        out[name] = draw17(c, k, sc)

    for name, res in cands.items():
        i = index_of(res).get(file)
        sc = res["s"][i][P17].copy() if i is not None else np.zeros(17)
        kp = res["k"][i][P17] if i is not None else np.full((17, 2), -1.0)
        if i is None:
            sc[:] = 0
        put(name, kp, sc)

    # ---- 合成错题：wholebody 复制一份，挪一只手腕/手肘
    wb = cands.get("wholebody")
    synth = {}
    if wb is not None:
        i = index_of(wb).get(file)
        if i is not None:
            kp = wb["k"][i][P17]; sc = wb["s"][i][P17]
            put("wholebody_orig", kp, sc)
            rng = random.Random((hash(file) & 0xffff) + 34)
            for frac, tag in ((0.25, "0.25"), (0.10, "0.10")):
                k2 = synth_wrong(kp, sc, frac, rng)
                synth[tag] = (k2, sc)
                put("wholebody_" + tag, k2, sc)

    # ---- 手臂放大：三家肩肘腕并集外扩
    pts = []
    for res in cands.values():
        i = index_of(res).get(file)
        if i is None:
            continue
        kp, sc = res["k"][i], res["s"][i]
        for j in (5, 6, 7, 8, 9, 10):
            if sc[j] >= THR:
                pts.append(kp[j])
    if len(pts) >= 3:
        P = np.array(pts)
        ax0, ay0 = P.min(axis=0); ax1, ay1 = P.max(axis=0)
        pad = 0.18 * max(ax1 - ax0, ay1 - ay0, 20)
        ax0, ay0, ax1, ay1 = ax0 - pad, ay0 - pad, ax1 + pad, ay1 + pad
        w = ax1 - ax0; h = ay1 - ay0; side = max(w, h)
        cx, cy = (ax0 + ax1) / 2, (ay0 + ay1) / 2
        ax0, ay0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        ax1, ay1 = int(min(img.shape[1], cx + side / 2)), int(min(img.shape[0], cy + side / 2))
        if ax1 - ax0 > 10 and ay1 - ay0 > 10:
            arm_raw = cv2.resize(img[ay0:ay1, ax0:ax1], (448, 448))
            out["arm_raw"] = arm_raw
            sx = 448.0 / max(1, ax1 - ax0); sy = 448.0 / max(1, ay1 - ay0)
            o2 = np.array([ax0, ay0], float)
            for name, res in cands.items():
                i = index_of(res).get(file)
                c = arm_raw.copy()
                if i is not None:
                    kp = res["k"][i][P17]; sc = res["s"][i][P17]
                    kk = (kp - o2) * np.array([sx, sy])
                    c = draw17(c, kk, sc)
                out["arm_" + name] = c
            for tag, (k2, sc) in synth.items():
                c = arm_raw.copy()
                kk = (k2 - o2) * np.array([sx, sy])
                out["arm_wholebody_" + tag] = draw17(c, kk, sc)
                c2 = arm_raw.copy()
                kk0 = (wb["k"][index_of(wb)[file]][P17] - o2) * np.array([sx, sy]) if wb is not None and file in index_of(wb) else kk
                out["arm_wholebody_orig"] = draw17(c2, kk0, sc)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean, h16 = hash8(gray)
    return out, {"file": file, "box": [int(v) for v in box],
                 "size": [int(img.shape[1]), int(img.shape[0])],
                 "gray_mean": mean, "hash8": h16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=r"E:/pingpong_data/_wb_025/挑中的画面.csv")
    ap.add_argument("--work025", default=r"E:/pingpong_data/_wb_025")
    ap.add_argument("--out", required=True)
    ap.add_argument("--videos", default="/gemini/data-1/videos")
    ap.add_argument("--video-map", default="", help="JSON: video_id -> 视频路径（本机用真库查）")
    ap.add_argument("--only", default="", help="只画这些 stem（逗号分隔）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8-sig")))
    st = {r["file"] if "file" in r else None for r in rows}
    only = set(x.strip() for x in args.only.split(",") if x.strip())

    cands = {
        "balanced": load_npz(os.path.join(args.work025, "res_platform", "balanced.npz")),
        "performance": load_npz(os.path.join(args.work025, "res_local", "performance.npz")),
        "wholebody": load_npz(os.path.join(args.work025, "res_local", "wholebody.npz")),
    }
    anchor = load_npz(os.path.join(args.work025, "anchor.npz"))
    aidx = index_of(anchor)

    # 按视频分组，顺序读一次
    byvid = {}
    for r in rows:
        byvid.setdefault(str(r["video_id"]), []).append(r)

    index = []
    n = 0
    vmap = {}
    if args.video_map and os.path.isfile(args.video_map):
        vmap = json.load(open(args.video_map, encoding="utf-8"))
    for vid, rs in sorted(byvid.items()):
        vp = vmap.get(str(vid)) or os.path.join(args.videos, "v%s.mp4" % vid)
        if not os.path.isfile(vp):
            print("跳过 v%s：没有视频 %s" % (vid, vp)); continue
        want = set(int(r["frame"]) for r in rs)
        frames, size = read_frames(vp, want)
        for r in rs:
            f = int(r["frame"])
            stem = "v%s_f%06d" % (vid, f)
            if only and stem not in only:
                continue
            img = frames.get(f)
            if img is None:
                print("跳过 %s：读不到帧" % stem); continue
            # 锚点用文件名匹配（三份 npz 顺序不同！）
            fn = "%s_%06d.jpg" % (vid, f)
            ai = aidx.get(fn)
            if ai is None:
                # 025 的 files 是 <vid>_<frame>.jpg 形式
                cand = [x for x in anchor["files"] if x.startswith("%s_%06d" % (vid, f))]
                ai = anchor["files"].index(cand[0]) if cand else None
            if ai is None:
                print("跳过 %s：anchor 里没有" % stem); continue
            box = crop_box(anchor["k"][ai], anchor["s"][ai], img.shape[1], img.shape[0])
            if box is None:
                print("跳过 %s：锚点有效点不足" % stem); continue
            imgs, meta = render_one(img, box, cands, anchor, anchor["files"][ai])
            meta.update({"stem": stem, "category": r["category"], "video_id": vid, "frame": f})
            for key, im in imgs.items():
                p = os.path.join(args.out, "%s__%s.jpg" % (stem, key))
                cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 92])[1].tofile(p)
            index.append(meta)
            n += 1
            if n % 10 == 0:
                print("已画 %d 帧" % n, flush=True)
    with open(os.path.join(args.out, "render_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print("画完 %d 帧，写出 %s" % (n, os.path.join(args.out, "render_index.json")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
