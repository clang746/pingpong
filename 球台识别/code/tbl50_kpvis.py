# -*- coding: utf-8 -*-
"""任务-050 第九轮：把「预测四角（红）」和「044 位姿（绿）」画在同一帧上，出拼图。

为什么必须画出来
----------------
数字（占台面宽 %）只能说明差多少，说不清是「差一点」还是「框到别的东西上」。
用户之前的判断是「可以说是乱标的，那框和球台都没什么关系」——这一版要能一眼看出
框到底压没压在台面上，所以每场 4 帧、两色叠加、角落打上误差百分比。

用法（服务器）：
  /gemini/code/envs/tbl36/bin/python tbl50_kpvis.py --pred /gemini/data-1/tbl50_kp/quads_kp6.json --tag kp6
"""
import argparse
import json
import os

import cv2
import numpy as np

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
FINAL = "/gemini/data-1/tbl50_track/final.json"
OUT = "/gemini/data-1/tbl50_kp"
CW, CH = 420, 236
BAR = 18


def draw(fr, quad_vid, color, thick=2):
    im = cv2.resize(fr, (CW, CH), interpolation=cv2.INTER_AREA)
    s = CW / float(fr.shape[1])
    q = np.round(np.asarray(quad_vid, float) * s).astype(np.int32)
    cv2.polylines(im, [q], True, color, thick, cv2.LINE_AA)
    for pt in q:
        cv2.circle(im, tuple(pt), 3, color, -1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="/gemini/data-1/tbl50_kp/quads_kp6.json")
    ap.add_argument("--tag", default="kp6")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    outdir = a.outdir or os.path.join(OUT, "vis_" + a.tag)
    os.makedirs(outdir, exist_ok=True)
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = {r["sk"]: r for r in json.load(open(FINAL, encoding="utf-8"))}
    preds = {p["sk"]: p for p in json.load(open(a.pred, encoding="utf-8"))}
    ev = {}
    evp = os.path.join(OUT, "kpeval_%s.json" % a.tag)
    if os.path.exists(evp):
        ev = {r["sk"]: r for r in json.load(open(evp, encoding="utf-8"))}
    tiles = []
    for sk, p in preds.items():
        r = rows.get(sk)
        if not r or not p.get("ok"):
            continue
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx.get(sk, {}).get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        lab = np.asarray(r["timeline"][0]["quad"], float)
        pr = np.asarray(p["quad"], float) * (r.get("video_w") or 960) / 960.0
        cells = []
        for t in np.linspace(int(n * 0.1), int(n * 0.9), a.frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                continue
            im = draw(fr, lab, (80, 230, 80), 2)
            im = draw(fr, pr, (40, 40, 240), 2)
            im2 = np.zeros((CH, CW, 3), np.uint8)
            im2[:] = im
            cells.append(im2)
        cap.release()
        if not cells:
            continue
        row = np.hstack(cells)
        e = ev.get(sk, {})
        txt = "%s  %.1f%%  (%s)" % (sk[:22], e.get("pct", -1), e.get("perm_tag", "?"))
        tile = np.zeros((CH + BAR, row.shape[1], 3), np.uint8)
        tile[:CH] = row
        cv2.putText(tile, txt, (6, CH + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (240, 240, 240), 1, cv2.LINE_AA)
        tiles.append(tile)
        cv2.imwrite(os.path.join(outdir, "%s.jpg" % sk.replace("__", "-")), tile)
    if not tiles:
        print("没有可画的场次")
        return
    W = max(t.shape[1] for t in tiles)
    tiles = [t if t.shape[1] == W else np.hstack([t, np.zeros((t.shape[0], W - t.shape[1], 3), np.uint8)])
             for t in tiles]
    H = max(t.shape[0] for t in tiles)
    tiles = [t if t.shape[0] == H else np.vstack([t, np.zeros((H - t.shape[0], t.shape[1], 3), np.uint8)])
             for t in tiles]
    per = 10
    for i in range(0, len(tiles), per):
        sheet = np.vstack(tiles[i:i + per])
        p = os.path.join(outdir, "拼板_%d.jpg" % (i // per + 1))
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("拼板 → %s（%d 场）" % (p, len(tiles[i:i + per])))
    print("KPVIS_OK → %s" % outdir)


if __name__ == "__main__":
    main()
