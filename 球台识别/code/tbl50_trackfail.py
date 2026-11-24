# -*- coding: utf-8 -*-
"""任务-050 第十三轮：查「视频级把好帧弄坏」的失败模式。

同一张图叠三样东西：组员的线（绿）、单帧 960+精配准（蓝）、视频级（红）。
看红框是「漂了一点」还是「换成了另一张台子」——这决定该怎么修。

用法（CPU，用 101 帧里已经存好的图片，不读视频）：
  python tbl50_trackfail.py --frames v0018_f0000260,v0014_f0000077
"""
import argparse
import json
import os

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
CW, CH = 900, 506


def draw(img, lines, q, color, thick=2):
    s = CW / 960.0
    for seg in lines:
        p1 = tuple(np.round(np.asarray(seg[0]) * s).astype(int))
        p2 = tuple(np.round(np.asarray(seg[1]) * s).astype(int))
        cv2.line(img, p1, p2, (90, 235, 90), 2, cv2.LINE_AA)
    if q is not None:
        qq = np.round(np.asarray(q, float) * s).astype(np.int32)
        cv2.polylines(img, [qq], True, color, thick, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="逗号分隔的 frame_id")
    ap.add_argument("--base", default=os.path.join(D, "pred_seg960_ref.json"))
    ap.add_argument("--new", default=os.path.join(D, "pred_track_all.json"))
    ap.add_argument("--outdir", default=os.path.join(D, "vis"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    lab = {r["frame_id"]: r for r in json.load(open(os.path.join(D, "labels.json"), encoding="utf-8"))}
    B = json.load(open(a.base, encoding="utf-8"))["frames"]
    N = json.load(open(a.new, encoding="utf-8"))["frames"]
    cells = []
    for fid in [x.strip() for x in a.frames.split(",") if x.strip()]:
        r = lab.get(fid)
        if not r:
            print("没有 %s" % fid)
            continue
        im = cv2.imread(os.path.join(D, r["img"]))
        if im is None:
            print("图读不到 %s" % r["img"])
            continue
        im = cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA)
        if fid in B:
            draw(im, r["lines"], B[fid], (255, 130, 40))          # 蓝＝单帧
        q = N.get(fid)
        if q is not None:
            draw(im, [], q, (40, 40, 245))                        # 红＝视频级
        out = np.zeros((CH + 18, CW, 3), np.uint8)
        out[:CH] = im
        cv2.putText(out, "%s  green=human blue=single red=vtrack" % fid, (4, CH + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)
        cells.append(out)
    for i in range(0, len(cells), 2):
        sheet = np.hstack(cells[i:i + 2])
        p = os.path.join(a.outdir, "trackfail_%d.jpg" % (i // 2 + 1))
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("拼板 → %s" % p)


if __name__ == "__main__":
    main()
