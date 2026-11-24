# -*- coding: utf-8 -*-
"""任务-050 第十轮：把「组员的线（绿）」和「解出的四角（红）」画在一起，出拼图自检。

纯 numpy/cv2，不需要 GPU。用法：
  /gemini/code/envs/tbl36/bin/python tbl50_gtvis.py --n 12
"""
import argparse
import json
import os

import cv2
import numpy as np

HUMAN = "/gemini/data-1/tbl50_human/labels.json"
GT = "/gemini/data-1/tbl50_human/gt_quad.json"
OUT = "/gemini/data-1/tbl50_human/vis"
CW, CH = 400, 225


def cell(img_path, lines, quad, label):
    im = cv2.imread(img_path)
    im = cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA)
    s = CW / float(im.shape[1]) if False else CW / 960.0
    for seg in lines:
        p1 = tuple(np.round(np.asarray(seg[0]) * s).astype(int))
        p2 = tuple(np.round(np.asarray(seg[1]) * s).astype(int))
        cv2.line(im, p1, p2, (80, 230, 80), 2, cv2.LINE_AA)
    if quad is not None:
        q = np.round(np.asarray(quad, float) * s).astype(np.int32)
        cv2.polylines(im, [q], True, (40, 40, 240), 2, cv2.LINE_AA)
        for p in q:
            cv2.circle(im, tuple(p), 3, (40, 40, 240), -1, cv2.LINE_AA)
    out = np.zeros((CH + 16, CW, 3), np.uint8)
    out[:CH] = im
    cv2.putText(out, label, (4, CH + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1,
                cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = json.load(open(HUMAN, encoding="utf-8"))
    gt = json.load(open(GT, encoding="utf-8"))
    base = os.path.dirname(HUMAN)
    ids = list(rows[::max(1, len(rows) // a.n)])[:a.n]
    cells = [cell(os.path.join(base, r["img"]), r["lines"], gt.get(r["frame_id"]),
                  "%s %s" % (r["frame_id"], r["session_key"][:16])) for r in ids]
    per = 4
    rows_img = [np.hstack(cells[i:i + per]) for i in range(0, len(cells), per)]
    sheet = np.vstack(rows_img)
    p = os.path.join(OUT, "gt_check.jpg")
    cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("拼图 → %s" % p)


if __name__ == "__main__":
    main()
