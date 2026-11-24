# -*- coding: utf-8 -*-
"""任务-050 第十轮：把「组员的线（绿）」和「预测四角（红）」画在一起，出拼图。

用法（CPU）：
  /gemini/code/envs/tbl36/bin/python tbl50_vis_pred.py \
      --pred /gemini/data-1/tbl50_human/pred_seg.json --tag seg --n 12
"""
import argparse
import json
import os

import cv2
import numpy as np

HUMAN = "/gemini/data-1/tbl50_human/labels.json"
EVAL = "/gemini/data-1/tbl50_human"
CW, CH = 420, 236


def cell(img_path, lines, quad, label, ok):
    im = cv2.imread(img_path)
    if im is None:
        return None
    im = cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA)
    s = CW / 960.0
    for seg in lines:
        p1 = tuple(np.round(np.asarray(seg[0]) * s).astype(int))
        p2 = tuple(np.round(np.asarray(seg[1]) * s).astype(int))
        cv2.line(im, p1, p2, (90, 235, 90), 2, cv2.LINE_AA)
    if quad is not None:
        q = np.round(np.asarray(quad, float) * s).astype(np.int32)
        cv2.polylines(im, [q], True, (40, 40, 245), 2, cv2.LINE_AA)
    out = np.zeros((CH + 18, CW, 3), np.uint8)
    out[:CH] = im
    cv2.putText(out, label, (5, CH + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                (90, 235, 90) if ok else (90, 90, 245), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="/gemini/data-1/tbl50_human/pred_seg.json")
    ap.add_argument("--tag", default="seg")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--outdir", default="/gemini/data-1/tbl50_human/vis")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    lab = json.load(open(HUMAN, encoding="utf-8"))
    base = os.path.dirname(HUMAN)
    P = json.load(open(a.pred, encoding="utf-8"))
    frames = P["frames"] if isinstance(P, dict) and "frames" in P else P
    evp = os.path.join(EVAL, "eval_%s.json" % a.tag)
    ev = {r["frame_id"]: r["pct"] for r in json.load(open(evp, encoding="utf-8"))} \
        if os.path.exists(evp) else {}
    # 一半最好的、一半最差的，最能说明问题
    have = [(f, ev.get(f, -1)) for f in frames]
    have.sort(key=lambda x: x[1])
    k = max(1, a.n // 2)
    pick = have[:k] + have[-k:]
    cells = []
    for fid, pct in pick:
        r = next(x for x in lab if x["frame_id"] == fid)
        ok = pct >= 0 and pct <= 5
        c = cell(os.path.join(base, r["img"]), r["lines"], frames[fid],
                 "%s %s  %.1f%%" % (fid, r["session_key"][:14], pct), ok)
        if c is not None:
            cells.append(c)
    for i in range(0, len(cells), 4):
        sheet = np.hstack(cells[i:i + 4])
        p = os.path.join(a.outdir, "pred_%s_%d.jpg" % (a.tag, i // 4 + 1))
        cv2.imwrite(p, sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("拼板 → %s" % p)


if __name__ == "__main__":
    main()
