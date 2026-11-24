# -*- coding: utf-8 -*-
"""角点核对图：把「参考四角 / 精配准四角 / 可见边四角」画回 167 帧（给核对台看，AI 不看）。

颜色：绿细线=组员画的线；黄框=组员线交出的参考四角；红框=044 精配准；
蓝框=可见边反向项（f 自由）拟合。标题写两种角误差。
输出 /gemini/data-1/tbl50_human_all/corner_overlay/<frame_id>.jpg
"""
import json
import os

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human_all"
OUT = os.path.join(A, "corner_overlay")
os.makedirs(OUT, exist_ok=True)

GT = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
P1 = json.load(open(os.path.join(A, "pred_al40_ref.json"), encoding="utf-8"))["frames"]
AB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "ablate_visible.json"), encoding="utf-8"))["rows"]}

COL_REF = (0, 215, 255)     # 参考四角（黄）
COL_REFINE = (40, 40, 230)  # 精配准（红）
COL_VIS = (230, 130, 0)     # 可见边（蓝）


def draw(img, q, col, thick, dot=True):
    q = np.asarray(q, float).reshape(4, 2)
    cv2.polylines(img, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], True, col, thick, cv2.LINE_AA)
    if dot:
        for p in q:
            cv2.circle(img, tuple(np.round(p).astype(int)), thick + 2, col, -1, cv2.LINE_AA)


n = 0
for fid, r in LAB.items():
    if fid not in GT or fid not in P1:
        continue
    p = os.path.join(A, r["img"])
    im = cv2.imread(p)
    if im is None:
        continue
    H, W = im.shape[:2]
    sc = W / float(r.get("W", W))
    for seg in r["lines"]:
        s = np.asarray(seg, float).reshape(2, 2) * sc
        cv2.line(im, tuple(np.round(s[0]).astype(int)), tuple(np.round(s[1]).astype(int)),
                 (90, 200, 90), max(1, int(1.4 * sc)), cv2.LINE_AA)
    draw(im, np.asarray(GT[fid], float) * sc, COL_REF, max(2, int(2 * sc)), dot=False)
    draw(im, np.asarray(P1[fid], float).reshape(4, 2) * sc, COL_REFINE, max(2, int(2 * sc)))
    ab = AB.get(fid)
    if ab and ab.get("quad_vis7"):
        draw(im, np.asarray(ab["quad_vis7"], float) * sc, COL_VIS, max(2, int(2 * sc)))
    e1 = ab["refine"]["mean"] if ab and ab.get("refine") else None
    e2 = ab["vis7"]["mean"] if ab and ab.get("vis7") else None
    txt = "%s   角误差：精配准 %s%% / 可见边 %s%%" % (
        fid, ("%.1f" % e1) if e1 is not None else "-", ("%.1f" % e2) if e2 is not None else "-")
    cv2.rectangle(im, (0, 0), (int(len(txt) * 9.2 * sc) + 8, int(26 * sc)), (250, 250, 250), -1)
    cv2.putText(im, txt, (int(6 * sc), int(19 * sc)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * sc, (20, 20, 20), max(1, int(1.4 * sc)), cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, fid + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 82])
    n += 1
print("CORNER_OVERLAY_OK", n)
