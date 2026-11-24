# -*- coding: utf-8 -*-
"""任务-050 核对页叠加图：把「最终采用的主台四角」画回 167 帧，给用户核对。

AI 不看画面（硬规矩），只生成、不查看；页面上是用户看的。

画什么
------
- 绿细线：组员在 /edge 画的球台线（考卷）
- 彩框：主模型（curve40，--select area --lock-instance + 精配准）的四角
  绿 = 误差 ≤3% 台长、橙 = 3–5%、红 = >5%（红框要重点看）
- 红点：四个角；顶部文字：帧号、误差%、是否 N=40 留出（held=模型没训过）

输入  A/pred_al40_ref.json（精配准后）、A/labels_ext.json、A/eval_al40_ref.json
输出  /gemini/data-1/tbl50_human_all/page_overlay/*.jpg
"""
import json
import os

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human_all"
OUT = os.path.join(A, "page_overlay")
os.makedirs(OUT, exist_ok=True)


def col_of(e):
    return (60, 200, 60) if e <= 3 else ((40, 170, 250) if e <= 5 else (60, 60, 230))


def main():
    labels = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    pred = json.load(open(os.path.join(A, "pred_al40_ref.json"), encoding="utf-8"))
    frames = pred.get("frames", {})
    errs = {}
    try:
        for r in json.load(open(os.path.join(A, "eval_al40_ref.json"), encoding="utf-8")):
            errs[r["frame_id"]] = float(r["pct"])
    except Exception:
        pass
    held = set()
    try:
        held = {r["frame_id"] for r in json.load(open("/gemini/data-1/tbl50_cv/eval_curve2_40.json", encoding="utf-8"))}
    except Exception:
        pass

    n = 0
    for fid, r in sorted(labels.items()):
        q = frames.get(fid)
        if q is None:
            continue
        im = cv2.imread(os.path.join(A, "frames", fid + ".jpg"))
        if im is None:
            continue
        H, W = im.shape[:2]
        sc = W / 960.0
        qq = np.asarray(q, float).reshape(-1, 2) * sc
        # 组员的线（考卷）
        for seg in r.get("lines", []):
            p = np.asarray(seg, float).reshape(2, 2) * (W / float(r.get("W", 960)))
            cv2.line(im, tuple(np.int32(p[0])), tuple(np.int32(p[1])), (90, 200, 90), max(1, int(1.6 * sc)))
        e = errs.get(fid)
        c = col_of(e if e is not None else 99)
        cv2.polylines(im, [np.int32(qq).reshape(-1, 1, 2)], True, c, max(2, int(2.6 * sc)))
        for p in qq:
            cv2.circle(im, tuple(np.int32(p)), max(3, int(4 * sc)), (40, 40, 230), -1)
        txt = "%s  err %s  %s" % (fid, ("%.2f%%" % e) if e is not None else "n/a",
                                  "HELD-OUT（模型没训过）" if fid in held else "in-sample")
        cv2.rectangle(im, (0, 0), (int(11 * sc * len(txt) / 2.2), int(26 * sc)), (250, 250, 250), -1)
        cv2.putText(im, txt, (int(6 * sc), int(19 * sc)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62 * sc, (20, 20, 20), max(1, int(1.5 * sc)), cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUT, fid + ".jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 82])
        n += 1
    print("OVERLAY_OK %d 张 -> %s" % (n, OUT))


if __name__ == "__main__":
    main()
