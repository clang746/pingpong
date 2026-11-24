# -*- coding: utf-8 -*-
"""任务-050 第十七轮补丁：把新增的 4 线帧图补进 YOLO 训练池。

为什么
------
`/tmp/tbl50_cv/pool/images/ours_*.jpg` 只有 101 张（11-18 的老真值）。
现在真值涨到 167 帧 4 线（新增 66 帧，来自 36 个新场次），这些图没进池子，
所以「按 N 个场次训练」的曲线即使修好筛场次的 bug，也只能用到 101 帧。

做法
----
从 `/gemini/data-1/tbl50_human_all/frames/{fid}.jpg` 拷图，标签用它自己的
gt_quad_all 四角归一化成 YOLO seg 多边形（`0 x1 y1 x2 y2 x3 y3 x4 y4`）。

用法（CPU，服务器，可反复跑）：
  /gemini/code/envs/zs10/bin/python tbl50_pool_add.py
"""
import json
import os
import shutil

A = "/gemini/data-1/tbl50_human_all"
POOL = "/tmp/tbl50_cv/pool"


def main():
    labels = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels.json"), encoding="utf-8"))}
    quads = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    n_new = n_have = n_miss = 0
    for fid, r in sorted(labels.items()):
        if len(r.get("lines", [])) < 4 or fid not in quads:
            continue
        dst_img = os.path.join(POOL, "images", "ours_%s.jpg" % fid)
        dst_lab = os.path.join(POOL, "labels", "ours_%s.txt" % fid)
        if os.path.exists(dst_img) and os.path.exists(dst_lab):
            n_have += 1
            continue
        src = os.path.join(A, "frames", fid + ".jpg")
        if not os.path.exists(src):
            n_miss += 1
            continue
        W, H = float(r["W"]), float(r["H"])
        q = quads[fid]
        pts = [(float(x) / W, float(y) / H) for x, y in q]
        line = "0 " + " ".join("%.5f" % v for p in pts for v in p)
        shutil.copyfile(src, dst_img)
        open(dst_lab, "w").write(line)
        n_new += 1
    # 删缓存，否则 ultralytics 用旧的（找不到新图）
    for c in ("labels.cache", "images.cache", "train.cache", "val.cache"):
        for d in ("labels", "images"):
            p = os.path.join(POOL, d, c)
            if os.path.exists(p):
                os.remove(p)
    print("补图：新增 %d、已有 %d、缺图 %d" % (n_new, n_have, n_miss))
    print("pool 现有图 %d 张" % len(os.listdir(os.path.join(POOL, "images"))))


if __name__ == "__main__":
    main()
