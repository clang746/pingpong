# -*- coding: utf-8 -*-
"""任务-050 第四轮修正版：把「完整台面」自标注改成「可见台面」（和推理目标一致）。

第四轮失败的原因：位姿投影出来的是完整台面（含被球员挡住的区域），而模型平时学的是
可见区域，40 倍重复把偏差放大 → 0/20。

做法：同一场次 40 帧做**时间中值**当背景（球员在动，台面不动），逐帧与中值比较，
差得多的像素就是遮挡（球员/手臂/球拍）→ 从投影掩膜里扣掉，再轻微外扩 3 px 吃掉边缘光晕。
这样标签 = 「这一刻真正能看见的台面」，和 SAM2 给模型的监督同一种形态。

只读我们自己的视频帧（已在服务器 /gemini/data-1/tbl50_self/set/），产出 set2/。
用法（服务器，CPU 即可）：
  /gemini/code/envs/tbl36/bin/python tbl50_selfmask2.py
"""
import glob
import json
import os

import cv2
import numpy as np

SRC = "/gemini/data-1/tbl50_self/set"
DST = "/gemini/data-1/tbl50_self/set2"


def main():
    os.makedirs(os.path.join(DST, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(DST, "masks"), exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(SRC, "imgs", "*.jpg")))
    by_sess = {}
    for p in imgs:
        sk = os.path.basename(p).rsplit("_", 1)[0]     # 场次名（帧号是最后一段）
        by_sess.setdefault(sk, []).append(p)
    total, stats = 0, []
    for sk, paths in sorted(by_sess.items()):
        arr = []
        for p in paths:
            im = cv2.imread(p)
            if im is not None:
                arr.append(im)
        if len(arr) < 5:
            print("%-28s 帧太少，跳过" % sk)
            continue
        med = np.median(np.stack(arr).astype(np.float32), 0)
        vis_fracs = []
        for p, im in zip(paths, arr):
            mp = os.path.join(SRC, "masks", os.path.basename(p)[:-4] + ".png")
            mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if mk is None:
                continue
            diff = np.abs(im.astype(np.float32) - med).max(axis=2)
            occ = (diff > 28).astype(np.uint8)
            occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            occ = cv2.dilate(occ, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            vis = ((mk > 127) & (occ == 0)).astype(np.uint8) * 255
            base = os.path.basename(p)[:-4]
            cv2.imwrite(os.path.join(DST, "imgs", base + ".jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(os.path.join(DST, "masks", base + ".png"), vis)
            vis_fracs.append(float((vis > 127).sum()) / max(float((mk > 127).sum()), 1))
            total += 1
        stats.append((sk, float(np.mean(vis_fracs)), float(np.min(vis_fracs))))
        print("%-28s %d 帧，可见比例 均值 %.2f 最小 %.2f"
              % (sk, len(vis_fracs), stats[-1][1], stats[-1][2]), flush=True)
    json.dump(dict(n=total, weight=1.0, repeat=40, note="我们场馆自标注·可见区域版（时间中值抠遮挡）",
                   sessions=[s[0] for s in stats]),
              open(os.path.join(DST, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print("SELFMASK2_OK %d 张 → %s" % (total, DST))


if __name__ == "__main__":
    main()
