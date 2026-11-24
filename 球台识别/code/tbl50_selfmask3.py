# -*- coding: utf-8 -*-
"""任务-050 第四轮修正版 v3：可见区域自标注（抗曝光漂移 + 抗抖动）。

v2 失败原因：lessons-023/matches-001/002 有曝光漂移（全图 diff p50 10–22）和轻微抖动，
固定阈值 28 把整块台面判成遮挡。v3：
1. 逐帧亮度归一化（按台面多边形内中位亮度对齐到中值帧）；
2. 480×270 灰度上做 ECC 欧氏配准，把帧对齐到中值帧再求差；
3. 阈值取「相对」的：max(45, 5×本场 diff 中位)，只保留面积 ≥ 台面 2% 的连通块（球员/手臂），
   外扩 7 px；扣不掉的保持原掩膜（宁多勿少，避免像 v2 那样把台面扣光）。
"""
import glob
import json
import os

import cv2
import numpy as np

SRC = "/gemini/data-1/tbl50_self/set"
DST = "/gemini/data-1/tbl50_self/set3"


def ecc_align(ref_g, mov, mov_color):
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        _, warp = cv2.findTransformECC(ref_g, cv2.cvtColor(mov, cv2.COLOR_BGR2GRAY),
                                       warp, cv2.MOTION_EUCLIDEAN, crit, None, 3)
        return cv2.warpAffine(mov, warp, (mov.shape[1], mov.shape[0]),
                              flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        return mov


def main():
    os.makedirs(os.path.join(DST, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(DST, "masks"), exist_ok=True)
    by = {}
    for p in sorted(glob.glob(os.path.join(SRC, "imgs", "*.jpg"))):
        sk = os.path.basename(p).rsplit("_", 1)[0]
        by.setdefault(sk, []).append(p)
    total = 0
    for sk, paths in sorted(by.items()):
        arr = [cv2.imread(p) for p in paths]
        mk0 = cv2.imread(os.path.join(SRC, "masks",
                                      os.path.basename(paths[0])[:-4] + ".png"),
                         cv2.IMREAD_GRAYSCALE)
        poly = (mk0 > 127)
        if poly.sum() < 500:
            continue
        med = np.median(np.stack([a for a in arr if a is not None]).astype(np.float32), 0)
        med_g = cv2.resize(((med.max(2) - med.min(2)) * 0 + med.mean(2)).astype(np.uint8),
                           None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        ys, xs = np.where(poly)
        # 以台面内中位亮度对齐曝光
        med_lum = float(np.median(med[ys, xs].mean(1)))
        kept, vis_fracs = 0, []
        for p, im in zip(paths, arr):
            if im is None:
                continue
            lum = float(np.median(im[ys, xs].mean(1)))
            im = np.clip(im.astype(np.float32) * (med_lum / max(lum, 1.0)), 0, 255).astype(np.uint8)
            im_al = ecc_align(med_g, im, im)
            diff = np.abs(im_al.astype(np.float32) - med).max(2)
            d_in = diff[poly]
            thr = max(45.0, 5.0 * float(np.median(d_in)))
            occ = (diff > thr).astype(np.uint8)
            occ = cv2.morphologyEx(occ, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            n, lab, stats_, _ = cv2.connectedComponentsWithStats(occ, 8)
            keep = np.zeros_like(occ)
            for i in range(1, n):
                if stats_[i, cv2.CC_STAT_AREA] >= 0.02 * poly.sum():
                    keep[lab == i] = 1
            keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            mk = cv2.imread(os.path.join(SRC, "masks", os.path.basename(p)[:-4] + ".png"), 0)
            if mk is None:
                continue
            vis = ((mk > 127) & (keep == 0)).astype(np.uint8) * 255
            base = os.path.basename(p)[:-4]
            cv2.imwrite(os.path.join(DST, "imgs", base + ".jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(os.path.join(DST, "masks", base + ".png"), vis)
            vis_fracs.append(float((vis > 127).sum()) / max(float((mk > 127).sum()), 1))
            kept += 1
            total += 1
        print("%-28s %d 帧，可见比例 均值 %.2f 最小 %.2f"
              % (sk, kept, float(np.mean(vis_fracs)), float(np.min(vis_fracs))), flush=True)
    json.dump(dict(n=total, weight=1.0, repeat=40,
                   note="我们场馆自标注 v3（曝光归一+ECC 配准+相对阈值+大块遮挡）"),
              open(os.path.join(DST, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print("SELFMASK3_OK %d 张 → %s" % (total, DST))


if __name__ == "__main__":
    main()
