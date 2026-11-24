# -*- coding: utf-8 -*-
"""⚠ 已弃用（保留当教训）：给 20 个场次预建「固定 SAM2 参考掩膜」当 IoU 尺子的三种选法
（单一 box prompt、凸形最大块、medoid 共识）全部不可靠——SAM2 在我们场次上的掩膜本身就
时大时小（联调测试出现过 0.004–0.172 的面积占比），谁当尺子谁偏，044 基线的目视合格场次
也压到 0.5–0.8。最终评分改用 `tbl50_eval.py` 的对称验证（每个方法自己的四角去 prompt
SAM2，box/box_up 取 IoU 大者），这三种尺子的数字在结果文件里只作过程记录。

跑法（本机，GPU 锁）：
  KMP_DUPLICATE_LIB_OK=TRUE python analysis/tbl50_refmask.py
输出：<DATA_ROOT>/_wb_050/refmasks/<场次目录名>.png + refmasks.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = r"E:/乒乓球动作识别"
for p in (MAIN + "/analysis", MAIN + "/backend", os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import gpu_lock  # noqa: E402
import tbl44_geom as G        # noqa: E402
import tbl44_index as IDX     # noqa: E402
import tbl44_maskline as ML   # noqa: E402
import tbl44_sam as S         # noqa: E402
from tbl44_posegrid import load_grays  # noqa: E402

OUT44 = DATA_ROOT + "/_wb_044"
OUT50 = DATA_ROOT + "/_wb_050"


def clean_mask(mk, keep_ratio=0.15):
    """路线 J 的掩膜清洗：保留 ≥ 最大块 15% 的所有连通块（球网会切开台面，不能只留最大块）。"""
    n, lab = cv2.connectedComponents(mk, connectivity=8)
    if n <= 2:
        return mk
    areas = [(int((lab == i).sum()), i) for i in range(1, n)]
    areas.sort(reverse=True)
    keep = [i for a, i in areas if a >= keep_ratio * areas[0][0]]
    out = np.isin(lab, keep).astype(np.uint8)
    return out


def quadness(mk):
    """凸四边形贴合度：面积 / 最小外接矩形面积。台面顶面是凸四边形，这个值应该高。"""
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    a = cv2.contourArea(c)
    if a <= 0:
        return 0.0
    rect = cv2.minAreaRect(c)
    ra = rect[1][0] * rect[1][1]
    return a / ra if ra > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", nargs="*", default=None)
    a = ap.parse_args()
    idx = json.load(open(os.path.join(OUT44, "tbl44_index.json"), encoding="utf-8"))
    bb = {r["sk"]: r for r in json.load(open(os.path.join(OUT44, "diag", "bbox.json"),
                                            encoding="utf-8")) if r.get("ok")}
    qw = {r["sk"]: r for r in json.load(open(os.path.join(OUT44, "diag", "qwen_sam.json"),
                                             encoding="utf-8")) if r.get("ok")}
    sks = a.session or sorted(k for k, v in idx.items() if v.get("corners"))
    od = os.path.join(OUT50, "refmasks")
    os.makedirs(od, exist_ok=True)
    old = {}
    pj = os.path.join(od, "refmasks.json")
    if os.path.exists(pj):
        old = json.load(open(pj, encoding="utf-8"))
    from ultralytics import SAM
    with gpu_lock.hold("tbl50_refmask"):
        m = SAM(os.path.join(OUT44, "weights", "sam2.1_b.pt"))
        for sk in sks:
            gs = load_grays(sk, 5)
            if not gs:
                print("%-26s 无帧" % sk)
                continue
            H, W = gs[0].shape
            bgr = cv2.cvtColor(gs[0], cv2.COLOR_GRAY2BGR)
            # 两个独立的框来源：COCO 检测器（路线 I 用）和千问语义框（路线 J 用）。
            # 任一来源在小台面/遮挡场次都可能偏，取「全部 prompt 的掩膜里最大的一块凸形板」。
            boxes = []
            if sk in bb:
                s = W / bb[sk]["W"]
                boxes.append(([x * s for x in bb[sk]["bbox"]], "coco"))
            if sk in qw:
                r = qw[sk]
                s2 = np.array([W / r["W"], H / r["H"]])
                b0 = [r["box"][0] * s2[0], r["box"][1] * s2[1],
                      r["box"][2] * s2[0], r["box"][3] * s2[1]]
                boxes.append((b0, "qwen"))
                # 千问框只含台面，加一个上 62% 变体防腿
                boxes.append(([b0[0], b0[1], b0[2], b0[1] + 0.62 * (b0[3] - b0[1])], "qwen_up"))
            cands = []
            for b, src in boxes:
                for mk, tag in S.masks_from_sam(m, bgr, b):
                    mk = clean_mask(mk)
                    qd = quadness(mk)
                    if qd >= 0.55 and mk.sum() >= 0.002 * H * W:
                        cands.append((mk, "%s/%s" % (src, tag)))
            if not cands:
                print("%-26s 没有合格的参考掩膜" % sk)
                continue
            # medoid：和其他候选平均 IoU 最高的那个当选。单一来源在小台面/遮挡场次会跑偏，
            # 而两个独立来源（COCO 框、千问框）都对的候选会互相投票；取最大会系统性偏大
            #（联调测试实测 94k px，比目视核过的四角大一圈）。
            if len(cands) == 1:
                pick, tag = cands[0][0], cands[0][1]
                best_v = 1.0
            else:
                arr = [c[0].astype(bool) for c in cands]
                best_i, best_v = 0, -1.0
                for i, a in enumerate(arr):
                    vs = []
                    for j, b2 in enumerate(arr):
                        if i == j:
                            continue
                        inter = float((a & b2).sum())
                        union = float((a | b2).sum())
                        vs.append(inter / union if union > 0 else 0.0)
                    v = float(np.mean(vs))
                    if v > best_v:
                        best_v, best_i = v, i
                pick, tag = cands[best_i][0], cands[best_i][1]
            name = G.dir_of(sk) + ".png"
            G.imwrite_safe(os.path.join(od, name), pick * 255)
            old[sk] = dict(png=os.path.join(od, name), W=int(W), H=int(H),
                           area=int(pick.sum()), area_frac=round(float(pick.mean()), 4),
                           tag=tag, n_cand=len(cands), medoid_iou=round(float(best_v), 3))
            print("%-26s refmask 面积占比 %.3f (%s, 候选%d, medoidIoU %.2f)"
                  % (sk, pick.mean(), tag, len(cands), best_v), flush=True)
    json.dump(old, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("完成 %d 场 → %s" % (len(old), pj))


if __name__ == "__main__":
    main()
