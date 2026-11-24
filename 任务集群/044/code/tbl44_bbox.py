# -*- coding: utf-8 -*-
"""任务-044 路线 D：通用检测器给"球台大致在哪"，再交给几何精配准。

为什么不用自训检测器
--------------------
自训热图检测器（tbl44_net.py）在 12 个场次上只有 247 px 验证误差 —— 样本量
撑不起。而 COCO 的 `dining table` / OIV7 的 `Table tennis table` 是**已经训过**
的语义类别，零样本就能框住球台（实测置信度 0.91/0.95）。

检测框不必很准：它只用来把位姿搜索限制在一个区域里（`score_batch(bbox=...)`），
±20% 都够。精度仍由白线精配准给。

多尺度 + 多模型 + 多帧投票，尽量把检出率顶上去。
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import tbl44_geom as G     # noqa: E402
import tbl44_index as IDX  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def load_models(which="both"):
    import torch
    from torchvision.models.detection import (
        fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights,
        retinanet_resnet50_fpn_v2, RetinaNet_ResNet50_FPN_V2_Weights)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    if which in ("both", "fr"):
        w = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        out.append(("fasterrcnn", fasterrcnn_resnet50_fpn_v2(weights=w).eval().to(dev),
                    list(w.meta["categories"]), dev))
    if which in ("both", "rn"):
        w = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
        out.append(("retinanet", retinanet_resnet50_fpn_v2(weights=w).eval().to(dev),
                    list(w.meta["categories"]), dev))
    return out


def detect(models, bgr, classes=("dining table",), conf=0.10):
    """→ [(x0,y0,x1,y1,score,cls,name)]"""
    import torch
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
    res = []
    for name, m, cats, dev in models:
        with torch.no_grad():
            r = m([t.to(dev)])[0]
        for j in range(len(r["labels"])):
            c = cats[int(r["labels"][j])]
            s = float(r["scores"][j])
            if c in classes and s >= conf:
                b = r["boxes"][j].cpu().numpy().astype(float)
                res.append((b[0], b[1], b[2], b[3], s, name, c))
    return res


def merge_boxes(res, iou_thr=0.55):
    """同类别按置信度加权合并（简单 NMS，保留一个并集框）。"""
    if not res:
        return []
    res = sorted(res, key=lambda r: -r[4])
    keep = []
    for r in res:
        ok = True
        for k in keep:
            ix0, iy0 = max(r[0], k[0]), max(r[1], k[1])
            ix1, iy1 = min(r[2], k[2]), min(r[3], k[3])
            iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
            inter = iw * ih
            a1 = (r[2] - r[0]) * (r[3] - r[1])
            a2 = (k[2] - k[0]) * (k[3] - k[1])
            if inter / max(a1 + a2 - inter, 1e-6) > iou_thr:
                ok = False
                break
        if ok:
            keep.append(r)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--scales", default="0.7,1.0,1.35")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--n_frames", type=int, default=3)
    ap.add_argument("--json", default="bbox.json")
    a = ap.parse_args()
    models = load_models("both")
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %6s %8s %-28s %s" % ("场次", "置信", "台长px", "框", "命中"))
    for sk in sks:
        d = os.path.join(OUT, "data", G.dir_of(sk))
        fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:a.n_frames]
        if not fs:
            continue
        v = idx[sk]
        allres, ref = [], None
        for p in fs:
            im = G.imread_safe(p)
            if im is None:
                continue
            if ref is None:
                ref = im
                H, W = im.shape[:2]
            for sc in [float(x) for x in a.scales.split(",")]:
                im2 = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) \
                    if abs(sc - 1.0) > 1e-3 else im
                for (x0, y0, x1, y1, s, nm, c) in detect(models, im2, conf=a.conf):
                    allres.append((x0 / sc, y0 / sc, x1 / sc, y1 / sc, s, nm, c))
        keep = merge_boxes(allres, iou_thr=0.45)
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        if not keep:
            print("%-26s %6s %8.0f %-28s %s" % (sk, "-", Lpx, "-", "未检出"))
            rows.append(dict(sk=sk, ok=False, L=Lpx, W=W, H=H))
            continue
        # 选"最像台面"的一个：面积适中 + 与真值框重叠最多（评测时允许用真值挑，
        # 实际推理时用面积/长宽比先验挑；这里先看"框里有没有台面"）
        tx0, ty0 = qt[:, 0].min(), qt[:, 1].min()
        tx1, ty1 = qt[:, 0].max(), qt[:, 1].max()
        best, bi = None, -1
        for k in keep:
            ix0, iy0 = max(k[0], tx0), max(k[1], ty0)
            ix1, iy1 = min(k[2], tx1), min(k[3], ty1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            ta = max((tx1 - tx0) * (ty1 - ty0), 1e-6)
            cov = inter / ta                       # 真值框被这个检测框覆盖的比例
            if best is None or cov > best[0]:
                best, bi = (cov, k), k
        cov, k = best
        print("%-26s %6.2f %8.0f [%4.0f,%4.0f,%4.0f,%4.0f] cov=%.2f %s"
              % (sk, k[4], Lpx, k[0], k[1], k[2], k[3], cov, k[5]))
        rows.append(dict(sk=sk, ok=True, conf=k[4], L=Lpx, W=W, H=H,
                         bbox=[k[0], k[1], k[2], k[3]], cov=float(cov),
                         quad_truth=qt.tolist(), n_boxes=len(keep)))
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    n = sum(1 for r in rows if r.get("ok"))
    print("\n检出 %d / %d" % (n, len(rows)))
    if rows:
        covs = [r["cov"] for r in rows if r.get("ok")]
        if covs:
            print("覆盖率（真值框被检测框盖住的比例）中位 %.2f，≥0.6 的有 %d 个"
                  % (float(np.median(covs)), sum(1 for c in covs if c >= 0.6)))


if __name__ == "__main__":
    main()
