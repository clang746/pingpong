# -*- coding: utf-8 -*-
"""任务-044 路线 I：SAM2 可提示分割 → 四角。

为什么还要试
------------
H 路线（掩膜 + RANSAC 四直线）最接近成功（最好 7.2%），瓶颈在掩膜：
MaskRCNN 的 `dining table` 掩膜把桌腿/桌架一起吃进去，腐蚀去桌腿又会削掉台面角。

SAM2 是"可提示分割"，给一个框或点，它分割的是**框里那个物体本身的边界**，
而且边界精度比 MaskRCNN 高一档。如果它能干净地分出"那一块平板"，H 路线的
几何那一步就成立了。

prompt 策略：两路并行再择优
  · 框 prompt：COCO 检测框（可能含桌腿）
  · 点 prompt：检测框**上部**的点（台面在上部，桌腿在下部）—— 让 SAM2 自己长出台面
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
import tbl44_maskline as ML  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
W_SAM = os.path.join(OUT, "weights", "sam2.1_b.pt")


def masks_from_sam(model, bgr, bbox, dev="cuda"):
    """→ [(mask uint8, tag)]，多种 prompt。"""
    H, W = bgr.shape[:2]
    out = []
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    prompts = []
    # 1) 整个检测框
    prompts.append(dict(tag="box", bboxes=[[x0, y0, x1, y1]]))
    # 2) 框的上半部（台面在上，桌腿在下）
    prompts.append(dict(tag="box_up", bboxes=[[x0, y0, x1, y0 + 0.62 * bh]]))
    # 3) 点：框内上部几个点（让 SAM 自己长）
    for fy, tag in ((0.30, "pt30"), (0.45, "pt45")):
        pts = [[x0 + 0.5 * bw, y0 + fy * bh]]
        prompts.append(dict(tag=tag, points=pts, labels=[1]))
    for pr in prompts:
        try:
            kw = {k: v for k, v in pr.items() if k != "tag"}
            res = model(bgr, verbose=False, **kw)
        except Exception as e:
            if os.environ.get('SAM_DEBUG'):
                import traceback; traceback.print_exc()
            continue
        if not res or res[0].masks is None:
            continue
        d = res[0].masks.data.cpu().numpy()
        for k in range(d.shape[0]):
            mk = (d[k] > 0.5).astype(np.uint8)
            if mk.shape != (H, W):
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
            if mk.sum() < 0.002 * H * W:
                continue
            out.append((mk, pr["tag"]))
    return out


def quad_from_clean_mask(mk, gray, W, H, bbox=None):
    """干净掩膜 → 四角（复用 H 路线的 RANSAC 四直线 + 投影矩形验证）。"""
    mk2 = ML.strip_legs(mk, k_frac=0.012)
    pts = __import__("tbl44_maskfit", fromlist=["x"]).mask_edge_points(mk2, n=420)
    if pts is None:
        return None
    lines = ML.ransac_lines(pts, n_line=5, diag=float(np.hypot(W, H)))
    if len(lines) < 4:
        return None
    quads = ML.quad_from_4lines(lines)
    if not quads:
        return None
    best = ML.pick_best(quads, mk2, gray, W, H, bbox=bbox)
    return None if best is None else dict(quad=best[1], score=best[0],
                                          mask=mk2, **best[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default="sam.json")
    ap.add_argument("--save_diag", action="store_true")
    a = ap.parse_args()
    import torch
    from ultralytics import SAM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SAM(W_SAM)
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    bbs = {}
    p = os.path.join(OUT, "diag", "bbox.json")
    if os.path.exists(p):
        bbs = {r["sk"]: r for r in json.load(open(p, encoding="utf-8")) if r.get("ok")}
    sks = [a.session] if a.session else sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %-8s %6s %8s %6s %6s %8s"
          % ("场次", "prompt", "掩膜%", "PnP残差", "覆盖", "白线", "误差%"))
    for sk in sks:
        if sk not in bbs:
            print("%-26s 无检测框" % sk)
            continue
        d = os.path.join(OUT, "data", G.dir_of(sk))
        fs = sorted(glob.glob(os.path.join(d, "f*.jpg")))[:1]
        if not fs:
            continue
        bgr = G.imread_safe(fs[0])
        if bgr is None:
            continue
        if bgr.shape[1] > 960:
            s = 960 / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bb = [x * (W / bbs[sk]["W"]) for x in bbs[sk]["bbox"]]
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) * np.array([W / v["W"], H / v["H"]]))
        L = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        ms = masks_from_sam(model, bgr, bb, dev=dev)
        if not ms:
            print("%-26s %-8s SAM 无输出" % (sk, "-"))
            rows.append(dict(sk=sk, ok=False, reason="no mask", L=L))
            continue
        best = None
        for mk, tag in ms:
            r = quad_from_clean_mask(mk, gray, W, H, bbox=bb)
            if r is None:
                continue
            em, _, _ = G.corner_err_px(qt, r["quad"])
            rel = em / L
            if best is None or r["score"] > best[0]:
                best = (r["score"], tag, r, rel, em)
        if best is None:
            print("%-26s %-8s 候选全被拒" % (sk, "-"))
            rows.append(dict(sk=sk, ok=False, reason="rejected", L=L))
            continue
        s, tag, r, rel, em = best
        print("%-26s %-8s %6.2f %8.2f %6.2f %6.1f %8.2f"
              % (sk, tag, (r["mask"] > 0).mean() * 100, r["rms"], r["fill"], r["ws"],
                 rel * 100))
        rows.append(dict(sk=sk, ok=True, L=L, W=W, H=H, prompt=tag, err_px=float(em),
                         err_rel=float(rel), quad=r["quad"].tolist(),
                         quad_truth=qt.tolist(), rms=float(r["rms"]),
                         fill=float(r["fill"]), ws=float(r["ws"]), score=float(s)))
        if a.save_diag:
            od = os.path.join(OUT, "diag", "sam")
            os.makedirs(od, exist_ok=True)
            im = bgr.copy()
            im[r["mask"] > 0] = (0.65 * im[r["mask"] > 0] + 0.35 * np.array([0, 180, 0])).astype(np.uint8)
            cv2.polylines(im, [qt.astype(np.int32)], True, (0, 0, 255), 2)
            cv2.polylines(im, [r["quad"].astype(np.int32)], True, (0, 255, 255), 2)
            G.imwrite_safe(os.path.join(od, G.dir_of(sk) + ".jpg"), im, 92)
    json.dump(rows, open(os.path.join(OUT, "diag", a.json), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    oks = [r for r in rows if r.get("ok")]
    if oks:
        print("\n成功 %d/%d，误差中位 %.2f%% 台长，≤5%% 的 %d 个，≤2%% 的 %d 个"
              % (len(oks), len(rows),
                 float(np.median([r["err_rel"] for r in oks])) * 100,
                 sum(1 for r in oks if r["err_rel"] <= 0.05),
                 sum(1 for r in oks if r["err_rel"] <= 0.02)))


if __name__ == "__main__":
    main()
