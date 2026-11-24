# -*- coding: utf-8 -*-
"""任务-050 第九轮：角点模型推理（支持**两段式放大** + 可配输入尺寸）。

为什么加两段式
--------------
单段推理时整帧缩到 640×360，台面只占画面宽度的 20–60%（120–380px）。
四分位角点想准到 10px，等于要在这么小的台面里分辨 2–3% 的边缘——物理上很勉强。
两段式：第一段粗定位 → 按四角 bbox 外扩 30% 裁出来铺满输入 → 第二段精定位。
台面在第二段里占到 70–100% 输入宽度，**等效分辨率翻 2–3 倍**，而模型不用重训
（训练里 `zoom_sim` 增广本来就是按这个分布做的）。

输出 `quads_kpX.json`（与 `quads_*.json` 同格式，可直接进 044 评分/时间线）。

用法：
  python tbl50_kprun.py --model .../tbl50_kp_last.pt --two-stage --out /gemini/data-1/tbl50_kp/quads_kp5.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_net import UNet34      # noqa: E402
import tbl50_kptrain as KT  # noqa: E402
from tbl50_kptrain import letterbox, canon  # noqa: E402

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"


def soft_argmax_np(heat, thr=0.15):
    """热图 → 亚像素坐标。用峰值邻域 5×5 加权质心（比全图 softmax 稳）。"""
    H, W = heat.shape
    k = int(np.argmax(heat))
    py, px = k // W, k % W
    if heat[py, px] < thr:
        return None, float(heat[py, px])
    y0, y1 = max(0, py - 2), min(H, py + 3)
    x0, x1 = max(0, px - 2), min(W, px + 3)
    patch = heat[y0:y1, x0:x1].astype(np.float64)
    patch = np.clip(patch - patch.min() * 0.5, 1e-9, None)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    s = patch.sum()
    return (float((xs * patch).sum() / s), float((ys * patch).sum() / s)), float(heat[py, px])


def _forward(model, bgr, dev, IN_W, IN_H, HEAT_W, HEAT_H):
    H, W = bgr.shape[:2]
    img, s, x0, y0 = letterbox(bgr, IN_W, IN_H, pad=KT.PAD)
    x = torch.from_numpy(img[:, :, ::-1].astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad():
        logit = model(x.to(dev))
    logit = F.interpolate(logit, size=(HEAT_H, HEAT_W), mode="bilinear", align_corners=False)
    heat = torch.sigmoid(logit)[0].float().cpu().numpy()
    return heat, (s, x0, y0, W, H)


def predict(model, bgr, dev, IN_W=640, IN_H=360, two_stage=False, zoom=0.30):
    """一帧 → (4 角在 960 宽空间, 置信度)。"""
    HEAT_W, HEAT_H = IN_W // 2, IN_H // 2
    heat, (s, x0, y0, W, H) = _forward(model, bgr, dev, IN_W, IN_H, HEAT_W, HEAT_H)
    pts, confs = [], []
    for c in range(4):
        p, cf = soft_argmax_np(heat[c])
        if p is None:
            return None, 0.0
        px = p[0] * (IN_W / float(HEAT_W))
        py = p[1] * (IN_H / float(HEAT_H))
        pts.append([(px - x0) / s, (py - y0) / s])
        confs.append(cf)
    q = np.asarray(pts, float)
    q[:, 0] = np.clip(q[:, 0], 0.0, W - 1.0)
    q[:, 1] = np.clip(q[:, 1], 0.0, H - 1.0)
    if not two_stage:
        q960 = q * (960.0 / W)
        area = abs(cv2.contourArea(q960.astype(np.float32)))
        if area < 0.004 * 960 * 540:
            return None, float(np.mean(confs))
        return canon(q960), float(np.mean(confs))

    # ---- 第二段：按 bbox 外扩裁出、铺满输入再预测一次 ----
    qq = np.asarray(q, float)
    X0, X1 = qq[:, 0].min(), qq[:, 0].max()
    Y0, Y1 = qq[:, 1].min(), qq[:, 1].max()
    bw, bh = X1 - X0, Y1 - Y0
    if bw < 8 or bh < 5:
        return None, float(np.mean(confs))
    k = zoom * max(bw, bh) + 4
    X0, X1, Y0, Y1 = X0 - k, X1 + k, Y0 - k, Y1 + k
    sc = min(IN_W / (X1 - X0), IN_H / (Y1 - Y0))
    M = np.array([[sc, 0, -X0 * sc + (IN_W - (X1 - X0) * sc) / 2.0],
                  [0, sc, -Y0 * sc + (IN_H - (Y1 - Y0) * sc) / 2.0],
                  [0, 0, 1]], np.float64)
    crop = cv2.warpPerspective(bgr, M, (IN_W, IN_H), flags=cv2.INTER_LINEAR)
    heat2, (s2, x02, y02, _, _) = _forward(model, crop, dev, IN_W, IN_H, HEAT_W, HEAT_H)
    pts2, confs2 = [], []
    for c in range(4):
        p, cf = soft_argmax_np(heat2[c], thr=0.10)
        if p is None:
            break
        px = p[0] * (IN_W / float(HEAT_W))
        py = p[1] * (IN_H / float(HEAT_H))
        # 反 letterbox → crop 坐标
        cx, cy = (px - x02) / s2, (py - y02) / s2
        # 反 crop → 原帧坐标
        v = np.linalg.inv(M) @ np.array([cx, cy, 1.0])
        pts2.append([v[0] / v[2], v[1] / v[2]])
        confs2.append(cf)
    if len(pts2) == 4:
        q2 = np.asarray(pts2, float)
        q2[:, 0] = np.clip(q2[:, 0], 0.0, W - 1.0)
        q2[:, 1] = np.clip(q2[:, 1], 0.0, H - 1.0)
        q960 = q2 * (960.0 / W)
        area = abs(cv2.contourArea(q960.astype(np.float32)))
        if area >= 0.004 * 960 * 540:
            return canon(q960), float(np.mean(confs2))
    q960 = q * (960.0 / W)
    area = abs(cv2.contourArea(q960.astype(np.float32)))
    if area < 0.004 * 960 * 540:
        return None, float(np.mean(confs))
    return canon(q960), float(np.mean(confs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/gemini/code/zoo/tbl50/out_kp/tbl50_kp_best.pt")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/quads_kp.json")
    ap.add_argument("--n", type=int, default=16, help="每场抽几帧")
    ap.add_argument("--session", nargs="*", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--in-size", nargs=2, type=int, default=None, metavar=("W", "H"),
                    help="不给就从模型同目录的 model_meta.json 读")
    ap.add_argument("--two-stage", action="store_true")
    ap.add_argument("--zoom", type=float, default=0.30)
    a = ap.parse_args()
    meta_p = os.path.join(os.path.dirname(os.path.abspath(a.model)), "model_meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    if a.in_size:
        IN_W, IN_H = a.in_size
    else:
        IN_W, IN_H = meta.get("in_w", 640), meta.get("in_h", 360)
    KT.PAD = float(meta.get("pad", 0.07))     # letterbox 边距必须与训练一致
    dev = a.device if torch.cuda.is_available() else "cpu"
    sd = torch.load(a.model, map_location=dev, weights_only=True)
    model = UNet34(attn=True, out_ch=4).to(dev).eval()
    model.load_state_dict(sd)
    print("角点模型 %s（%s）输入 %d×%d pad=%.3f 两段式=%s"
          % (os.path.basename(a.model), dev, IN_W, IN_H, KT.PAD, a.two_stage), flush=True)

    idx = json.load(open(INDEX, encoding="utf-8"))
    sks = a.session or sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    for sk in sks:
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx[sk].get("ref_video_id"))
        if not os.path.exists(vp):
            print("%-24s 无视频" % sk, flush=True)
            continue
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        targets = np.linspace(int(n * 0.08), int(n * 0.92), a.n).astype(int)
        qs, cs = [], []
        for t in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                continue
            q, c = predict(model, fr, dev, IN_W, IN_H, a.two_stage, a.zoom)
            if q is not None:
                qs.append(q)
                cs.append(c)
        cap.release()
        if not qs:
            rows.append(dict(sk=sk, ok=False, reason="角点没出来"))
            print("%-24s 四角为空" % sk, flush=True)
            continue
        qs = np.array(qs)
        med = np.median(qs, axis=0)
        side = 0.5 * (np.linalg.norm(med[1] - med[0]) + np.linalg.norm(med[2] - med[3]))
        d2m = np.linalg.norm(qs - med, axis=2).mean(1)
        # 稳健聚合：先按到中位的距离剔掉跑飞的帧，再重算中位。
        # 单帧热图会偶发「跳到观众席」（第九轮实测两段式放大到 229px 抖动就是这个），
        # 中位本身抗不过 30% 的飞点，先剔后算才稳。
        thr = max(0.06 * side, 8.0)
        keep = d2m <= thr
        if keep.sum() < max(3, int(0.25 * len(qs))):
            keep = np.ones(len(qs), bool)
        spread_all = float(np.median(np.linalg.norm(qs - med, axis=2)))
        med = np.median(qs[keep], axis=0)
        spread_in = float(np.median(np.linalg.norm(qs[keep] - med, axis=2)))
        rows.append(dict(sk=sk, ok=True, kind=idx[sk].get("kind"), W=960, H=540,
                         quad=canon(med).tolist(), conf=float(np.mean(cs)),
                         spread_px=spread_in, spread_all=spread_all,
                         n_frame=len(qs), n_keep=int(keep.sum()),
                         in_size=[IN_W, IN_H], two_stage=bool(a.two_stage)))
        print("%-24s %5.2f  抖动 %6.1f→%5.1fpx  留 %2d/%2d  %s"
              % (sk[:24], float(np.mean(cs)), spread_all, spread_in,
                 int(keep.sum()), len(qs),
                 [[round(p[0]), round(p[1])] for p in canon(med)]), flush=True)
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("KP_RUN_OK %d/%d 场 → %s" % (sum(1 for r in rows if r.get("ok")), len(rows), a.out))


if __name__ == "__main__":
    main()
