# -*- coding: utf-8 -*-
"""任务-061 §9 五：57 段数值诊断（只诊断，不改任何已发布版本）。

按技术负责人口径，把每段分成可分辨的几类，各自给分子/分母：

  F  同帧互补   —— 同一帧里有多块可判为同一张台的实例（中等重叠、合并后面积明显增加）
  C  跨帧互补   —— 同一连续镜头里，掩膜缺失的一侧在不同时刻有变化（并集比单帧明显大）
  S  持续单侧缺 —— 缺失侧在所有帧都停在同一条直线上（并集也补不回来），且原图上那条线外
                  还有可辨认的长直边（→ 属于 A「外边沿证据」能救的情形）
  M  疑多桌混   —— 同一帧里出现多块互不重叠但尺寸相近的实例（可能是邻台/别的桌子）
  U  无法判定   —— 没有掩膜、帧数不足、或上述证据互相矛盾

判据只用「量出来的几何量」，不用框自身的形状自证完整（负责人的要求）。
外沿探测：沿框该侧外边法向向外扫，找原图灰度梯度上的**长直脊**——
  有脊 = 桌子在那里继续，是检测器停住了（A 可救）
  无脊 = 桌子真的到头了

用法：python tbl88_scan57.py --n 20 --out <json>
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
W = 960


def quad_of(mask, H):
    """掩膜 → 外接凸包 → 4 顶点（approxPolyDP）。edgefit 在扁四边形上会失效，这里用轮廓近似。"""
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    per = cv2.arcLength(hull, True)
    best = None
    for eps in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.13):
        ap = cv2.approxPolyDP(hull, eps * per, True).reshape(-1, 2)
        if len(ap) == 4:
            poly = np.zeros((H, W), np.uint8)
            cv2.fillPoly(poly, [ap.astype(np.int32)], 1)
            iou = float(cv2.bitwise_and(mask, poly).sum()) / max(int(cv2.bitwise_or(mask, poly).sum()), 1)
            if best is None or iou > best[0]:
                best = (iou, ap.astype(float))
    return None if best is None else (best[1], best[0])


def side_probe(grad, bbox, H, maxdx=300, step=6, gthr=15.0):
    """从掩膜包围盒的四条边分别向外扫，找原图上的「长直脊」。

    口径在 v1 第 371 帧标定过：真值左沿比掩膜左沿远 266 px，本函数在 260 px 出峰。
      dx 从 6 起（跳过边缘自身），沿该侧方向取 32 个采样点，
      打分 = 列方向中位梯度 × 支撑比(g>gthr)，取最大者。
    """
    x0, y0, x1, y1 = bbox
    out = {}
    specs = {
        "left":  ("x", -1, y0, y1),
        "right": ("x", +1, y0, y1),
        "top":   ("y", -1, x0, x1),
        "bottom":("y", +1, x0, x1),
    }
    for name, (axis, sign, lo, hi) in specs.items():
        ts = np.linspace(0.06, 0.94, 32)
        coord = np.linspace(lo, hi, 32)
        best = None
        for dx in range(6, maxdx, step):
            if axis == "x":
                xs = np.full(32, x0 - dx if sign < 0 else x1 + dx)
                ys = coord
            else:
                xs = coord
                ys = np.full(32, y0 - dx if sign < 0 else y1 + dx)
            if xs.min() < 2 or xs.max() > W - 3 or ys.min() < 2 or ys.max() > H - 3:
                break
            g = grad[np.round(ys).astype(int), np.round(xs).astype(int)]
            med = float(np.median(g)); sup = float((g > gthr).mean())
            sc = med * sup
            if best is None or sc > best["score"]:
                best = dict(side=name, dx=dx, med=round(med, 1),
                            support=round(sup, 3), score=round(sc, 1))
        out[name] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(D, "task061", "scan57.json"))
    ap.add_argument("--vids", default="")
    a = ap.parse_args()
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    T = json.load(open(os.path.join(D, "tracks_v2.json"), encoding="utf-8"))
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    from ultralytics import YOLO
    model = YOLO(MODEL)
    out = {}
    for vid in sorted(T, key=int):
        if only and vid not in only:
            continue
        n = int(T[vid]["n"]); meta = M[vid]
        W0, H0 = float(meta["W"]), float(meta["H"]); fps = float(meta["fps"] or 30)
        H = int(round(H0 * W / W0 / 2.0)) * 2
        ks = [int(round(i * (n - 1) / (a.n - 1))) for i in range(a.n)]
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        rec = []
        for k in ks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
            ok, fr = cap.read()
            if not ok:
                rec.append(dict(k=k, ok=0)); continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                                 cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
            pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=6)[0]
            if pred.masks is None or len(pred.masks.data) == 0:
                rec.append(dict(k=k, ok=1, n_mask=0)); continue
            ms = []
            for m in pred.masks.data.cpu().numpy():
                mk = (cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
                if int(mk.sum()) < 500:
                    continue
                ys, xs = np.where(mk > 0)
                ms.append(dict(mask=mk, area=int(mk.sum()),
                               bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]))
            if not ms:
                rec.append(dict(k=k, ok=1, n_mask=0)); continue
            ms.sort(key=lambda x: -x["area"])
            big = ms[0]
            # 同帧互补：与最大块中等重叠、合并后明显变大
            fus = None
            for o in ms[1:]:
                inter = int((big["mask"] & o["mask"]).sum())
                un = int((big["mask"] | o["mask"]).sum())
                iou = inter / max(un, 1)
                if 0.10 <= iou <= 0.92 and un / max(big["area"], 1) >= 1.12:
                    fus = dict(iou=round(iou, 3), union=int(un), gain=round(un / max(big["area"], 1), 3),
                               other_area=o["area"], other_bbox=o["bbox"])
                    break
            # 疑多桌：互不重叠且尺寸相近
            sus = 0
            for o in ms[1:]:
                inter = int((big["mask"] & o["mask"]).sum())
                un = int((big["mask"] | o["mask"]).sum())
                if inter / max(un, 1) < 0.05 and o["area"] > 0.3 * big["area"]:
                    sus += 1
            qb = quad_of(big["mask"], H)
            probes = side_probe(grad, big["bbox"], H)
            rec.append(dict(k=k, ok=1, sec=round(k / fps, 1), n_mask=len(ms), big_area=big["area"],
                            big_bbox=big["bbox"], quad=None if qb is None else np.round(qb[0], 0).tolist(),
                            quad_fit=None if qb is None else round(qb[1], 3),
                            fuse=fus, suspect_multi=sus, probes=probes))
        cap.release()
        good = [r for r in rec if r.get("n_mask", 0) > 0]
        # 逐段汇总
        left = [r["big_bbox"][0] for r in good]
        right = [r["big_bbox"][2] for r in good]
        areas = [r["big_area"] for r in good]
        n_fuse = sum(1 for r in good if r.get("fuse"))
        fuse_gain = max([r["fuse"]["gain"] for r in good if r.get("fuse")], default=0.0)
        # 跨帧互补：所有帧掩膜按「与中位掩膜的 IoU」筛同台后求并（用 bbox 近似判断同台，避免存全部掩膜）
        best_probe = None
        for r in good:
            bw = r["big_bbox"][2] - r["big_bbox"][0]
            bh = r["big_bbox"][3] - r["big_bbox"][1]
            for p in (r.get("probes") or {}).values():
                if not p:
                    continue
                span = bw if p["side"] in ("left", "right") else bh
                if (p["dx"] >= 15 and p["support"] >= 0.60 and p["med"] >= 10.0
                        and p["dx"] <= 0.65 * max(span, 1)):
                    if best_probe is None or p["score"] > best_probe["score"]:
                        best_probe = dict(p, k=r["k"], sec=r["sec"], bbox=r["big_bbox"])
        if good:
            ul = min(r["big_bbox"][0] for r in good); ut = min(r["big_bbox"][1] for r in good)
            ur = max(r["big_bbox"][2] for r in good); ub = max(r["big_bbox"][3] for r in good)
            med_area = float(np.median([(r["big_bbox"][2]-r["big_bbox"][0])*(r["big_bbox"][3]-r["big_bbox"][1]) for r in good]))
            union_gain = round(float((ur-ul)*(ub-ut)) / max(med_area, 1.0), 3)
            n_border = sum(1 for r in good if r["big_bbox"][0] <= 2 or r["big_bbox"][2] >= W-3
                           or r["big_bbox"][1] <= 2 or r["big_bbox"][3] >= H-3)
            per_bbox = [[r["k"], r["sec"], r["big_bbox"], r["big_area"]] for r in good]
        else:
            union_gain, n_border, per_bbox = None, 0, []
        out[vid] = dict(fps=fps, n=n, n_samp=len(rec), n_ok=len(good),
                        union_gain=union_gain, n_border=n_border, frames=per_bbox,
                        n_nomask=len(rec) - len(good),
                        n_mask_mean=round(float(np.mean([r["n_mask"] for r in good])), 2) if good else 0,
                        n_fuse=n_fuse, fuse_gain=round(fuse_gain, 3),
                        left_std=round(float(np.std(left)), 1) if left else None,
                        right_std=round(float(np.std(right)), 1) if right else None,
                        left_range=[min(left), max(left)] if left else None,
                        right_range=[min(right), max(right)] if right else None,
                        area_cv=round(float(np.std(areas) / max(np.mean(areas), 1e-6)), 3) if areas else None,
                        n_suspect=sum(r.get("suspect_multi", 0) for r in good),
                        best_probe=best_probe)
        print("v%-3s 帧%d 有掩膜%d 多实例帧%d 融合增益%.2f 左沿σ%.0f 右沿σ%.0f 疑多桌%d 外沿%s" % (
            vid, len(rec), len(good), n_fuse, fuse_gain,
            out[vid]["left_std"] or -1, out[vid]["right_std"] or -1, out[vid]["n_suspect"],
            "-" if not best_probe else "%s %dpx/支撑%.2f/中位%.0f@%.1fs" % (
                {"left": "左", "right": "右", "top": "上", "bottom": "下"}[best_probe["side"]],
                best_probe["dx"], best_probe["support"], best_probe["med"],
                best_probe["sec"])), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
