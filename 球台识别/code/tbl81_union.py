# -*- coding: utf-8 -*-
"""任务-061 诊断：整段掩膜并起来能不能把整张台补全（不用训模型）。

v1 的现象：第 0 帧掩膜盖左边（x 60–615），第 22 帧起盖右边（322–861），
两者并集 60–861 ≈ 真值 54–854。若成立，静止段可以先做「掩膜并集」再拟合一次四角。

做法：对 v1 均匀取 40 帧 → 每帧最大掩膜 → 与参考掩膜 IoU>0.3 的算同一张台 →
求并集 → 在并集上从外接框起 edgefit → 与两帧真值比。
同时报：并集 recall / 逐帧 recall 中位 / 并集四角的误差。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl60_edgefit as EF  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
W = 960


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", default="1")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(D, "task061", "union_test.json"))
    a = ap.parse_args()
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    T = json.load(open(os.path.join(D, "tracks_v2.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    vid = a.vid
    old = T[vid]; n = int(old["n"])
    meta = M[vid]; W0, H0 = float(meta["W"]), float(meta["H"])
    H = int(round(H0 * W / W0 / 2.0)) * 2
    gt = {int(f.split("_f")[1]): np.asarray(g, float).reshape(4, 2)
          for f, g in GT.items() if f.startswith("v%04d_f" % int(vid))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    ks = [int(round(i * (n - 1) / (a.n - 1))) for i in range(a.n)]
    masks, recs, areas = {}, [], []
    for k in ks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=5)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            continue
        ms = pred.masks.data.cpu().numpy()
        j = int(np.argmax([float((x > 0.5).sum()) for x in ms]))
        mk = (cv2.resize(ms[j].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        masks[k] = mk
        areas.append(int(mk.sum()))
        if k in gt:
            gq = np.zeros((H, W), np.uint8)
            cv2.fillPoly(gq, [np.round(gt[k]).astype(np.int32)], 1)
            recs.append(int((mk & gq).sum()) / max(int(gq.sum()), 1))
    cap.release()
    if not masks:
        raise SystemExit("没掩膜")
    ks_sorted = sorted(masks)
    ref = masks[ks_sorted[len(ks_sorted) // 2]]
    keep = []
    for k in ks_sorted:
        m = masks[k]
        inter = int((m & ref).sum())
        iou = inter / max(int(m.sum()) + int(ref.sum()) - inter, 1)
        if iou > 0.30:
            keep.append(k)
    uni = np.zeros((H, W), np.uint8)
    for k in keep:
        uni |= masks[k]
    uni = cv2.morphologyEx(uni, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ys, xs = np.where(uni > 0)
    out = dict(vid=vid, n_mask=len(masks), n_keep=len(keep), rec_median=round(float(np.median(recs)), 3) if recs else None,
               uni_area=int(uni.sum()), uni_bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
    # 用外接框做初始四角，在并集上拟合
    q0 = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()],
                   [xs.max(), ys.max()], [xs.min(), ys.max()]], float)
    q1, info = EF.edgefit(uni.astype(np.float32), q0, W, H)
    if q1 is not None:
        out["fit"] = np.round(q1, 1).tolist()
        out["nk"] = info.get("nk")
    for k in sorted(gt):
        g = gt[k]
        gq = np.zeros((H, W), np.uint8)
        cv2.fillPoly(gq, [np.round(g).astype(np.int32)], 1)
        out.setdefault("rec_uni", {})[k] = round(int((uni & gq).sum()) / max(int(gq.sum()), 1), 3)
        if q1 is not None:
            best = None
            for rev in (False, True):
                gg = g[::-1] if rev else g
                for s in range(4):
                    cc = np.roll(gg, s, axis=0)
                    e = np.linalg.norm(q1 - cc, axis=1)
                    if best is None or e.mean() < best[0]:
                        best = (float(e.mean()), e)
            out.setdefault("err_pctW", {})[k] = round(100.0 * best[0] / W, 1)
            out.setdefault("per_corner", {})[k] = [round(float(x), 0) for x in best[1]]
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
