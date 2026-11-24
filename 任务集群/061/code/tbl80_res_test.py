# -*- coding: utf-8 -*-
"""任务-061 诊断：v1 的掩膜只盖 67% 台面，是模型欠分割还是我们推理分辨率的问题？

对同一帧用不同 imgsz / conf 再推理一次，比较掩膜对真值台面的 recall：
  recall 随 imgsz 升高而变好 → 我们推理时把图缩到 960 太小（可改，立刻能修）
  recall 不动               → 模型本身覆盖不足（要用我们的标注微调）
"""
import argparse
import json
import os

import cv2
import numpy as np

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="v0001_f0000371,v0001_f0000050,v0006_f0000067,v0007_f0000205")
    ap.add_argument("--imgsz", default="960,1280,1536")
    ap.add_argument("--conf", default="0.10,0.05")
    a = ap.parse_args()
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    caps = {}
    print("%-18s %6s %5s %6s %7s %7s %-22s %s" % ("帧", "imgsz", "conf", "掩膜数", "面积", "recall", "bbox", "备注"))
    for fid in a.frames.split(","):
        g = np.asarray(GT[fid], float).reshape(4, 2)
        vid = str(int(fid[1:].split("_f")[0])); fno = int(fid.split("_f")[1])
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        meta = M[vid]; W0, H0 = float(meta["W"]), float(meta["H"])
        W = 960; H = int(round(H0 * W / W0 / 2.0)) * 2
        cap = caps[vid]; cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        gq = np.zeros((H, W), np.uint8)
        cv2.fillPoly(gq, [np.round(g).astype(np.int32)], 1)
        ga = int(gq.sum())
        for sz in [int(x) for x in a.imgsz.split(",")]:
            for cf in [float(x) for x in a.conf.split(",")]:
                pred = model.predict(fr, imgsz=sz, conf=cf, verbose=False, device=0, max_det=5)[0]
                if pred.masks is None or len(pred.masks.data) == 0:
                    print("%-18s %6d %5.2f %6d %7s %7s %-22s 无掩膜" % (fid, sz, cf, 0, "-", "-", "-"))
                    continue
                ms = pred.masks.data.cpu().numpy()
                areas = [float((x > 0.5).sum()) for x in ms]
                j = int(np.argmax(areas))
                mk = (cv2.resize(ms[j].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
                ys, xs = np.where(mk > 0)
                inter = int((mk & gq).sum())
                rec = inter / max(ga, 1)
                note = ""
                if len(ms) > 1:
                    note = "另有 %d 块：%s" % (len(ms) - 1, [int(x) for x in sorted(areas)[:-1]][-2:])
                print("%-18s %6d %5.2f %6d %7d %7.3f [%4d,%3d,%4d,%3d] %s" % (
                    fid, sz, cf, len(ms), int(mk.sum()), rec,
                    xs.min(), ys.min(), xs.max(), ys.max(), note))
        print("  真值台面 bbox [%4d,%3d,%4d,%3d] 面积 %d" % (
            g[:, 0].min(), g[:, 1].min(), g[:, 0].max(), g[:, 1].max(), ga))


if __name__ == "__main__":
    main()
