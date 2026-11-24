# -*- coding: utf-8 -*-
"""任务-061：给 99 个标注帧算「不看真值也能拿到」的质量特征。

目的：找一个盲判据（不碰 gt_quad）能识别「这帧框是错的」，用来做显示闸门。
特征：
  nk_min / nk_sum        四条边的 RANSAC 支持点数（少=缺边）
  edge_res_max           四条边的点-线残差中位数的最大值
  dmax_corner            四个角到掩膜边界的最大距离（角飞了就会离掩膜很远）
  area_ratio             四边形面积 / 掩膜面积
  cover / spill          060 现有口径
输出 /gemini/data-1/tbl50_human/task061/gate_feat.json
"""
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
OUTW = 960


def main():
    EFJ = json.load(open(os.path.join(D, "task060", "edgefit_eval.json"), encoding="utf-8"))
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    caps, out = {}, {}
    for fid in sorted(GT):
        e = EFJ.get(fid)
        q = e.get("q") if e else None
        if not q:
            continue
        vid = str(int(fid[1:].split("_f")[0])); fno = int(fid.split("_f")[1])
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        cap = caps[vid]; meta = M[vid]
        W0, H0 = float(meta["W"]), float(meta["H"])
        W = OUTW; H = int(round(H0 * W / W0 / 2.0)) * 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        mb = (cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                         interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        qq = np.asarray(q, float).reshape(4, 2)
        # 角到掩膜边界距离：边界 = 掩膜 - 腐蚀
        er = cv2.erode(mb, np.ones((3, 3), np.uint8))
        edge = (mb - er).astype(np.uint8)
        dt = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 3)
        dc = [float(dt[min(H - 1, max(0, int(round(y)))), min(W - 1, max(0, int(round(x))))])
              for x, y in qq]
        # cover / spill
        qm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(qm, [np.round(qq).astype(np.int32)], 1)
        qi = int((qm & mb).sum()); qa = int(qm.sum()); ma = int(mb.sum())
        inf = e.get("info", {})
        nk = inf.get("nk", [20] * 4)
        er2 = inf.get("edge_res", [0, 0, 0, 0])
        out[fid] = dict(vid=vid, fno=fno, err=round(float(e["e1"]), 2),
                        nk_min=int(min(nk)), nk_sum=int(sum(nk)),
                        edge_res_max=round(float(max(er2)), 2),
                        dmax_corner=round(max(dc), 1),
                        area_ratio=round(qa / max(ma, 1), 3),
                        cover=round(qi / max(qa, 1), 3),
                        spill=round(1 - qi / max(ma, 1), 3))
    for c in caps.values():
        c.release()
    json.dump(out, open(os.path.join(D, "task061", "gate_feat.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("写出 gate_feat.json", len(out), "帧")


if __name__ == "__main__":
    main()
