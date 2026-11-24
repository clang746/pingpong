# -*- coding: utf-8 -*-
"""任务-061 诊断：框不在台子上，是掩膜没盖住台面（上游上限）还是角点算错（可修）。

对 99 个有真值的标注帧，拿分割掩膜与**真值四角围出的台面**比：
  recall    = 掩膜 ∩ 真值台面 / 真值台面   —— 掩膜到底看见了多少台面
  precision = 掩膜 ∩ 真值台面 / 掩膜        —— 掩膜里有多少是台面（低=把别的东西也分了）
  IoU
再和该帧的四角误差并排放，按 recall 分层：
  recall ≥0.90 → 掩膜基本完整，角点错是自己算错（可修）
  recall <0.70 → 掩膜漏掉台面，任何角点算法都救不回（上游上限）
  0.70–0.90    → 半好，看具体是哪条边缺
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"
OUTW = 960


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default="task061/eval_H.json,task061/eval_T.json,task060/../task061/eval_060.json")
    ap.add_argument("--out", default=os.path.join(D, "task061", "mask_vs_gt.json"))
    a = ap.parse_args()
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    caps, rows = {}, {}
    for fid in sorted(GT):
        g = np.asarray(GT[fid], float).reshape(4, 2)
        vid = str(int(fid[1:].split("_f")[0])); fno = int(fid.split("_f")[1])
        if vid not in caps:
            caps[vid] = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        meta = M[vid]; W0, H0 = float(meta["W"]), float(meta["H"])
        W = OUTW; H = int(round(H0 * W / W0 / 2.0)) * 2
        cap = caps[vid]
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            rows[fid] = dict(vid=vid, fno=fno, recall=0.0, precision=0.0, iou=0.0, no_mask=1)
            continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        mk = (cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                         interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        gq = np.zeros((H, W), np.uint8)
        cv2.fillPoly(gq, [np.round(g).astype(np.int32)], 1)
        inter = int((mk & gq).sum()); ma = int(mk.sum()); ga = int(gq.sum())
        rows[fid] = dict(vid=vid, fno=fno,
                         recall=round(inter / max(ga, 1), 3),
                         precision=round(inter / max(ma, 1), 3),
                         iou=round(inter / max(ma + ga - inter, 1), 3),
                         n_mask=int(len(ms)),
                         mask_area_ratio=round(ma / max(ga, 1), 3))
    for c in caps.values():
        c.release()
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out, len(rows), "帧")
    # 分层
    import statistics as st
    good = [f for f, r in rows.items() if r["recall"] >= 0.90]
    mid = [f for f, r in rows.items() if 0.70 <= r["recall"] < 0.90]
    bad = [f for f, r in rows.items() if r["recall"] < 0.70]
    print("掩膜盖住 ≥90%% 台面: %d 帧；70–90%%: %d 帧；<70%%: %d 帧" % (len(good), len(mid), len(bad)))
    for name, s in (("≥90%", good), ("70–90%", mid), ("<70%", bad)):
        if s:
            print("  %-7s 帧例: %s" % (name, " ".join(s[:6])))


if __name__ == "__main__":
    main()
