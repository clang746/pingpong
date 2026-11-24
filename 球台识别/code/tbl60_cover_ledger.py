# -*- coding: utf-8 -*-
"""任务-060 第二步：20 个计划采样点逐点 cover/spill/corners_in（含缺测）。

沿用 tbl50_mask_cover.py 定义，对全部计划点逐点报告：
  cover = 框∩掩膜 / 框面积
  spill = 掩膜在框外比例
  corners_in4 = 四角各自的 9x9 容差支持
报最差帧、相邻有效观测最大间隔、并显示每段由哪些观测支持。

输出 /gemini/data-1/tbl50_human/task060/v19_cover.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl50_mask_cover as MC  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=os.path.join(D, "task060", "v19_ledger.json"))
    ap.add_argument("--out", default=os.path.join(D, "task060", "v19_cover.json"))
    a = ap.parse_args()
    L = json.load(open(a.ledger, encoding="utf-8"))
    vid = L["video"]
    plan = L["plan"]
    sx, sy = L["inv_scale"]
    meta_wh = L["orig_wh"]
    W0, H0 = meta_wh
    H = int(round(H0 / sy / 2.0)) * 2
    rows = {r["idx"]: r for r in L["ledger"]}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    out = []
    for k in plan:
        r = rows.get(k, {})
        rec = dict(idx=k, t_sec=round(k / L["fps"], 2), in_plan=True,
                   score=r.get("edge_score_px"), tag=r.get("tag"), show=r.get("show"))
        q = r.get("single_orig") or r.get("video_orig")
        if q is None or not r.get("mask_960"):
            rec.update(why="缺测：无单帧角或无掩膜", cover=None, spill=None, corners_in=None)
            out.append(rec); continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
        ok, fr = cap.read()
        if not ok:
            rec.update(why="缺测：解码失败", cover=None, spill=None, corners_in=None)
            out.append(rec); continue
        fr960 = cv2.resize(fr, (960, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr960, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
        if pred.masks is None or len(pred.masks.data) == 0:
            rec.update(why="缺测：无掩膜", cover=None, spill=None, corners_in=None)
            out.append(rec); continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        m960 = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (960, H),
                          interpolation=cv2.INTER_LINEAR)
        mb = (m960 > 0.5).astype(np.uint8)
        q960 = (np.asarray(q, float) / np.array([sx, sy])).reshape(4, 2)
        qb = np.round(q960).astype(np.int32)
        qm = np.zeros((H, 960), np.uint8)
        cv2.fillPoly(qm, [qb], 1)
        qi = int((qm & mb).sum()); qa = int(qm.sum()); ma = int(mb.sum())
        near = cv2.dilate(mb, np.ones((9, 9), np.uint8)) > 0
        cin = [int(near[min(H - 1, max(0, y)), min(959, max(0, x))]) for x, y in qb]
        rec.update(cover=round(qi / max(qa, 1), 3),
                   spill=round(1 - qi / max(ma, 1), 3),
                   corners_in=cin, corners_in_n=sum(cin),
                   quad_area=qa, mask_area=ma)
        out.append(rec)
    cap.release()
    # 统计
    valid = [x for x in out if x.get("cover") is not None]
    print("v%s 计划点 %d ｜有效 %d ｜缺测 %d" % (vid, len(out), len(valid), len(out) - len(valid)))
    for key, mode in (("cover", "min"), ("spill", "max"), ("corners_in_n", "min")):
        if not valid:
            continue
        vals = [(x[key], x["idx"]) for x in valid]
        worst = min(vals) if mode == "min" else max(vals)
        print("  最差 %-14s = %s（帧 %d）" % (key, worst[0], worst[1]))
    good = [x["idx"] for x in valid if x["cover"] >= 0.8 and x["spill"] <= 0.2 and x.get("corners_in_n", 0) >= 3]
    gaps = [good[i + 1] - good[i] for i in range(len(good) - 1)] if len(good) > 1 else []
    print("  过线点 %d/%d ｜相邻有效观测最大间隔 %d 帧（%.1f 秒）"
          % (len(good), len(plan), max(gaps) if gaps else -1,
             (max(gaps) if gaps else -1) / L["fps"]))
    json.dump(dict(video=vid, plan=plan, rows=out,
                   overline=good,
                   max_gap_frames=max(gaps) if gaps else None),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
