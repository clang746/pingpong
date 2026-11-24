# -*- coding: utf-8 -*-
"""任务-060 诊断：枚举 v19 各候选取角法，看哪一种给出真角。

用同一次推理的掩膜，比较 poly4 / ordered / assign / old 四类的
单帧角误差（考试帧）与 edge_score，判断「边贴合度」能否代表「角正确」。

输出 /gemini/data-1/tbl50_human/task060/v19_candidates.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl50_mask_quad2 as MQ2  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
MODEL = "/gemini/code/zoo/tbl50/out_seg960/run/weights/best.pt"


def quad_err(pred, gt):
    p = np.asarray(pred, float).reshape(4, 2)
    g = np.asarray(gt, float).reshape(4, 2)
    L = max(float(np.linalg.norm(g[i] - g[(i + 1) % 4])) for i in range(4))
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            d = float(np.mean(np.linalg.norm(p - np.roll(gg, s, axis=0), axis=1)))
            if best is None or d < best:
                best = d
    return 100.0 * best / max(L, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=os.path.join(D, "task060", "v19_ledger.json"))
    ap.add_argument("--gt", default=os.path.join(D, "task060", "gt_subset.json"))
    ap.add_argument("--out", default=os.path.join(D, "task060", "v19_candidates.json"))
    a = ap.parse_args()
    L = json.load(open(a.ledger, encoding="utf-8"))
    GTj = json.load(open(a.gt, encoding="utf-8"))
    W0, H0 = L["orig_wh"]
    H = int(round(H0 * 960.0 / W0 / 2.0)) * 2
    rows = {r["idx"]: r for r in L["ledger"]}
    gt_frames = [r for r in L["ledger"] if "exam" in r]
    from ultralytics import YOLO
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(os.path.join(VID, "v19.mp4"))
    out = {}
    for r in gt_frames:
        k = r["idx"]
        fid = r["exam"]["fid"]
        g = np.asarray(GTj[fid], float)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (960, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        m960 = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (960, H),
                          interpolation=cv2.INTER_LINEAR)
        mk = (m960 > 0.5).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(cnts, key=cv2.contourArea)
        pts = cnt.reshape(-1, 2).astype(float)
        q0 = np.asarray(rows[k]["init_orig"], float) * np.array([960.0 / W0, H / H0])
        cands = [("old", q0)]
        p4 = MQ2.poly4_best(cnt)
        if p4 is not None:
            cands.append(("poly4", p4))
        for tag, init in (("ordered_old", q0), ("ordered_p4", p4)):
            if init is None:
                continue
            qq = MQ2.quad_from_hull_ordered(cnt, init)
            if qq is not None:
                cands.append((tag, qq))
        for tag, init in (("assign_old", q0), ("assign_p4", p4)):
            if init is None:
                continue
            lns = MQ2.lines_by_assign(pts, init)
            if lns:
                qq = MQ2.corners_from_lines(lns)
                if qq is not None:
                    cands.append((tag, qq))
        rec = {}
        for tag, q in cands:
            sc = MQ2.edge_score(m960, q)
            e = quad_err(q, g)
            rec[tag] = dict(edge_score=round(float(sc), 2), err_pct=round(e, 2))
            print("%s %-12s score=%6.2f  角误差=%5.2f%%" % (fid, tag, sc, e), flush=True)
        rec["selected"] = rows[k].get("tag")
        rec["selected_err"] = rows[k]["exam"]["single_err_pct"]
        out[fid] = rec
    cap.release()
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
