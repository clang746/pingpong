# -*- coding: utf-8 -*-
"""任务-061 诊断：v1 的「逐帧稳定给错」错在哪。

对 v1 均匀取 40 帧，逐帧记：
  n_mask / 最大掩膜 conf / 掩膜面积 / 掩膜 bbox / 拟合四角 / 四边支持点数 /
  四角长宽比（球台外沿应是 2.74:1.525 = 1.797，透视下会变，但不会乱跳）/
  四边形面积 ÷ 掩膜面积（应≈1，明显小于 1 说明角点落在掩膜内部）
再对有真值的两帧，逐角给出偏差（像素 + 画面宽百分比）与方向。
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
OUTW = 960


def qaspect(q):
    q = np.asarray(q, float)
    l1 = np.linalg.norm(q[1] - q[0]); l2 = np.linalg.norm(q[2] - q[1])
    l3 = np.linalg.norm(q[3] - q[2]); l4 = np.linalg.norm(q[0] - q[3])
    long_ = max((l1 + l3) / 2, (l2 + l4) / 2)
    short = max(min((l1 + l3) / 2, (l2 + l4) / 2), 1e-6)
    return long_ / short


def qarea(q):
    return abs(cv2.contourArea(np.asarray(q, np.float32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", default="1")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(D, "task061", "diag_v1.json"))
    a = ap.parse_args()
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    T = json.load(open(os.path.join(D, "tracks_v2.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    vid = a.vid
    old = T[vid]; n = int(old["n"])
    meta = M[vid]; W0, H0 = float(meta["W"]), float(meta["H"]); fps = float(meta["fps"] or 30)
    W = OUTW; H = int(round(H0 * W / W0 / 2.0)) * 2
    gt_by_frame = {}
    for fid, g in GT.items():
        if fid.startswith("v%04d_f" % int(vid)):
            gt_by_frame[int(fid.split("_f")[1])] = np.asarray(g, float).reshape(4, 2)
    from ultralytics import YOLO
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
    ks = sorted(set([int(round(i * (n - 1) / (a.n - 1))) for i in range(a.n)]) | set(gt_by_frame))
    rows = {}
    for k in ks:
        q0 = old["frames"].get(str(k))
        if q0 is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=5)[0]
        row = dict(k=k, sec=round(k / fps, 1))
        if pred.masks is None or len(pred.masks.data) == 0:
            row["no_mask"] = 1
            rows[k] = row
            continue
        ms = pred.masks.data.cpu().numpy()
        areas = [float((x > 0.5).sum()) for x in ms]
        j = int(np.argmax(areas))
        mk = (cv2.resize(ms[j].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
        conf = float(pred.boxes.conf[j]) if pred.boxes is not None and len(pred.boxes.conf) > j else None
        ys, xs = np.where(mk > 0)
        row.update(n_mask=int(len(ms)), conf=round(conf, 3) if conf is not None else None,
                   mask_area=int(mk.sum()),
                   bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
        q1, info = EF.edgefit(mk.astype(np.float32), np.asarray(q0, float), W, H)
        if q1 is None:
            row.update(fit=None, why=info.get("why"))
            rows[k] = row; continue
        qa = qarea(q1)
        row.update(fit=np.round(q1, 1).tolist(), nk=info.get("nk"),
                   aspect=round(qaspect(q1), 2), quad_area=int(qa),
                   quad_div_mask=round(qa / max(int(mk.sum()), 1), 3))
        if k in gt_by_frame:
            g = gt_by_frame[k]
            best = None
            for rev in (False, True):
                gg = g[::-1] if rev else g
                for s in range(4):
                    cc = np.roll(gg, s, axis=0)
                    e = np.linalg.norm(q1 - cc, axis=1)
                    if best is None or e.mean() < best[0]:
                        best = (float(e.mean()), e)
            row["gt_err_pctW"] = round(100.0 * best[0] / W, 1)
            row["per_corner_px"] = [round(float(x), 0) for x in best[1]]
            row["gt_aspect"] = round(qaspect(g), 2)
            row["gt_area"] = int(qarea(g))
            row["mask_over_gt"] = round(int(mk.sum()) / max(int(qarea(g)), 1), 2)
        rows[k] = row
    cap.release()
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)
    print("%-6s %4s %5s %7s %6s %6s %6s %s" % ("帧", "秒", "conf", "掩膜面积", "宽高比", "四角/掩膜", "边支点", "备注"))
    for k in sorted(rows):
        r = rows[k]
        if r.get("no_mask"):
            print("%-6d %4.0f   无掩膜" % (k, r["sec"])); continue
        note = ""
        if "gt_err_pctW" in r:
            note = "真值误差 %.1f%% 逐角 %s  GT宽高比 %.2f 掩膜/GT %.2f" % (
                r["gt_err_pctW"], r["per_corner_px"], r["gt_aspect"], r["mask_over_gt"])
        print("%-6d %4.0f %5s %7d %6s %6s %-12s %s" % (
            k, r["sec"], r["conf"], r["mask_area"], r.get("aspect", "-"),
            r.get("quad_div_mask", "-"), str(r.get("nk", r.get("why"))), note))


if __name__ == "__main__":
    main()
