# -*- coding: utf-8 -*-
"""任务-050 续单 · 邻帧补救：报警之后用前后时刻的台子顶上去，能恢复几帧、又带错几帧。

做法：对每一帧，取同视频 t−k 的四角（`tracks_all.json`），用独立对应点（ORB）估的单应
映射到当前帧，作为「替代预测」；用同一把 frame_err 与主模型预测比。
再按 B 的报警阈值分组，看补救在「报警帧」上的收益/代价。

用法：
  /gemini/code/envs/zs10/bin/python tbl50_rescue.py [--k 15]
"""
import argparse
import json
import os

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human_all"
T = "/gemini/data-1/tbl50_human/tracks_all.json"
VID = "/gemini/data-1/videos"
OUT = os.path.join(A, "rescue.json")


def gray_at(cap, fno, width=960):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fno))
    ok, im = cap.read()
    if not ok:
        return None
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if g.shape[1] != width:
        g = cv2.resize(g, (width, int(round(g.shape[0] * width / g.shape[1]))))
    return g


def homography(g0, g1):
    orb = cv2.ORB_create(1500)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
        return None, 0.0
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(ms) < 15:
        return None, 0.0
    ms = sorted(ms, key=lambda m: m.distance)[:500]
    p0 = np.float32([k0[m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
    p1 = np.float32([k1[m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if H is None:
        return None, 0.0
    return H, float(mask.sum()) / len(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--thr", type=float, default=5.0, help="B 的报警阈值（shift_pct）")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    sys_path = "/gemini/code/zoo/tbl50"
    import sys
    sys.path.insert(0, sys_path)
    from tbl50_lineeval import frame_err

    labels = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    frames = json.load(open(os.path.join(A, "alarm_frames.json"), encoding="utf-8"))
    nb = json.load(open(os.path.join(A, "neighbor_shift.json"), encoding="utf-8"))
    tracks = json.load(open(T, encoding="utf-8"))
    main_pred = json.load(open(os.path.join(A, "pred_al40.json"), encoding="utf-8"))["frames"]

    rows = []
    for r in frames:
        fid = r["frame_id"]
        lab = labels.get(fid)
        if lab is None:
            continue
        vid = str(lab.get("video_id"))
        n = int(lab.get("frame_no", 0) or 0)
        tv = tracks.get(vid)
        if not tv or not tv.get("ok"):
            continue
        q_prev = tv["frames"].get(str(n - a.k)) or tv["frames"].get(str(n - a.k - 1))
        if q_prev is None:
            continue
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        g0, g1 = gray_at(cap, n - a.k), gray_at(cap, n)
        cap.release()
        if g0 is None or g1 is None:
            continue
        H, inl = homography(g0, g1)
        if H is None or inl < 0.5:
            continue
        alt = cv2.perspectiveTransform(np.asarray(q_prev, float).reshape(-1, 1, 2), H).reshape(-1, 2)
        e_alt, _, _ = frame_err(alt, lab["lines"])
        if e_alt is None:
            continue
        alarm = (nb.get(fid) or {}).get("shift_pct")
        rows.append(dict(frame_id=fid, err=r["err"], bad=r["bad"],
                         err_alt=round(float(e_alt), 2), alt_bad=bool(e_alt > 5.0),
                         shift=alarm, alarm=bool(alarm is not None and alarm > a.thr)))

    def tally(sub, tag):
        rec = sum(1 for x in sub if x["bad"] and not x["alt_bad"])
        hurt = sum(1 for x in sub if (not x["bad"]) and x["alt_bad"])
        keep = sum(1 for x in sub if not x["bad"] and not x["alt_bad"])
        print("  %-14s n=%2d  补救后：坏→好 %d、好→坏 %d、仍好 %d" % (tag, len(sub), rec, hurt, keep))
        for x in sub:
            if x["bad"] and not x["alt_bad"]:
                print("       恢复 %-20s %.1f%% → %.1f%%（shift %s）" % (x["frame_id"], x["err"], x["err_alt"], x["shift"]))
            if (not x["bad"]) and x["alt_bad"]:
                print("       带错 %-20s %.1f%% → %.1f%%（shift %s）" % (x["frame_id"], x["err"], x["err_alt"], x["shift"]))

    print("补救可用 %d/%d 帧（其余缺轨迹/缺补偿依据）" % (len(rows), len(frames)))
    tally(rows, "全部")
    tally([x for x in rows if x["alarm"]], "报警帧")
    tally([x for x in rows if not x["alarm"]], "未报警帧")
    json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("RESCUE_OK -> %s" % a.out)


if __name__ == "__main__":
    main()
