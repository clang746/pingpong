# -*- coding: utf-8 -*-
"""任务-061 模型 H：按时间等间隔采样 + 时序离群剔除 + 弧线插值。

用户 11-23 反馈：「I 感觉还不错，很多帧已经开始贴合台面四角了。但是有一些帧会漂移，
一般是摄像头开始移动的时候（上下晃动或者绕台水平转动）」。

原因（可算，不是猜）：
  I 档每段固定 60 个采样点 → 采样间隔 = 段长/60。短段约 1 秒，但 v19 长 336 秒就是
  **5.6 秒一个点**；点被证据门控剔掉时跨度再翻倍。摄像头一动，这 5.6 秒的真实轨迹是
  弧线/起伏，而插值是两点连直线 → 中间整段切内角，看起来就是「漂」。

本档只改采样与插值：
  1. 采样改成 --step 秒等间隔（默认 1.0 秒），与段长无关；
  2. 时序离群剔除：某点四角与前后邻点中位差 > jump% 画面宽 → 丢掉（多为瞬时滑移）；
  3. 插值改 Catmull-Rom（连续、有曲率），每坐标限幅 15% 防过冲；
  4. 显示仍按「距最近有证据点 ≤ max-gap 秒」，静止段仍整段冻结。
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


def pair_to(q, ref):
    best, bq = None, None
    for rev in (False, True):
        qq = q[::-1] if rev else q
        for s in range(4):
            c = np.roll(qq, s, axis=0)
            d = float(np.sum(np.linalg.norm(c - ref, axis=1)))
            if best is None or d < best:
                best, bq = d, c
    return bq


def evidence(mb, q, H, W=OUTW):
    qb = np.round(np.asarray(q, float).reshape(4, 2)).astype(np.int32)
    qm = np.zeros((H, W), np.uint8)
    cv2.fillPoly(qm, [qb], 1)
    qi = int((qm & mb).sum()); qa = int(qm.sum()); ma = int(mb.sum())
    near = cv2.dilate(mb, np.ones((9, 9), np.uint8)) > 0
    cin = [int(near[min(H - 1, max(0, y)), min(W - 1, max(0, x))]) for x, y in qb]
    return dict(cover=qi / max(qa, 1), spill=1 - qi / max(ma, 1), corners_n=sum(cin))


def catmull(Qs, kk, n, W):
    """Catmull-Rom 过所有锚点；每坐标限幅 15% 防过冲。"""
    m = len(Qs)
    if m == 1:
        return np.repeat(Qs[:1], n, axis=0)
    out = np.zeros((n, 4, 2))
    for k in range(n):
        if k <= kk[0]:
            out[k] = Qs[0]; continue
        if k >= kk[-1]:
            out[k] = Qs[-1]; continue
        j = int(np.searchsorted(kk, k, side="right")) - 1
        j = min(max(j, 0), m - 2)
        t = (k - kk[j]) / max(kk[j + 1] - kk[j], 1)
        p1, p2 = Qs[j], Qs[j + 1]
        p0 = Qs[j - 1] if j - 1 >= 0 else p1
        p3 = Qs[j + 2] if j + 2 < m else p2
        t2, t3 = t * t, t * t * t
        v = 0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                   + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        lo = np.minimum(p1, p2) - 0.15 * np.abs(p2 - p1) - 1e-9
        hi = np.maximum(p1, p2) + 0.15 * np.abs(p2 - p1) + 1e-9
        out[k] = np.clip(v, lo, hi)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=1.0, help="采样间隔（秒）")
    ap.add_argument("--cover-min", type=float, default=0.80)
    ap.add_argument("--spill-max", type=float, default=0.25)
    ap.add_argument("--corners-min", type=int, default=1)
    ap.add_argument("--jump", type=float, default=8.0, help="时序离群阈值（% 画面宽）")
    ap.add_argument("--max-gap-sec", type=float, default=3.0)
    ap.add_argument("--vids", default="")
    ap.add_argument("--out", default=os.path.join(D, "task061", "tracks_H.json"))
    ap.add_argument("--report", default=os.path.join(D, "task061", "report_H.json"))
    a = ap.parse_args()

    T = json.load(open(os.path.join(D, "tracks_v2.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    from ultralytics import YOLO
    model = YOLO(MODEL)
    tracks, report = {}, {}
    for vid in sorted(T, key=int):
        if only and vid not in only:
            continue
        old = T[vid]; n = int(old["n"])
        meta = M[vid]; W0, H0 = float(meta["W"]), float(meta["H"]); fps = float(meta["fps"] or 30)
        W = OUTW; H = int(round(H0 * W / W0 / 2.0)) * 2
        step = max(1, int(round(a.step * fps)))
        ks = list(range(0, n, step))
        if ks[-1] != n - 1:
            ks.append(n - 1)
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            continue
        got, nrej = [], 0
        for k in ks:
            q0 = old["frames"].get(str(k))
            if q0 is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=0, max_det=3)[0]
            if pred.masks is None or len(pred.masks.data) == 0:
                continue
            ms = pred.masks.data.cpu().numpy()
            areas = [float((x > 0.5).sum()) for x in ms]
            m = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                           interpolation=cv2.INTER_LINEAR)
            q1, info = EF.edgefit(m, np.asarray(q0, float), W, H)
            if q1 is None:
                continue
            ev = evidence((m > 0.5).astype(np.uint8), q1, H)
            if ev["cover"] < a.cover_min or ev["spill"] > a.spill_max or ev["corners_n"] < a.corners_min:
                continue
            got.append(dict(k=k, q=np.asarray(q1, float)))
        cap.release()
        if not got:
            tracks[vid] = dict(ok=True, n=n, frames=old["frames"],
                               show={k: 0 for k in old["show"]}, mode="noshow")
            report[vid] = dict(n_acc=0, n_samp=len(ks), show_pct=0)
            print("v%-3s 无有证据采样点，整段隐藏" % vid, flush=True)
            continue
        ref = got[0]["q"]
        Qs = np.array([pair_to(g["q"], ref) for g in got])
        kk = [g["k"] for g in got]
        # 时序离群剔除
        keep = []
        for i in range(len(Qs)):
            w = Qs[max(0, i - 1):min(len(Qs), i + 2)]
            med = np.median(w, axis=0)
            d = 100.0 * float(np.mean(np.linalg.norm(Qs[i] - med, axis=1))) / W
            if len(Qs) > 2 and d > a.jump:
                nrej += 1
                continue
            keep.append(i)
        if keep:
            Qs = Qs[keep]; kk = [kk[i] for i in keep]
        spread = 100.0 * float(np.max(np.linalg.norm(Qs - np.median(Qs, axis=0), axis=2))) / W
        frames, show = {}, {}
        if spread < 1.0:
            Q = np.median(Qs, axis=0)
            for k in range(n):
                frames[str(k)] = np.round(Q, 1).tolist(); show[str(k)] = 1
            mode = "freeze"
        else:
            seq = catmull(Qs, kk, n, W)
            for k in range(n):
                frames[str(k)] = np.round(seq[k], 1).tolist()
                gap = min(abs(k - o) / fps for o in kk)
                show[str(k)] = 1 if gap <= a.max_gap_sec else 0
            mode = "track"
        tracks[vid] = dict(ok=True, n=n, frames=frames, show=show, mode=mode)
        pct = 100.0 * sum(show.values()) / n
        report[vid] = dict(n_acc=len(kk), n_samp=len(ks), n_rej=nrej, show_pct=round(pct, 1),
                           mode=mode, spread=round(spread, 2))
        print("v%-3s %s 有证据 %d/%d 剔除 %d 画框 %.0f%% 抖动 %.2f%%宽"
              % (vid, mode, len(kk), len(ks), nrej, pct, spread), flush=True)
    json.dump(tracks, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(report, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out, len(tracks), "段")


if __name__ == "__main__":
    main()
