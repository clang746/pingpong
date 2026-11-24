# -*- coding: utf-8 -*-
"""任务-061 模型 H（第二版）：按时间采样 + 鲁棒平滑轨迹。

第一版（tbl69_h.py）用 Catmull-Rom 过所有锚点，v19 上炸了：
f1869 从 M 的 5.2% 掉到 22.4% —— 因为 v19 只有 61/337 个采样点过证据门，
里面还混着错点，曲线必须穿过每个点，一个坏点就把整段甩出去。

本版改成「拟合」而不是「穿过」：
  1. 采样按时间等间隔（--step 秒），与段长无关；
  2. 每个坐标用三次平滑样条拟合（UnivariateSpline），平滑量按「锚点噪声 σ≈0.6% 画面宽」给；
  3. IRLS 两轮：残差 > 3σ 的锚点直接判为坏点剔除，再拟合 —— 坏点不参与；
  4. 首尾锚点之外保持常值，不外推；
  5. 显示：距最近**保留下来**的锚点 ≤ max-gap 秒。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.interpolate import UnivariateSpline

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


def robust_fit(kk, Qs, n, W, sigma_frac=0.006, rounds=2):
    """对 8 个坐标各拟合一条平滑样条；IRLS 剔除坏锚点。返回 (每帧四角, 保留掩码)。"""
    kk = np.asarray(kk, float)
    Y = Qs.reshape(len(Qs), -1)                      # (m, 8)
    m = len(kk)
    keep = np.ones(m, bool)
    if m < 4:
        # 点太少：线性插值，首尾常值
        out = np.zeros((n, 8))
        for d in range(8):
            out[:, d] = np.interp(np.arange(n), kk, Y[:, d])
        return out.reshape(n, 4, 2), keep
    sigma = sigma_frac * W
    s = m * sigma ** 2
    for _ in range(rounds):
        kk_k, Y_k = kk[keep], Y[keep]
        if len(kk_k) < 4:
            break
        pred = np.zeros((m, 8))
        for d in range(8):
            sp = UnivariateSpline(kk_k, Y_k[:, d], k=3, s=s)
            pred[:, d] = sp(np.clip(kk, kk_k[0], kk_k[-1]))
        resid = np.linalg.norm((Y - pred).reshape(m, 4, 2), axis=2).mean(1)
        new_keep = resid <= 3.0 * sigma * np.sqrt(2)
        if new_keep.sum() < 4 or (new_keep == keep).all():
            break
        keep = new_keep
    kk_k, Y_k = kk[keep], Y[keep]
    t = np.clip(np.arange(n), kk_k[0], kk_k[-1])
    out = np.zeros((n, 8))
    for d in range(8):
        sp = UnivariateSpline(kk_k, Y_k[:, d], k=3, s=s)
        out[:, d] = sp(t)
    out = np.clip(out, -0.2 * W, 1.2 * W)
    return out.reshape(n, 4, 2), keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--cover-min", type=float, default=0.80)
    ap.add_argument("--spill-max", type=float, default=0.25)
    ap.add_argument("--corners-min", type=int, default=1)
    ap.add_argument("--max-gap-sec", type=float, default=4.0)
    ap.add_argument("--anchor-cover", type=float, default=0.55)
    ap.add_argument("--anchor-spill", type=float, default=0.45)
    ap.add_argument("--sigma", type=float, default=0.006, help="锚点噪声（占画面宽）")
    ap.add_argument("--device", default="0", help="0=GPU，cpu=CPU")
    ap.add_argument("--vids", default="")
    ap.add_argument("--anchors", default="", help="把采样锚点另存一份，便于离线重拟合")
    ap.add_argument("--out", default=os.path.join(D, "task061", "tracks_H2.json"))
    ap.add_argument("--report", default=os.path.join(D, "task061", "report_H2.json"))
    a = ap.parse_args()

    T = json.load(open(os.path.join(D, "tracks_v2.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    from ultralytics import YOLO
    model = YOLO(MODEL)
    tracks, report, AN = {}, {}, {}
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
        got = []
        for k in ks:
            q0 = old["frames"].get(str(k))
            if q0 is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            pred = model.predict(fr, imgsz=960, conf=0.10, verbose=False, device=a.device, max_det=3)[0]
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
            # 锚点用宽门（拟合用），显示用严门（strict）——两件事分开
            if ev["cover"] < a.anchor_cover or ev["spill"] > a.anchor_spill or ev["corners_n"] < 1:
                continue
            strict = int(ev["cover"] >= a.cover_min and ev["spill"] <= a.spill_max
                         and ev["corners_n"] >= a.corners_min)
            got.append(dict(k=k, q=np.asarray(q1, float), strict=strict))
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
        if a.anchors:
            AN[vid] = dict(n=n, fps=fps, k=[int(x) for x in kk],
                           q=[np.round(x, 1).tolist() for x in Qs],
                           strict=[int(g["strict"]) for g in got])
        seq, keep = robust_fit(kk, Qs, n, W, a.sigma)
        kk_k = [kk[i] for i in range(len(kk)) if keep[i]]
        frames, show = {}, {}
        for k in range(n):
            frames[str(k)] = np.round(seq[k], 1).tolist()
            gap = min(abs(k - o) / fps for o in kk_k)
            show[str(k)] = 1 if gap <= a.max_gap_sec else 0
        tracks[vid] = dict(ok=True, n=n, frames=frames, show=show, mode="fit")
        pct = 100.0 * sum(show.values()) / n
        report[vid] = dict(n_acc=int(keep.sum()), n_samp=len(ks), n_drop=int((~keep).sum()),
                           show_pct=round(pct, 1), max_gap=round(max(min(abs(k - o) / fps for o in kk_k)
                                                                    for k in range(n)), 1))
        if a.anchors:
            json.dump(AN, open(a.anchors, "w", encoding="utf-8"), ensure_ascii=False)
        print("v%-3s 有证据 %d/%d 保留 %d 剔除 %d 画框 %.0f%%"
              % (vid, len(kk), len(ks), int(keep.sum()), int((~keep).sum()), pct), flush=True)
    if a.anchors:
        json.dump(AN, open(a.anchors, "w", encoding="utf-8"), ensure_ascii=False)
        print("锚点写出", a.anchors, len(AN), "段")
    json.dump(tracks, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(report, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out, len(tracks), "段")


if __name__ == "__main__":
    main()
