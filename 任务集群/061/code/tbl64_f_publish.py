# -*- coding: utf-8 -*-
"""任务-061 模型 F 发布：060 的 20 点采样 + 弱边帧换成「矩形位姿」四角。

与 060 唯一差别：某采样点 edgefit 的最小边支持点 < 10（弱边）时，用
tbl62_f.solve()（焦距以 056 标定为中值、±25% 有界，矩形 2.74×1.525 精确尺寸）
重解位姿；只有它的点-线 RMS 明显更好（<0.75×edgefit）才替换。
显示门槛、静止冻结、插值、平滑都与 060 完全一致，保证只差「角点」一个变量。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl60_edgefit as EF      # noqa: E402
import tbl62_f as F62           # noqa: E402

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
    return dict(cover=qi / max(qa, 1), spill=1 - qi / max(ma, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cover-min", type=float, default=0.80)
    ap.add_argument("--spill-max", type=float, default=0.25)
    ap.add_argument("--max-gap-sec", type=float, default=12.0)
    ap.add_argument("--fcal", default=os.path.join(D, "task061", "f_calib.json"))
    ap.add_argument("--vids", default="")
    ap.add_argument("--out", default=os.path.join(D, "task061", "tracks_F.json"))
    ap.add_argument("--report", default=os.path.join(D, "task061", "report_F.json"))
    a = ap.parse_args()

    FC = json.load(open(a.fcal, encoding="utf-8"))
    T = json.load(open(os.path.join(D, "tracks_v2.json"), encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    STILL = {k: bool(v.get("still")) for k, v in
             json.load(open(os.path.join(D, "stab_clean.json"), encoding="utf-8")).items()}
    ledger = {}
    p = os.path.join(D, "task060", "v19_cover.json")
    if os.path.exists(p):
        L = json.load(open(p))
        over = [r["idx"] for r in L["rows"] if r.get("cover") is not None
                and r["cover"] >= a.cover_min and r["spill"] <= a.spill_max
                and r.get("corners_in_n", 0) >= 1]
        ledger[str(L["video"])] = over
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
        ks = [int(round(i * (n - 1) / float(a.n - 1))) for i in range(a.n)]
        f_cal = float(FC[vid]["f960"]) if vid in FC else None
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            continue
        got, ninj = [], 0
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
            nk = info.get("nk", [20] * 4)
            if f_cal and min(nk) < 10:
                pts = F62.edge_points((m > 0.5).astype(np.float32), q1, W, H)
                sol = F62.solve(q1, pts, f_cal, W, H)
                if sol is not None:
                    cst, Q, s, _ = sol
                    base = float(np.median([r for r in info.get("edge_res", [cst])]))
                    if cst < 0.75 * max(base, 0.5):
                        q1 = np.asarray(Q, float); ninj += 1
            mb = (m > 0.5).astype(np.uint8)
            ev = evidence(mb, q1, H)
            if ev["cover"] < a.cover_min or ev["spill"] > a.spill_max:
                continue
            ol = ledger.get(vid, [])
            if ol and min(abs(k - o) / fps for o in ol) > a.max_gap_sec:
                continue
            got.append(dict(k=k, q=np.asarray(q1, float), ev=ev))
        cap.release()
        if not got:
            tracks[vid] = dict(ok=True, n=n, frames=old["frames"],
                               show={k: 0 for k in old["show"]}, mode="noshow")
            report[vid] = dict(n_got=0, n=len(ks), show_pct=0, ninj=0)
            print("v%-3s 无有效观测，整段隐藏" % vid, flush=True)
            continue
        ref = got[0]["q"]
        Qs = np.array([pair_to(g["q"], ref) for g in got])
        still = STILL.get(vid, len(Qs) > 1 and float(np.max(np.linalg.norm(
            Qs - np.median(Qs, axis=0), axis=2))) < 0.02 * W)
        frames, show = {}, {}
        if still:
            Q = np.median(Qs, axis=0)
            for k in range(n):
                frames[str(k)] = np.round(Q, 1).tolist(); show[str(k)] = 1
            mode = "freeze"
        else:
            kk = [g["k"] for g in got]
            seq = []
            for k in range(n):
                if k <= kk[0]:
                    seq.append(Qs[0])
                elif k >= kk[-1]:
                    seq.append(Qs[-1])
                else:
                    j = int(np.searchsorted(kk, k, side="right"))
                    t = (k - kk[j - 1]) / max(kk[j] - kk[j - 1], 1)
                    seq.append(Qs[j - 1] * (1 - t) + Qs[j] * t)
            seq = np.array(seq)
            sm = np.array([np.median(seq[max(0, i - 2):min(n, i + 3)], axis=0) for i in range(n)])
            for k in range(n):
                frames[str(k)] = np.round(sm[k], 1).tolist()
                show[str(k)] = 1
            ol = ledger.get(vid, [])
            if ol:
                for k in range(n):
                    if min(abs(k - o) / fps for o in ol) > a.max_gap_sec:
                        show[str(k)] = 0
            mode = "track"
        tracks[vid] = dict(ok=True, n=n, frames=frames, show=show, mode=mode)
        report[vid] = dict(n_got=len(got), n=len(ks), show_pct=100.0, mode=mode, ninj=ninj)
        print("v%-3s %s 有效 %d/%d 换角 %d" % (vid, mode, len(got), len(ks), ninj), flush=True)
    json.dump(tracks, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(report, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out, len(tracks), "段；总换角", sum(r.get("ninj", 0) for r in report.values()))


if __name__ == "__main__":
    main()
