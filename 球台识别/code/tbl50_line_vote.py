# -*- coding: utf-8 -*-
"""050：整段白线投票 —— 遮挡帧靠「其他帧」补，不靠单帧硬猜。

单帧白线法不稳（v8 右边被人挡住就挑到地板缝；v9 近景挑到桌沿）。
但同一段视频里人是在动的、台子不动：把几十帧各自的白线四角对齐后取中位，
被挡住的那条边会被「没挡住的那些帧」拉回正确位置。

用法
  python tbl50_line_vote.py --vid 8 --n 24 --out /gemini/data-1/tbl50_human/vote_v8.jpg
输出：中位四角 + 和 GT 的误差 + 叠加图（绿=旧框 黄=投票 洋红=GT）
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl50_line_quad as LQ  # noqa: E402
from tbl56_calib import pose_from_quad  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"


def longest(q):
    return max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))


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


def corner_err(q, g):
    q = np.asarray(q, float).reshape(4, 2)
    g = np.asarray(g, float).reshape(4, 2)
    bq = pair_to(q, g)
    return 100.0 * float(np.mean(np.linalg.norm(bq - g, axis=1))) / max(longest(g), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--minlen", type=float, default=40)
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    T = json.load(open(os.path.join(D, "tracks_stab.json"), encoding="utf-8"))
    T = T.get("videos", T)
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    v = T[a.vid]
    frames = v["frames"]
    n = int(v["n"])
    cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % a.vid))
    W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    W = 960
    H = int(round(H0 * W / W0 / 2.0)) * 2
    ks = np.linspace(0, n - 1, a.n).astype(int)
    got, info_all = [], []
    for k in ks:
        q0 = frames.get(str(int(k)))
        if q0 is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(k) - 1, 0))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        segs = LQ.lsd_segs(gray, a.minlen)
        q1, info = LQ.refine(q0, segs, W, H)
        if q1 is None:
            info_all.append((int(k), None, info.get("reason")))
            continue
        got.append((k, np.asarray(q1, float)))
        info_all.append((int(k), 1, info.get("ratio")))
    cap.release()
    print("采样 %d 帧，白线成功 %d 帧" % (len(ks), len(got)))
    if len(got) < 5:
        print("成功太少，放弃：", [x[2] for x in info_all][:10])
        return
    ref = got[0][1]
    Qs = np.array([pair_to(q, ref) for _k, q in got])
    med = np.median(Qs, axis=0)
    # 用中位四角反查 f/位姿，看自洽性
    po = pose_from_quad(med, W, H)
    print("中位四角:", [[round(x, 1) for x in p] for p in med])
    print("PnP:", "拒绝" if po is None else "f=%.0f err=%.2f camZ=%.2f" % (po["f"], po["err_corner"], po["cam_z"]))
    # 和 GT 比（该段所有标注帧）
    for fid, g in GT.items():
        if int(fid[1:].split("_f")[0]) != int(a.vid):
            continue
        fno = int(fid.split("_f")[1])
        q0 = frames.get(str(fno))
        print("%s  旧框 %.1f%%  投票框 %.1f%%" % (fid, corner_err(q0, g), corner_err(med, g)))
    if a.out:
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % a.vid))
        mid = int(n // 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, fr = cap.read()
        cap.release()
        if ok:
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            cv2.polylines(fr, [np.asarray(frames[str(mid)], np.int32).reshape(-1, 1, 2)], True, (60, 200, 60), 2)
            cv2.polylines(fr, [med.astype(np.int32).reshape(-1, 1, 2)], True, (0, 220, 255), 2)
            for p in med:
                cv2.circle(fr, (int(p[0]), int(p[1])), 4, (0, 0, 255), -1)
            for fid, g in GT.items():
                if int(fid[1:].split("_f")[0]) == int(a.vid):
                    cv2.polylines(fr, [np.asarray(g, np.int32).reshape(-1, 1, 2)], True, (255, 0, 255), 2)
            cv2.putText(fr, "v%s  green=old yellow=vote magenta=gt" % a.vid, (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(a.out, fr)
            print("写出", a.out)
    if a.json:
        json.dump(dict(vid=a.vid, n=n, ok=bool(po), Q=med.round(2).tolist(),
                       ratio=None if po is None else po["a"], f=None if po is None else po["f"],
                       samples=len(got)), open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
