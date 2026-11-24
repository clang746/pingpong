# -*- coding: utf-8 -*-
"""050：白线法（LSD + 拟合 + 长宽比补边）在 99 个标注帧上的批量评测。

对照：现在的框（tracks_stab）vs 白线重定 vs 人工真值。
口径与 tbl50_corner_eval 一致：4 起点 × 2 绕向最优配对，平均角点距离 / 参考最长边。

用法
  python tbl50_line_eval.py --vids 8,9              # 先看两段
  python tbl50_line_eval.py --out ...json           # 全量
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl50_line_quad as LQ  # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"


def longest(q):
    return max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))


def corner_err(q, g):
    q = np.asarray(q, float).reshape(4, 2)
    g = np.asarray(g, float).reshape(4, 2)
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            d = float(np.mean(np.linalg.norm(q - np.roll(gg, s, axis=0), axis=1)))
            if best is None or d < best:
                best = d
    return 100.0 * best / max(longest(g), 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", default="")
    ap.add_argument("--minlen", type=float, default=40)
    ap.add_argument("--out", default=os.path.join(D, "line_eval.json"))
    ap.add_argument("--save-bad", type=int, default=0, help="把最差的 N 帧叠加图存下来")
    a = ap.parse_args()
    T = json.load(open(os.path.join(D, "tracks_stab.json"), encoding="utf-8"))
    T = T.get("videos", T)
    GT = json.load(open(os.path.join(D, "gt_quad.json"), encoding="utf-8"))
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    jobs = {}
    for fid in GT:
        vtxt, fno = fid[1:].split("_f")
        vid = str(int(vtxt))
        if only and vid not in only:
            continue
        jobs.setdefault(vid, []).append((fid, int(fno)))

    res, t0 = {}, time.time()
    for vid in sorted(jobs, key=int):
        if vid not in T or not T[vid].get("ok"):
            continue
        frames = T[vid]["frames"]
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            print("v%s 打不开" % vid, flush=True)
            continue
        W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        W = 960
        H = int(round(H0 * W / W0 / 2.0)) * 2
        for fid, fno in sorted(jobs[vid], key=lambda x: x[1]):
            q0 = frames.get(str(fno))
            if q0 is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(fno - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            segs = LQ.lsd_segs(gray, a.minlen)
            q1, info = LQ.refine(q0, segs, W, H)
            e0 = corner_err(q0, GT[fid])
            e1 = corner_err(q1, GT[fid]) if q1 is not None else None
            res[fid] = dict(vid=vid, fno=fno, e0=round(e0, 2),
                            e1=None if e1 is None else round(e1, 2),
                            ok=q1 is not None, reason=info.get("reason"),
                            nk=info.get("nk"), fixed=info.get("fixed"),
                            ratio=info.get("ratio_ok"))
            print("%s  %5.1f%% → %s  %s" % (fid, e0,
                  "-" if e1 is None else "%5.1f%%" % e1,
                  info.get("reason") or ("nk=%s fixed=%s" % (info.get("nk"), info.get("fixed")))), flush=True)
        cap.release()

    ok = [r for r in res.values() if r.get("e1") is not None]
    e0 = sorted(r["e0"] for r in ok)
    e1 = sorted(r["e1"] for r in ok)
    e0all = sorted(r["e0"] for r in res.values())
    def q(a, p):
        return a[int(p * (len(a) - 1))] if a else 0
    print("\n—— 有白线结果 %d/%d 帧 ——" % (len(ok), len(res)))
    print("精修前 中位 %.1f%%  p90 %.1f%%  ≤5%% %d" % (np.median(e0), q(e0, .9), sum(1 for x in e0 if x <= 5)))
    print("精修后 中位 %.1f%%  p90 %.1f%%  ≤5%% %d" % (np.median(e1), q(e1, .9), sum(1 for x in e1 if x <= 5)))
    print("变好 %d/%d  中位改善 %.1f 个百分点" % (sum(1 for r in ok if r["e1"] < r["e0"] - 0.5), len(ok),
                                          float(np.median(e0) - np.median(e1))))
    print("全量（含失败，失败按原样计）中位 %.1f%%" % np.median(e0all))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出 %s ｜ %.0fs" % (a.out, time.time() - t0))

    if a.save_bad:
        bad = sorted([r for r in ok if r["e1"] is not None], key=lambda r: -r["e1"])[:a.save_bad]
        print("最差：", [(r["vid"], r["fno"], r["e1"]) for r in bad])


if __name__ == "__main__":
    main()
