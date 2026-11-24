# -*- coding: utf-8 -*-
"""050：用「白线亮脊精配准」救四角（044 的给定粗定位→精配准）。

为什么走这条
----
终版四角是「分割掩膜 → minAreaRect → PnP」出来的。掩膜被球网切断/被人体遮挡时，
最小外接矩形会内缩（v8 实测：上边比真实台边短 30px），四角中位误差 16%。
白线是画面里最强的亮脊，跟掩膜无关。044 已证明：给定粗定位（±3% 台长），
亮脊精配准能把边残差压到 0.1–1.5px。

做法
----
对每个真值帧：读原视频该帧 → 缩 960 → 以 tracks_stab 的四角为初值 →
tbl44_pipeline.refine_from_quad（撒 10 个候选，覆盖 ±coarse% 台长）→ 新四角 → 与 GT 比。

用法
  python tbl50_ridge_refine.py --vids 8,9 --limit 4      # 先看几帧
  python tbl50_ridge_refine.py --out /tmp/ridge.json     # 全量
输出
  {frame_id: {q0, q1, e0, e1, conf, white, disagree, took}}
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl44_geom as G          # noqa: E402
import tbl44_pipeline as P      # noqa: E402

D = "/gemini/data-1/tbl50_human"
VID = "/gemini/data-1/videos"
OUTW = 960


def longest(q):
    return max(float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4))


def corner_err(q, g):
    """4 起点 × 2 绕向最优配对后的平均角点距离 / 参考最长边（%）。"""
    best = None
    for rev in (False, True):
        gg = g[::-1] if rev else g
        for s in range(4):
            d = float(np.mean(np.linalg.norm(q - np.roll(gg, s, axis=0), axis=1)))
            if best is None or d < best:
                best = d
    return 100.0 * best / max(longest(g), 1e-6)


def read_frame(cap, idx, W, H):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(idx) - 1, 0))
    ok, fr = cap.read()
    if not ok:
        return None
    fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default=os.path.join(D, "tracks_stab.json"))
    ap.add_argument("--gt", default=os.path.join(D, "gt_quad.json"))
    ap.add_argument("--vids", default="")
    ap.add_argument("--limit", type=int, default=0, help="每段最多几帧")
    ap.add_argument("--coarse", type=float, default=0.06, help="初值不确定度（台长比例）")
    ap.add_argument("--n-coarse", type=int, default=8)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_human/ridge_refine.json")
    a = ap.parse_args()

    T = json.load(open(a.tracks, encoding="utf-8"))
    T = T.get("videos", T)
    GT = json.load(open(a.gt, encoding="utf-8"))
    META = {str(r["video_id"]): r for r in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    only = set(x.strip() for x in a.vids.split(",") if x.strip())

    # 按视频归组
    jobs = {}
    for fid in GT:
        vtxt, fno = fid[1:].split("_f")
        vid = str(int(vtxt))          # v0008 → 8（轨迹/视频都用不带前导零的 id）
        if only and vid not in only:
            continue
        jobs.setdefault(vid, []).append((fid, int(fno)))
    res = {}
    t0 = time.time()
    for vid, items in sorted(jobs.items(), key=lambda kv: int(kv[0])):
        if vid not in T or not T[vid].get("ok"):
            continue
        frames = T[vid]["frames"]
        items.sort(key=lambda x: x[1])
        if a.limit:
            items = items[:a.limit]
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            print("v%s 打不开" % vid, flush=True)
            continue
        W = OUTW
        H = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * W / cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 2.0)) * 2
        for fid, fno in items:
            q0 = frames.get(str(fno))
            g = GT[fid]
            if q0 is None:
                continue
            q0 = np.asarray(q0, float).reshape(4, 2)
            g = np.asarray(g, float).reshape(4, 2)
            # GT 与 q0 同是 960 空间；视频缩到 960
            gray = read_frame(cap, fno, W, H)
            if gray is None:
                continue
            ts = time.time()
            try:
                q1, pose, info, f = P.refine_from_quad(
                    [gray], q0, None, multi=False, use_bg="auto",
                    verify_ridge=True, coarse_rel=a.coarse, n_coarse=a.n_coarse)
            except Exception as e:
                print("  %s 精配准异常 %s" % (fid, e), flush=True)
                continue
            dt = time.time() - ts
            if q1 is None:
                res[fid] = dict(vid=vid, ok=False, e0=round(corner_err(q0, g), 2), took=round(dt, 1))
                print("%s 失败 e0=%.1f%%" % (fid, res[fid]["e0"]), flush=True)
                continue
            q1 = np.asarray(q1, float).reshape(4, 2)
            if q1.max() < 1.5 * W and W != 960:
                q1 = q1  # 已经是 960 空间
            e0, e1 = corner_err(q0, g), corner_err(q1, g)
            res[fid] = dict(vid=vid, ok=True, e0=round(e0, 2), e1=round(e1, 2),
                            f=round(float(f), 1), conf=info.get("conf"),
                            white=round(float(info.get("white_score") or 0), 3),
                            disagree=round(float(info.get("disagree") or 0), 2),
                            q1=[[round(float(x), 1) for x in p] for p in q1], took=round(dt, 1))
            print("%s  %.1f%% → %.1f%%  conf=%s white=%.2f  %.1fs"
                  % (fid, e0, e1, info.get("conf"), float(info.get("white_score") or 0), dt), flush=True)
        cap.release()
    ok = [r for r in res.values() if r.get("ok")]
    if ok:
        e0 = sorted(r["e0"] for r in ok)
        e1 = sorted(r["e1"] for r in ok)
        def q(a, p):
            return a[int(p * (len(a) - 1))]
        print("\n帧 %d ｜ 精修前 中位 %.1f%% p90 %.1f%% ｜ 精修后 中位 %.1f%% p90 %.1f%% ｜ 变好 %d/%d ｜ 全≤5%% %d→%d"
              % (len(ok), np.median(e0), q(e0, .9), np.median(e1), q(e1, .9),
                 sum(1 for r in ok if r["e1"] < r["e0"]), len(ok),
                 sum(1 for x in e0 if x <= 5), sum(1 for x in e1 if x <= 5)))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出 %s ｜ 用时 %.0fs" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
