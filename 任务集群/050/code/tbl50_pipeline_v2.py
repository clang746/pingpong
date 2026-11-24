# -*- coding: utf-8 -*-
"""050 新管线（v2）：逐帧掩膜 → 透视四边形 → 静止段取中位 → 出渲染用 tracks。

为什么这样
----------
已量：掩膜边界离组员画的线 1.09px（0.45% 台长），旧框却有 15%。问题是「取四边形」，
不是分割。v2 的 `quad_from_mask` 用「凸包按顺序分段拟合」（ordered）+ 「最差边的贴合度」
打分，在 7 个真值帧上把中位从 15.5% 压到 4.1%，7/7 变好。

本脚本把它铺到全 57 段：
  1. 每段均匀取 20 帧（不依赖真值）；
  2. 每帧：YOLO 掩膜 → quad_from_mask → (quad, edgeScore)；
  3. 静止机位：只保留 edgeScore 好的帧，四角取**逐点中位** → 全段一个 Q（用户要求：摄像头没动，框不该动）；
  4. 运动机位：逐帧 + 5 帧滑动中位 + 线性插值；
  5. edgeScore 中位 > 阈值的段标记 low_conf（宁缺毋滥，不挂框）。

输出 /gemini/data-1/tbl50_human/tracks_v2.json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--score-ok", type=float, default=6.0, help="边贴合度合格线（px, 960空间）")
    ap.add_argument("--score-bad", type=float, default=10.0, help="超过它判低置信")
    ap.add_argument("--out", default=os.path.join(D, "tracks_v2.json"))
    ap.add_argument("--report", default=os.path.join(D, "pipeline_v2_report.json"))
    ap.add_argument("--vids", default="")
    a = ap.parse_args()
    T = json.load(open(os.path.join(D, "tracks_stab.json"), encoding="utf-8"))
    T = T.get("videos", T)
    STILL = {}
    p = os.path.join(D, "stab_clean.json")
    if os.path.exists(p):
        STILL = {k: bool(v.get("still")) for k, v in json.load(open(p, encoding="utf-8")).items()}
    from ultralytics import YOLO
    model = YOLO(MODEL)
    only = set(x.strip() for x in a.vids.split(",") if x.strip())
    tracks, report = {}, {}
    for vid in sorted(T, key=int):
        if only and vid not in only:
            continue
        v = T[vid]
        if not v.get("ok") or not v.get("frames"):
            continue
        n = int(v.get("n") or 0)
        ks = [int(x) for x in np.linspace(0, n - 1, a.n)]
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        if not cap.isOpened():
            continue
        W0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        H0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        W = OUTW
        H = int(round(H0 * W / W0 / 2.0)) * 2
        got = []
        for k in ks:
            q0 = v["frames"].get(str(k))
            if q0 is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(k - 1, 0))
            ok, fr = cap.read()
            if not ok:
                continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            r = model.predict(fr, imgsz=960, conf=a.conf, verbose=False, device=0, max_det=3)[0]
            if r.masks is None or len(r.masks.data) == 0:
                continue
            ms = r.masks.data.cpu().numpy()
            # 面积最大 = 近处主台（用户口径）。质心匹配试过，v19 仍 19.5%（角点滑移，
            # 不是选错实例），反而引入 a/ar 变量名冲突，故回退。见 050 结果文件。
            areas = [float((x > 0.5).sum()) for x in ms]
            m = cv2.resize(ms[int(np.argmax(areas))].astype(np.float32), (W, H),
                           interpolation=cv2.INTER_LINEAR)
            q, sc, tag, info = MQ2.quad_from_mask(m, q0, W, H)
            if q is None:
                continue
            got.append(dict(k=k, q=np.asarray(q, float), sc=float(sc), tag=tag))
        cap.release()
        if not got:
            report[vid] = dict(ok=False, why="no quad")
            print("v%-3s 失败" % vid, flush=True)
            continue
        good = [g for g in got if g["sc"] <= a.score_ok]
        use = good if len(good) >= 4 else got
        ref = use[0]["q"]
        Qs = np.array([pair_to(g["q"], ref) for g in use])
        med_sc = float(np.median([g["sc"] for g in use]))
        still = STILL.get(vid, len(Qs) > 1 and float(np.max(np.linalg.norm(
            Qs - np.median(Qs, axis=0), axis=2))) < 0.02 * W)
        frames, show = {}, {}
        if still:
            Q = np.median(Qs, axis=0)
            for k in range(n):
                frames[str(k)] = np.round(Q, 1).tolist()
                show[str(k)] = 1
            mode = "freeze"
        else:
            # 逐帧：成功帧线性插值，再 5 点滑动中位
            seq = []
            kk = [g["k"] for g in use]
            for i, k in enumerate(range(n)):
                if k <= kk[0]:
                    seq.append(Qs[0])
                elif k >= kk[-1]:
                    seq.append(Qs[-1])
                else:
                    j = int(np.searchsorted(kk, k, side="right"))
                    k0, k1 = kk[j - 1], kk[j]
                    t = (k - k0) / max(k1 - k0, 1)
                    seq.append(Qs[j - 1] * (1 - t) + Qs[j] * t)
            seq = np.array(seq)
            sm = seq.copy()
            for i in range(n):
                lo, hi = max(0, i - 2), min(n, i + 3)
                sm[i] = np.median(seq[lo:hi], axis=0)
            for k in range(n):
                frames[str(k)] = np.round(sm[k], 1).tolist()
                show[str(k)] = 1
            mode = "track"
        conf = "高" if med_sc <= a.score_ok else ("中" if med_sc <= a.score_bad else "低")
        tracks[vid] = dict(ok=True, n=n, frozen=(mode == "freeze"), frames=frames, show=show,
                           edge_score=round(med_sc, 2), conf=conf, mode=mode,
                           n_used=len(use), n_sampled=len(ks))
        report[vid] = dict(ok=True, mode=mode, still=still, edge_score=round(med_sc, 2),
                           conf=conf, n_used=len(use), n_sampled=len(ks),
                           tags={t: sum(1 for g in use if g["tag"] == t) for t in set(g["tag"] for g in use)})
        print("v%-3s %s %-6s edgeScore %5.2fpx  conf=%s  用 %d/%d 帧"
              % (vid, "静止" if still else "运动", mode, med_sc, conf, len(use), len(ks)), flush=True)
    json.dump(tracks, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(report, open(a.report, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in report.values() if r.get("ok")]
    print("\n完成 %d 段 ｜ 高置信 %d、中 %d、低 %d ｜ 静止冻结 %d、逐帧 %d"
          % (len(ok), sum(1 for r in ok if r["conf"] == "高"), sum(1 for r in ok if r["conf"] == "中"),
             sum(1 for r in ok if r["conf"] == "低"),
             sum(1 for r in ok if r["mode"] == "freeze"), sum(1 for r in ok if r["mode"] == "track")))
    print("写出", a.out)


if __name__ == "__main__":
    main()
