# -*- coding: utf-8 -*-
"""任务-050 第七步：**留出帧**验证——把定稿四角画到没参与求解的帧上，量它离白线多远。

为什么要有这一步
----------------
时间线里的位姿是在某几帧上解出来的。要让「贴着视频」这句话站得住，必须在**没参与求解的帧**
上再量一次：沿四条边找「白带→台面」的下降沿，看它离投影线几个像素。

指标（全部是像素，直接可读）：
  med   ：|残差| 中位（越小越贴）
  p90   ：90 分位（怕被球网/人挡住）
  hit   ：找到有效白线边缘的采样点占比（证据覆盖率，低了说明这帧本来就看不到白线）
  n     ：参与统计的采样点总数

服务器上跑（视频在服务器）：
  python tbl50_holdout.py --tl /gemini/data-1/tbl50_track/final.json --n 8
"""
import argparse
import json
import os

import cv2
import numpy as np

import tbl44_geom as G

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tl", default="/gemini/data-1/tbl50_track/final.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_track/holdout.json")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.tl, encoding="utf-8"))
    # 兼容两种输入：
    #   ① final.json（有 timeline，每帧自己的四角）
    #   ② quads_*.json（每场一个四角，全帧共用）—— 角点模型就是这种
    single = not any(r.get("timeline") for r in rows if r.get("ok"))
    out = []
    for r in rows:
        if not r.get("ok"):
            continue
        if not single and not r.get("timeline"):
            continue
        sk = r["sk"]
        v = idx.get(sk, {})
        vp = os.path.join(VIDEOS, "v%s.mp4" % v.get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        if single:
            # 每场一个四角：先按视频分辨率换算，再取全片均匀帧
            cap0 = cv2.VideoCapture(vp)
            vw = cap0.get(cv2.CAP_PROP_FRAME_WIDTH)
            nfr = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT))
            cap0.release()
            q960 = np.asarray(r["quad"], float)
            s_f = float(vw) / float(r.get("W") or 960)
            # 角点模型（和 OpenTT 标定一样）给的是「台面外沿」；044 的边缘检测找的是
            # 「白带→台面」的下降沿，也就是**白线内沿**。不换算就白带半个线宽的系统偏差。
            q_use = q960
            try:
                cap0 = cv2.VideoCapture(vp)
                cap0.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok0, fr0 = cap0.read()
                cap0.release()
                if ok0:
                    g0 = cv2.cvtColor(cv2.resize(fr0, (960, 540)), cv2.COLOR_BGR2GRAY)
                    ff = G.fit_pose_f(g0, q960, 960, 540)
                    f0 = (ff or {}).get("f") or G.focal_from_quad(q960, 960, 540)
                    pose = G.pose_from_quad(q960, f0, 960, 540, G.L_TABLE, G.W_TABLE) \
                        if f0 else None
                    if pose is not None:
                        q_use = G.project_rect(pose, f0, 960, 540, G.L_INNER, G.W_INNER)
            except Exception as e:
                print("%-26s 内外沿换算失败(%s)，按外沿量" % (sk, str(e)[:40]), flush=True)
            q_vid = q_use * s_f
            picks = [dict(f=int(t), quad=q_vid.tolist())
                     for t in np.linspace(int(nfr * 0.08), int(nfr * 0.92), a.n)]
            tl = picks
        else:
            tl = r["timeline"]
            n = len(tl)
            # 均匀取 n 帧；跳过最早的 3 个采样点（可能与求解用的帧重合）
            picks = [tl[int(round(k))] for k in np.linspace(min(3, n - 1), n - 1, a.n)]
        cap = cv2.VideoCapture(vp)
        ds, ws = [], []
        for e in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(e["f"]))
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            q = np.asarray(e["quad"], float)
            d, w, diag = G.edge_residuals(g, q, search=6.0, step=0.5,
                                          n_per_edge=28, min_contrast=6.0)
            if len(d) == 0:
                continue
            m = w > 0
            if m.sum() >= 8:
                ds.append(np.abs(d[m]))
                ws.append(float(m.mean()))
        cap.release()
        if not ds:
            out.append(dict(sk=sk, ok=False, reason="留出帧上没有可比的白线边缘"))
            print("%-26s 留出帧无白线证据" % sk, flush=True)
            continue
        d = np.concatenate(ds)
        rec = dict(sk=sk, ok=True, kind=r.get("kind"), mode=r.get("mode"),
                   res_med=r.get("res_med"), n=int(len(d)),
                   med=float(np.median(d)), p90=float(np.percentile(d, 90)),
                   hit=float(np.mean(ws)), n_frames=len(ds))
        out.append(rec)
        print("%-26s %-6s %-12s 残差中位 %5.2f px  p90 %5.2f  hit %.2f  (%d 帧)"
              % (sk, rec["kind"], rec["mode"], rec["med"], rec["p90"], rec["hit"],
                 rec["n_frames"]), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in out if r.get("ok")]
    if ok:
        good = [r for r in ok if r["med"] <= 1.5 and r["hit"] >= 0.5]
        print()
        print("留出帧汇总：%d/%d 场 残差中位 ≤1.5px 且证据覆盖 ≥0.5" % (len(good), len(ok)))
        for k in ("fixed", "moving"):
            sub = [r for r in ok if r["kind"] == k]
            g2 = [r for r in sub if r["med"] <= 1.5 and r["hit"] >= 0.5]
            if sub:
                print("  %-7s %d/%d 场达标，残差中位 %.2f px"
                      % (k, len(g2), len(sub), float(np.median([r["med"] for r in sub]))))
    print("HOLDOUT_OK → %s" % a.out)


if __name__ == "__main__":
    main()
