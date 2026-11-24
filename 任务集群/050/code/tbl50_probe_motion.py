# -*- coding: utf-8 -*-
"""任务-050 第九轮 探针：**这个场次到底能不能任意抽帧**。

发现（11-18）
-------------
`final.json` 里 20 个场次 timeline 的四角**逐帧完全相同**（偏离中位 0.00px）——
044 位姿是每场解一个、全片共用。所以「固定/移动机位」这个标签不能直接决定能否任意抽帧：
真正该问的是「整段视频里球台边缘是否一直落在同一个四角上」。

判据（宽搜索 + 只要有白线证据就算）
--------------------------------
对候选帧用该场四角做 `edge_residuals(search=20)`：
  - 相机若真的动了，投影线会整体偏离白线 >20px，边缘在窗口里找不到 → hit 掉到 0；
  - 相机没动但这一帧被球员挡住 → hit 也会掉，但 |残差| 仍小；这种帧**可以用**
    （四角标签不受遮挡影响，遮挡反而是我们需要的难样本）。
所以 PASS 规则 = hit ≥ 0.25 且 |残差中位| ≤ 2.5px；hit 低但残差小的记作"遮挡帧"，也算 PASS。

用法（服务器，CPU，不占卡）：
  /gemini/code/envs/tbl36/bin/python tbl50_probe_motion.py --n 40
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
    ap.add_argument("--final", default="/gemini/data-1/tbl50_track/final.json")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/probe_motion.json")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.final, encoding="utf-8"))
    out = []
    print("%-22s %-6s %5s %6s %6s %6s %6s" % ("场次", "kind", "帧", "PASS", "|残差|", "hit", "偏移"))
    print("-" * 72)
    for r in rows:
        if not r.get("ok") or not r.get("timeline"):
            continue
        sk = r["sk"]
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx.get(sk, {}).get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        q_vid = np.asarray(r["timeline"][0]["quad"], float)
        cap = cv2.VideoCapture(vp)
        vw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s = 960.0 / vw
        q = q_vid * s
        ts = np.linspace(int(nf * 0.03), int(nf * 0.97), a.n).astype(int)
        meds, hits, passed, shifts = [], [], 0, []
        for t in ts:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
            d, w, diag = G.edge_residuals(g, q, search=20.0, step=1.0,
                                          n_per_edge=28, min_contrast=4.0)
            if len(d) == 0:
                meds.append(99.0)
                hits.append(0.0)
                continue
            m = w > 0
            hit = float(m.mean())
            med = float(np.median(np.abs(d[m]))) if m.sum() >= 6 else 99.0
            meds.append(med)
            hits.append(hit)
            # 每帧的"整体偏移"：有符号残差中位（相机平移会表现为同号）
            shifts.append(float(np.median(d[m])) if m.sum() >= 6 else 0.0)
            if (hit >= 0.25 and med <= 2.5) or med <= 1.0:
                passed += 1
        cap.release()
        if not meds:
            continue
        rec = dict(sk=sk, kind=r.get("kind"), n=len(meds), pass_rate=passed / float(len(meds)),
                   med=float(np.median(meds)), hit=float(np.median(hits)),
                   shift=float(np.median(shifts)) if shifts else 0.0)
        out.append(rec)
        print("%-22s %-6s %5d %5.0f%% %6.2f %6.2f %6.2f"
              % (sk[:22], r.get("kind"), rec["n"], rec["pass_rate"] * 100,
                 rec["med"], rec["hit"], rec["shift"]))
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in out if r["pass_rate"] >= 0.8]
    print()
    print("可任意抽帧（PASS>=80%%）：%d/%d 场" % (len(ok), len(out)))
    print("PROBE_OK → %s" % a.out)


if __name__ == "__main__":
    main()
