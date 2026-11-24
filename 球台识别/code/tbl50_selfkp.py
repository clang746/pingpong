# -*- coding: utf-8 -*-
"""任务-050 第八轮 第 1 步：把**我们自己场馆**的四角标签抽出来（前七轮一直缺的就是这个）。

为什么前七轮白干
----------------
训练集里我们场馆只有 6 场 × 40 帧 = 240 帧（占样本 9%），其余 91% 是 OpenTT
（另一个场馆、纯蓝 S≈250、标准俯视）。结果模型在 OpenTT 上 3px、在我们场次上
偏 65% 台面宽度——**它学的是 OpenTT 的样子**。角点模型和掩膜模型死在同一件事上。

这次换过来：用我们自己场次的 044 位姿投影四角当标签，让我们的数据占训练主导。
标签是几何投影（`project_rect`）出来的，没有「可见/完整」的歧义——这正是换角点路线的好处。

做法
----
读 `timeline/final.json`（第五轮定稿：20 场、每场一条 timeline、每帧一个四角，原视频坐标），
按帧号把画面抽成 jpg 存盘（`/gemini/data-1/tbl50_selfkp/<场次>/`），
同时记录**每帧自己的四角**（移动机位的位姿逐帧不同，不能只用一个中位四角）。

输出 groups 与 `tbl50_kp_prep.py` 同格式，多一个 `quads` 并列数组，
`tbl50_kptrain.KpData` 已支持逐帧四角。

用法：
  python tbl50_selfkp.py --final /gemini/data-1/tbl50_track/final.json --stride 3 --max-per-session 240
"""
import argparse
import json
import os

import cv2
import numpy as np

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
ROOT = "/gemini/data-1/tbl50_selfkp"


def canon(q):
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    sides = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
    return np.roll(q, -int(np.argmax(sides)), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="/gemini/data-1/tbl50_track/final.json")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-per-session", type=int, default=240)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/groups_self.json")
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.final, encoding="utf-8"))
    groups = []
    print("%-26s %-11s %5s %8s %8s" % ("场次", "来源", "帧数", "精配准", "台面宽"))
    print("-" * 66)
    for r in rows:
        if not r.get("ok") or not r.get("timeline"):
            continue
        mode = r.get("mode")
        if mode == "track_raw":
            print("%-26s 跳过（track_raw 只是兜底四角，噪声大）" % r["sk"][:24])
            continue
        sk = r["sk"]
        vid = idx[sk].get("ref_video_id")
        vp = os.path.join(VIDEOS, "v%s.mp4" % vid)
        if not os.path.exists(vp):
            continue
        outdir = os.path.join(ROOT, sk.replace("__", "-"))
        os.makedirs(outdir, exist_ok=True)
        cap = cv2.VideoCapture(vp)
        W = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s960 = 960.0 / float(W)
        tl = r["timeline"][::max(1, a.stride)][:a.max_per_session]
        frames, quads = [], []
        for e in tl:
            f = int(e["f"])
            if not (0 <= f < nf):
                continue
            name = "f%07d.jpg" % f
            dst = os.path.join(outdir, name)
            if not os.path.exists(dst):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                okr, fr = cap.read()
                if not okr:
                    continue
                if fr.shape[1] > 960:
                    sc = 960.0 / fr.shape[1]
                    fr = cv2.resize(fr, (960, int(round(fr.shape[0] * sc))),
                                    interpolation=cv2.INTER_AREA)
                cv2.imwrite(dst, fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            frames.append(name)
            quads.append(canon(np.asarray(e["quad"], float) * s960).tolist())
        cap.release()
        if len(frames) < 20:
            print("%-26s 帧太少(%d)" % (sk[:24], len(frames)))
            continue
        qmed = np.median(np.array([np.asarray(x) for x in quads]), axis=0)
        side = float(np.mean([np.linalg.norm(qmed[1] - qmed[0]), np.linalg.norm(qmed[2] - qmed[3])]))
        groups.append(dict(name=sk, kind=r.get("kind"), dir=outdir, frames=frames,
                           quads=quads, quad=canon(qmed).tolist(), n=len(frames),
                           weight=1.0, repeat=1, src="self-044pose(%s)" % mode))
        print("%-26s %-11s %5d %8s %8.0f"
              % (sk[:24], mode, len(frames),
                 ("%.1fpx" % r["res_med"]) if r.get("res_med") is not None else "-", side))
    json.dump(groups, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tot = sum(g["n"] for g in groups)
    nfix = sum(1 for g in groups if g["kind"] == "fixed")
    print()
    print("SELFKP_OK %d 场 / %d 帧（固定机位 %d 场）→ %s" % (len(groups), tot, nfix, a.out))


if __name__ == "__main__":
    main()
