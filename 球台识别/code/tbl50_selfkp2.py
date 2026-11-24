# -*- coding: utf-8 -*-
"""任务-050 第九轮 第 1 步：**扩数据** —— 20 个场次任意抽帧（不再只用 timeline 的采样点）。

为什么能这么干（11-18 实测）
---------------------------
`final.json` 里 20 个场次的 timeline 四角**逐帧完全相同**（偏离中位 0.00px）——
044 位姿是每场解一个、全片共用（`tbl50_track.py` 的「同机位复用」）。所以对我们来说
**整段视频的任意一帧都是这个四角的有效样本**，这是最便宜的扩数据：第八轮 16 场只有
1393 帧（timeline 一步 10 帧再 stride 3 抽样，丢了 90% 的帧）。

质量控制（不信任的话会把噪声当数据喂进去）
------------------------------------------
候选帧先过一遍窄窗白线残差（`edge_residuals(search=5, min_contrast=6)`）：
  - hit ≥ 0.45（四条边里至少有一半采样点找到白线）→ 这一帧确实拍的是这张台子；
  - |残差中位| ≤ 2.0px → 投影线压在白线上，不是「相机挪了、台子还在原四角上」。
两条都过才收。收不到的帧（全黑/全场糊/相机真挪了）直接丢——宁缺不脏。
球员挡台面的帧会被 hit 判掉一部分，这是有意的：本轮先补「量」，遮挡鲁棒性留给下一步。

输出 `/gemini/data-1/tbl50_kp/groups_self2.json`（格式同 tbl50_kp_prep，带逐帧 quads）。

用法（服务器 CPU，不占卡）：
  /gemini/code/envs/tbl36/bin/python tbl50_selfkp2.py --per 200 --cand 3 --dry
  /gemini/code/envs/tbl36/bin/python tbl50_selfkp2.py --per 200 --cand 3
"""
import argparse
import json
import os

import cv2
import numpy as np

import tbl44_geom as G

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
ROOT = "/gemini/data-1/tbl50_selfkp"
HOLDOUT = ["联调测试", "students__009_aa5f3f", "matches__007_c93429", "students__013_318c14"]


def canon(q):
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="/gemini/data-1/tbl50_track/final.json")
    ap.add_argument("--per", type=int, default=200, help="每场保留多少帧")
    ap.add_argument("--cand", type=float, default=3.0, help="候选帧 = per × cand")
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/groups_self2.json")
    ap.add_argument("--dry", action="store_true", help="只跑质检、不写盘（先看能收多少）")
    ap.add_argument("--only", default="", help="只跑这些场次（逗号分隔，方便分片并行）")
    ap.add_argument("--npe", type=int, default=16, help="每条边采样点数（越小越快）")
    ap.add_argument("--step", type=float, default=1.0, help="沿法向搜索步长 px")
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.final, encoding="utf-8"))
    if a.only:
        want = set(x.strip() for x in a.only.split(",") if x.strip())
        rows = [r for r in rows if r["sk"] in want]
    groups = []
    print("%-24s %-6s %5s %6s %6s %6s" % ("场次", "机位", "候选", "收下", "没收", "命中率"))
    print("-" * 62)
    for r in rows:
        if not r.get("ok") or not r.get("timeline"):
            continue
        sk = r["sk"]
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx.get(sk, {}).get("ref_video_id"))
        if not os.path.exists(vp):
            print("%-24s 无视频" % sk[:24])
            continue
        cap = cv2.VideoCapture(vp)
        vw = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s960 = 960.0 / vw
        q960 = canon(np.asarray(r["timeline"][0]["quad"], float) * s960)
        outdir = os.path.join(ROOT, sk.replace("__", "-"))
        if not a.dry:
            os.makedirs(outdir, exist_ok=True)
        ncand = int(round(a.per * a.cand))
        ts = np.linspace(int(nf * 0.02), int(nf * 0.98), ncand).astype(int)
        frames, quads = [], []
        nrej = 0
        # 顺序读（关键）：这台机器上 `cap.set(POS_FRAMES)` 一次约 1 秒（实测 1920×1080、
        # 623 帧的片子 10 次 seek 花了 9.95s），而 `grab()` 只要 15ms/帧——
        # 整段 623 帧过一遍 10 秒，比 seek 200 次还快。所以一律从头顺序推进，绝不回跳。
        cur = 0
        for t in ts:
            if len(frames) >= a.per:
                break
            t = int(t)
            if t < cur:
                nrej += 1
                continue
            name = "f%07d.jpg" % t
            dst = os.path.join(outdir, name)
            while cur < t:
                if not cap.grab():
                    break
                cur += 1
            cached = os.path.exists(dst)
            okr, fr = cap.read()
            cur += 1
            if not okr:
                nrej += 1
                continue
            if cached:
                fr = cv2.imread(dst)          # 已有 960 宽的旧帧，直接用
                if fr is None:
                    nrej += 1
                    continue
            if not cached and fr.shape[1] > 960:
                fr = cv2.resize(fr, (960, int(round(fr.shape[0] * s960))),
                                interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
            d, w, _ = G.edge_residuals(g, q960, search=5.0, step=a.step,
                                       n_per_edge=a.npe, min_contrast=6.0)
            m = w > 0
            hit = float(m.mean()) if len(w) else 0.0
            med = float(np.median(d[m])) if m.sum() >= 8 else 99.0
            if not (hit >= 0.45 and abs(med) <= 2.0):
                nrej += 1
                continue
            if not cached and not a.dry:
                cv2.imwrite(dst, fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            frames.append(name)
            quads.append(q960.tolist())
        cap.release()
        if not frames:
            print("%-24s %-6s 一帧都没收下" % (sk[:24], r.get("kind")))
            continue
        qmed = np.median(np.array(quads), axis=0)
        side = float(np.mean([np.linalg.norm(qmed[1] - qmed[0]),
                              np.linalg.norm(qmed[2] - qmed[3])]))
        groups.append(dict(name=sk, kind=r.get("kind"),
                           dir=outdir, frames=frames, quads=quads,
                           quad=canon(qmed).tolist(), n=len(frames),
                           weight=1.0, repeat=1,
                           holdout=any(sk == h for h in HOLDOUT),
                           src="self-044pose(任意抽帧)"))
        print("%-24s %-6s %5d %6d %6d %5.0f%%"
              % (sk[:24], r.get("kind"), len(ts), len(frames), nrej,
                 100.0 * len(frames) / max(len(ts), 1)))
    if a.dry:
        tot = sum(g["n"] for g in groups)
        nh = sum(1 for g in groups if g.get("holdout"))
        print()
        print("DRY 合计 %d 场 / %d 帧（留出 %d 场）" % (len(groups), tot, nh))
        return
    json.dump(groups, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("flush", flush=True)
    tot = sum(g["n"] for g in groups)
    tr = sum(g["n"] for g in groups if not g.get("holdout"))
    print()
    print("SELFKP2_OK %d 场 / %d 帧（训练 %d，留出 %d）→ %s"
          % (len(groups), tot, tr, tot - tr, a.out))


if __name__ == "__main__":
    main()
