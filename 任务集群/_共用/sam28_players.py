#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-028 后续：生成「显式分析对象」配置 players.json（2026-11-06）。

用户批注：人不准是因为报数据时**没有选定那些人是分析对象**；SAM 2 只要在正确的人
身上点一个点，就能把整体抠出来。本脚本只从 persons.npz 的**数值**给出建议，
全程不打开任何画面；配置可以人工改，改完 sam28_run.py 用 --players-file 读它。

规则（透明、可人工覆盖，不是「更聪明的猜」）：
  1. 候选 = 轨迹覆盖 >=80% 采样帧，且提示帧 0 有骨架；
  2. 近端 P0 = 脚点 y 最大的候选（画面最靠下＝离镜头最近）——原版正是漏了这条；
  3. 远端 P1 = 剩余候选里脚点 y 最小的（球台另一头）；
  4. 每个对象在提示帧取**一个躯干正点**（高置信度关键点中位数）。

用法：
    python analysis/sam28_players.py                 # 写 _wb_028/players.json
    python analysis/sam28_players.py --pose-dir ... --out ...
"""
import argparse
import glob
import io
import json
import os

import numpy as np
from paths import DATA_ROOT

POSE = DATA_ROOT + "/_wb_028\pose"
OUT = DATA_ROOT + "/_wb_028\players.json"
COVER = 0.80
FOOT_IDX = list(range(11, 25))       # 膝以下/脚，用来估计脚点高度
TORSO_IDX = list(range(0, 11))       # 头肩髋，用来取躯干正点


def foot_median(d, tid):
    fr, kp, sc = d.get("fr_%d" % tid), d.get("kp_%d" % tid), d.get("sc_%d" % tid)
    if fr is None or kp is None or sc is None:
        return None, 0
    pts = []
    for j in range(len(fr)):
        cand = [kp[j][i] for i in FOOT_IDX
                if i < len(kp[j]) and sc[j][i] > 0.3 and np.isfinite(kp[j][i]).all()]
        if cand:
            pts.append(np.median(np.asarray(cand), axis=0))
    if not pts:
        return None, len(fr)
    return np.median(np.asarray(pts), axis=0), len(fr)


def torso_point(d, tid, frame=0):
    """提示帧上该轨迹的一个躯干正点：优先肩中点、其次髋中点，最后才退回好点中位数。"""
    fr, kp, sc = d.get("fr_%d" % tid), d.get("kp_%d" % tid), d.get("sc_%d" % tid)
    if fr is None:
        return None
    idx = np.where(fr == frame)[0]
    if len(idx) == 0:
        return None
    j = int(idx[0])
    for pair in ((5, 6), (11, 12)):      # HALPE: 5/6 肩，11/12 髋
        if all(i < len(kp[j]) and sc[j][i] > 0.3 and np.isfinite(kp[j][i]).all()
               for i in pair):
            return (np.asarray(kp[j][pair[0]], float) +
                    np.asarray(kp[j][pair[1]], float)) / 2.0
    cand = [kp[j][i] for i in range(len(kp[j]))
            if sc[j][i] > 0.5 and np.isfinite(kp[j][i]).all()]
    return np.median(np.asarray(cand), axis=0) if cand else None


def point_ok(pt, foot):
    """正点必须和脚点属于同一个人：横向别太远，且躯干在脚上方合理范围内。"""
    if pt is None or foot is None:
        return False
    dx = abs(float(pt[0]) - float(foot[0]))
    dy = float(foot[1]) - float(pt[1])
    return dx <= 180.0 and 20.0 <= dy <= 420.0


def find_good_frame(d, p0, p1, foot0, foot1, limit=120):
    """第 0 帧骨架点不可信时，往后找一个两人肩/髋点都落在合理位置的共同帧。"""
    f0 = set(int(x) for x in d["fr_%d" % p0][:300])
    f1 = set(int(x) for x in d["fr_%d" % p1][:300])
    for f in sorted(f0 & f1)[:limit]:
        a, b = torso_point(d, p0, f), torso_point(d, p1, f)
        if point_ok(a, foot0) and point_ok(b, foot1):
            return f, a, b
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", default=POSE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--cover", type=float, default=COVER)
    a = ap.parse_args()

    cfg = {}
    for p in sorted(glob.glob(os.path.join(a.pose_dir, "*_persons.npz"))):
        vid = int(os.path.basename(p).split("_")[0][1:])
        d = np.load(p, allow_pickle=True)
        ids = [int(x) for x in d["ids"]]
        n_samp = max(len(d["fr_%d" % t]) for t in ids if "fr_%d" % t in d.files)
        cands = []
        for tid in ids:
            foot, n = foot_median(d, tid)
            if foot is None or n / max(1, n_samp) < a.cover:
                continue
            if "fr_%d" % tid not in d.files or 0 not in d["fr_%d" % tid]:
                continue
            cands.append((tid, float(foot[0]), float(foot[1]), n))
        print("== v%-3d 候选(覆盖>=%.0f%%、f0有骨架) %d 条：" % (vid, a.cover * 100, len(cands)))
        for tid, x, y, n in sorted(cands, key=lambda r: -r[2]):
            print("     id=%-3d 帧=%-4d 脚点=(%.0f, %.0f)" % (tid, n, x, y))
        if len(cands) < 2:
            print("   [警] 候选不足 2 条，跳过（请手工在 players.json 补）")
            continue
        by_y = sorted(cands, key=lambda r: -r[2])
        near, far = by_y[0], by_y[-1]
        p0, p1 = int(near[0]), int(far[0])
        pt0, pt1 = torso_point(d, p0), torso_point(d, p1)
        foot0, foot1 = (near[1], near[2]), (far[1], far[2])
        ok0, ok1 = point_ok(pt0, foot0), point_ok(pt1, foot1)
        prompt_frame = 0
        pts = None
        if not (ok0 and ok1):
            got = find_good_frame(d, p0, p1, foot0, foot1)
            if got:
                prompt_frame, pt0, pt1 = got
                ok0 = ok1 = True
                print("   -> 第 0 帧点不可信，改用提示帧 f%d（两人肩/髋点都合理）"
                      % prompt_frame)
        if ok0 and ok1:
            pts = [[round(float(pt0[0]), 1), round(float(pt0[1]), 1)],
                   [round(float(pt1[0]), 1), round(float(pt1[1]), 1)]]
        else:
            print("   [警] 全段找不到可信正点，本段退回骨架框+2点，不给错点")
        cfg[str(vid)] = {
            "players": [p0, p1],
            "points": pts,
            "frame": prompt_frame,
            "source": "数值建议：近端=脚点y最大、远端=脚点y最小的满轨迹；待用户确认",
            "near_foot": [round(near[1], 1), round(near[2], 1)],
            "far_foot": [round(far[1], 1), round(far[2], 1)],
        }
        print("   -> P0=%d 脚点(%.0f,%.0f) 点%s | P1=%d 脚点(%.0f,%.0f) 点%s"
              % (p0, near[1], near[2], pts[0] if pts else None,
                 p1, far[1], far[2], pts[1] if pts else None))

    with io.open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    print("写出 %s（%d 段）" % (a.out, len(cfg)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
