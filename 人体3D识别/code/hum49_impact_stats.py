# -*- coding: utf-8 -*-
"""任务-049 第 1 步：击球时刻的「球运动学签名」——用公开数据 12 场、1144 个帧级击球量出来。

目的（不改任何产线代码）：
  1. 说清楚「击球那一帧」在球轨迹上长什么样：前后速度方向的夹角、速度比；
  2. 每种技术（loop/push/block/serve/chop/lob/flick/smash）分别是什么样；
  3. 120 fps 下击球前后球能不能看见（可见性缺口），这决定我们 30 fps 上能用多宽的窗；
  4. 给出「用球轨迹找击球」能达到多少召回/精确（球可见的段内）。

口径（先写死）：
  - 击球帧 = 扩充标注里三段的 `side_hand_technique`（和原始 `empty_event` 同一帧）；
  - 速度用最小二乘斜率拟合：前 = t 之前最近的 ≤4 个可见帧，后 = t 之后最近的 ≤4 个可见帧；
  - 夹角 = 前后速度向量夹角（0–180°；击球会改变球的方向，越大说明折得越狠）；
  - 速度比 = |v_后| / |v_前|；
  - 只有前后各 ≥2 帧才算「可测」，其余计不可测，不参与中位数。

用法：python analysis/hum49_impact_stats.py --dir <DATA_ROOT>//_wb_049/opentt_json
"""
import argparse
import glob
import json
import os

import numpy as np
from paths import DATA_ROOT

TECH = ["serve", "push", "block", "loop", "chop", "lob", "flick", "smash"]


def load(vdir):
    out = {}
    for f in sorted(glob.glob(os.path.join(vdir, "*_ball.json"))):
        v = os.path.basename(f)[:-len("_ball.json")]
        ball = {int(k): (float(p["x"]), float(p["y"]))
                for k, p in json.load(open(f)).items() if float(p.get("x", -1)) >= 0}
        lab_f = os.path.join(vdir, v + "_labels.json")
        ev_f = os.path.join(vdir, v + "_events.json")
        lab = json.load(open(lab_f)) if os.path.exists(lab_f) else {}
        ev = json.load(open(ev_f)) if os.path.exists(ev_f) else {}
        out[v] = dict(ball=ball, lab={int(k): s for k, s in lab.items()},
                      ev={int(k): s for k, s in ev.items()})
    return out


def slope(pts):
    """pts: [(t, x, y)] → (vx, vy) 最小二乘斜率，px/帧。"""
    if len(pts) < 2:
        return None
    a = np.array(pts, float)
    t = a[:, 0] - a[0, 0]
    if t[-1] <= 0:
        return None
    vx = np.polyfit(t, a[:, 1], 1)[0]
    vy = np.polyfit(t, a[:, 2], 1)[0]
    return np.array([vx, vy])


def around(ball, t, back, k=4):
    """t 之前/之后最近的 k 个可见帧（不含 t 本身）。"""
    ts = sorted(ball)
    if back:
        cand = [x for x in ts if x < t][-k:]
    else:
        cand = [x for x in ts if x > t][:k]
    return [(x, ball[x][0], ball[x][1]) for x in cand]


def analyse(data):
    rows = []
    for v, d in data.items():
        ball, lab = d["ball"], d["lab"]
        for t, s in lab.items():
            tok = s.split()
            if not tok:
                continue
            # 格式："left_forehand_lob right_leaning both_feet_planted"——第一段是 side_hand_tech
            parts = tok[0].split("_")
            if len(parts) < 3 or parts[0] not in ("left", "right"):
                continue                 # bounce / net / empty_event 跳过
            side, hand, tech = parts[0], parts[1], "_".join(parts[2:])
            if tech not in TECH:
                continue
            pre = around(ball, t, True)
            post = around(ball, t, False)
            # 只在「紧邻」的窗里取：离得太远（>20 帧）就不是同一段轨迹了
            pre = [p for p in pre if t - p[0] <= 20]
            post = [p for p in post if p[0] - t <= 20]
            vb, va = slope(pre), slope(post)
            has_t = int(t in ball)
            gap_pre = (t - pre[-1][0]) if pre else 99
            gap_post = (post[0][0] - t) if post else 99
            rec = dict(video=v, frame=t, side=side, hand=hand, tech=tech,
                       has_ball=has_t, gap_pre=gap_pre, gap_post=gap_post,
                       n_pre=len(pre), n_post=len(post))
            if vb is not None and va is not None:
                nb, na = np.linalg.norm(vb), np.linalg.norm(va)
                cosang = float(np.dot(vb, va) / max(nb * na, 1e-9))
                rec.update(speed_pre=nb, speed_post=na, ratio=na / max(nb, 1e-9),
                           angle=float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))))
            rows.append(rec)
    return rows


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DATA_ROOT + "/_wb_049/opentt_json")
    ap.add_argument("--out", default=DATA_ROOT + "/_wb_049/impact_stats.json")
    a = ap.parse_args()
    data = load(a.dir)
    rows = analyse(data)
    meas = [r for r in rows if "angle" in r]
    print("12 场：击球 %d 个，其中前后各 ≥2 帧可测 %d 个（%.1f%%）"
          % (len(rows), len(meas), 100.0 * len(meas) / max(1, len(rows))))
    print("击球帧本身有球坐标：%d/%d = %.1f%%" % (sum(r["has_ball"] for r in rows), len(rows),
                                          100.0 * sum(r["has_ball"] for r in rows) / max(1, len(rows))))
    print("击球前一帧有球：%.1f%%；击球后一帧有球：%.1f%%"
          % (100.0 * sum(1 for r in rows if r["gap_pre"] <= 1) / len(rows),
             100.0 * sum(1 for r in rows if r["gap_post"] <= 1) / len(rows)))
    print("\n全部可测（中位）：前速度 %.2f px/帧，后速度 %.2f px/帧，速度比 %.2f，方向夹角 %.1f°"
          % (med([r["speed_pre"] for r in meas]), med([r["speed_post"] for r in meas]),
             med([r["ratio"] for r in meas]), med([r["angle"] for r in meas])))
    ang = np.array([r["angle"] for r in meas])
    print("方向夹角：<60° %.0f%%，60–120° %.0f%%，>120°（明显折返）%.0f%%"
          % (100 * np.mean(ang < 60), 100 * np.mean((ang >= 60) & (ang <= 120)), 100 * np.mean(ang > 120)))
    print("\n%-7s %-10s %4s %4s %8s %8s %8s %7s" % ("技术", "正反手", "n", "可测", "前速", "后速", "速度比", "夹角"))
    for tech in TECH:
        for hand in ("forehand", "backhand"):
            sub = [r for r in rows if r["tech"] == tech and r["hand"] == hand]
            if not sub:
                continue
            sm = [r for r in sub if "angle" in r]
            print("%-7s %-10s %4d %4d %8.2f %8.2f %8.2f %7.1f"
                  % (tech, hand, len(sub), len(sm), med([r["speed_pre"] for r in sm]),
                     med([r["speed_post"] for r in sm]), med([r["ratio"] for r in sm]),
                     med([r["angle"] for r in sm])))
    # 可见性：击球后多少帧球才重新出现
    gaps = [r["gap_post"] for r in rows if r["gap_post"] < 99]
    print("\n击球后球重新出现需要：中位 %d 帧（120fps ≈ %.0f ms），p90 %d 帧"
          % (med(gaps), 1000 * med(gaps) / 120.0, np.percentile(gaps, 90)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w"), ensure_ascii=False)
    print("明细 →", a.out)


if __name__ == "__main__":
    main()
