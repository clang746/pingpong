#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动体检:骨架有没有在人之间跳来跳去(跟错人)。

为什么必须有:
    多人画面里姿态追踪会锁错人 —— 已经肉眼确认 school_team__wide__002 的骨架
    画在了背景里的人身上。问题是:靠人一段段看视频既慢又会漏。
    而跟错人的视频**污染的是整条链**:它的角度、基准、训练样本、实验结论全都是
    拿错人的身体算出来的。所以在大规模标注之前必须先把这些视频挑出来 ——
    否则标得越多,错得越多。

怎么判断(不需要标注,纯几何):
    追踪如果稳定在同一个人身上,髋中点在相邻帧之间只会小幅移动,
    躯干长度(人在画面里的大小)也基本不变。
    一旦一帧之内髋中点挪了**超过一个躯干长**,或躯干长度突变,
    那多半不是人瞬移了,而是骨架换到了另一个人身上。

    以"躯干长"为单位而不是像素,所以对机位远近不敏感。

用法:
    python check_tracking.py            # 体检所有有关键点的视频
    python check_tracking.py --csv 体检.csv
"""
import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np
from paths import DATA_ROOT

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from skeleton_sequence import load_keypoints, JOINT_ORDER  # noqa: E402

RA = P.under("reference_analysis")
JUMP_TORSO = 1.0      # 一帧内髋中点挪动超过这么多个躯干长 = 疑似换人
SCALE_JUMP = 0.4      # 躯干长突变超过这个比例 = 疑似换人
BAD_JUMPS = 3         # 跳变这么多次以上 = 严重


def check(video_dir, name=None):
    """→ dict(跳变次数, 最大跳变, 尺度突变, 等级) 或 None。"""
    name = name or os.path.basename(video_dir.rstrip("\\/"))
    got = load_keypoints(video_dir, name)
    if got is None:
        return None
    kp, sc, frames, fps = got
    if len(frames) < 10:
        return None
    sel = kp[:, JOINT_ORDER, :]
    hip = (sel[:, 6] + sel[:, 7]) / 2.0          # 髋中点 = 人在画面里的位置
    sh = (sel[:, 0] + sel[:, 1]) / 2.0
    torso = np.linalg.norm(sh - hip, axis=1)     # 躯干长 = 人的远近/大小
    med = float(np.nanmedian(torso))
    if not np.isfinite(med) or med <= 1:
        return None
    step = np.linalg.norm(np.diff(hip, axis=0), axis=1) / med
    tj = np.abs(np.diff(torso)) / med
    n_jump = int((step > JUMP_TORSO).sum())
    n_scale = int((tj > SCALE_JUMP).sum())
    mx = float(np.nanmax(step)) if step.size else 0.0
    if n_jump >= BAD_JUMPS or mx > 5:
        level = "严重"
    elif n_jump or mx > 1.0 or n_scale >= 3:
        level = "可疑"
    else:
        level = "干净"
    all_jt = [float(frames[i + 1]) / fps
              for i in np.where(step > JUMP_TORSO)[0]]
    return {"name": name, "frames": len(frames), "jumps": n_jump,
            "max_jump": round(mx, 1), "scale_jumps": n_scale, "level": level,
            "all_jump_times": all_jt,
            "jump_times": [round(t, 1) for t in all_jt[:6]]}


NEAR_HI = 1.0     # 标注时刻距跳变 <1s:高危,那一拍很可能就是跟错人时记的
NEAR_MID = 3.0    # 1~3s:可能受影响


def label_risk(rows):
    """每个视频:有多少条人工标注落在跳变附近。

    把"整段可疑"细化成"具体哪几拍可疑" —— 跳变发生在 38 秒、
    而标注都在 1~35 秒的话,那些标注其实是干净的,不该整段作废。
    """
    try:
        from test_path_features import user_labels
    except Exception:
        return {}
    ul = user_labels()
    out = {}
    for r in rows:
        if r["level"] == "干净":
            continue
        lab = ul.get(r["name"]) or {}
        jt = np.array(r.get("all_jump_times") or [])
        if not lab or jt.size == 0:
            continue
        hi = mid = 0
        for t in lab:
            d = float(np.min(np.abs(jt - float(t))))
            if d <= NEAR_HI:
                hi += 1
            elif d <= NEAR_MID:
                mid += 1
        out[r["name"]] = {"n": len(lab), "hi": hi, "mid": mid}
    return out


def affected_labels(names):
    """这些视频各自贡献了多少条人工技术标注(算它们被污染的影响面)。"""
    try:
        from test_path_features import user_labels
        from technique_taxonomy import SLUG2CN
    except Exception:
        return {}
    ul = user_labels()
    out = {}
    for n in names:
        lab = ul.get(n) or {}
        if lab:
            c = defaultdict(int)
            for slug in lab.values():
                c[SLUG2CN.get(slug, slug)] += 1
            out[n] = dict(c)
    return out


def main():
    ap = argparse.ArgumentParser(description="骨架跟踪体检")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = []
    seen = set()
    for npz in sorted(glob.glob(os.path.join(RA, "*", "*", "*_keypoints.npz"))):
        d = os.path.dirname(npz)
        nm = os.path.basename(d)
        if nm in seen:
            continue
        seen.add(nm)
        r = check(d, nm)
        if r:
            rows.append(r)

    print("=" * 78)
    print("骨架跟踪体检 —— 骨架有没有在人之间跳来跳去")
    print("=" * 78)
    if not rows:
        print("没有可体检的视频(需要先有关键点缓存,跑 补跑轨迹坐标.bat)")
        return
    order = {"严重": 0, "可疑": 1, "干净": 2}
    rows.sort(key=lambda r: (order[r["level"]], -r["jumps"]))
    print(f"{'视频':<44}{'跳变':>5}{'最大':>7}  等级")
    print("-" * 78)
    for r in rows:
        mark = {"严重": "!!", "可疑": "? ", "干净": "  "}[r["level"]]
        print(f"{r['name'][:42]:<44}{r['jumps']:>5}{r['max_jump']:>7}  "
              f"{mark}{r['level']}")

    bad = [r for r in rows if r["level"] != "干净"]
    print("-" * 78)
    print(f"共 {len(rows)} 段:干净 {sum(1 for r in rows if r['level']=='干净')},"
          f"可疑 {sum(1 for r in rows if r['level']=='可疑')},"
          f"严重 {sum(1 for r in rows if r['level']=='严重')}")

    if bad:
        near = label_risk(rows)
        if near:
            print(chr(10) + "标注落点风险(几处跳变不等于整段作废,要看标注落在哪):")
            print("  %-40s%5s%5s%7s  %s" % ("视频", "标注", "高危", "可能", "判读"))
            for n, d in sorted(near.items(), key=lambda kv: -kv[1]["hi"]):
                if d["hi"] >= d["n"] * 0.5:
                    v = "多数标注在跳变附近,整段存疑"
                elif d["hi"]:
                    v = "少数受影响,可只剔那几拍"
                else:
                    v = "标注都离跳变很远,大概率不受影响"
                print("  %-40s%5d%5d%7d  %s" % (n[:38], d["n"], d["hi"], d["mid"], v))
        aff = affected_labels([r["name"] for r in bad])
        if aff:
            print("\n这些视频贡献的人工标注(一旦确认跟错人,这些标注全部作废):")
            for n, c in sorted(aff.items(), key=lambda kv: -sum(kv[1].values())):
                lv = next(r["level"] for r in bad if r["name"] == n)
                print(f"  [{lv}] {n[:40]:<42}{sum(c.values()):>4}拍  {c}")
        print("\n下一步:打开 " + DATA_ROOT + "/骨架视频\\ 里对应的片段,")
        print("      跳到下面这些时刻看骨架是不是换人了:")
        for r in bad[:6]:
            if r["jump_times"]:
                print(f"  {r['name'][:40]:<42}{r['jump_times']}")
        print("\n确认跟错人的,告诉我视频名 —— 我把它们从训练集和基准里剔除重算。")
        print("**在这件事确认之前,不建议在这些视频上大量标注**:")
        print("  跟错人的视频,标得越多错得越多。")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["name", "frames", "jumps",
                                              "max_jump", "scale_jumps",
                                              "level", "jump_times"])
            w.writeheader()
            for r in rows:
                w.writerow({**r, "jump_times": " ".join(map(str, r["jump_times"]))})
        print(f"\n明细已存: {args.csv}")


if __name__ == "__main__":
    main()
