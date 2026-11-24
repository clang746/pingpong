# -*- coding: utf-8 -*-
"""任务-058 · 全量分母统计：72 段 × 所有逐拍标注，逐条判「能不能考」。

不依赖手部（手的状态在 exam 里判），这里先回答三件事：
1. 覆盖：标注时刻 → 源帧 → 模型帧，是否落在 H 的帧数内
2. 人号：标注 track_id vs 我们生成的 target_track
3. 技术类别：弧圈/搓类（有符号判据）/ flat（无判据）

输出 /gemini/data-1/wb058/denominator.json + 控制台汇总表。
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np

DATA = "/gemini/data-1/wb058"
LABELS = "/gemini/code/zoo/rv58_labels.csv"
TB = os.path.join(DATA, "timebase_fast.json")
H_DIR = os.path.join(DATA, "f")
PM = "/gemini/code/zoo/rv58_person_map.json"


def cls(t):
    t = t or ""
    if "弧圈" in t or "拉" in t:
        return "弧圈"
    if any(x in t for x in ("搓", "削", "摆短", "劈长")):
        return "搓类"
    return "flat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA, "denominator.json"))
    a = ap.parse_args()
    tb = json.load(open(TB, encoding="utf-8"))
    pm = {c["video_id"]: c for c in json.load(open(PM, encoding="utf-8"))["clips"]}
    # 每段 H 的帧数/起点
    seg = {}
    for p in glob.glob(os.path.join(H_DIR, "H_hum40_*.npz")):
        import re
        m = re.match(r"H_hum40_v(\d+)_(\d+)_(\d+)\.npz", os.path.basename(p))
        if not m:
            continue
        v, s0, s1 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        seg[str(v)] = dict(start=s0, n=s1 - s0 + 1, fname=os.path.basename(p))

    rows = [r for r in csv.DictReader(open(LABELS, encoding="utf-8-sig"))
            if r.get("kind") in ("逐拍", "平台逐拍") and abs(float(r.get("t_sec") or 0)) > 1e-9]
    out_rows = []
    for r in rows:
        v = r["video_id"]
        if v not in seg:
            continue
        tau = float(r["t_sec"])
        whole = abs(tau - round(tau)) < 1e-6
        fps = tb["v%s" % v]["src_fps"]
        src = int(round(tau * fps))
        i = src - seg[v]["start"]
        lt = str(r.get("track_id", "")).strip()
        gt = pm.get(v, {}).get("target_track")
        rec = dict(video=int(v), t_sec=tau, whole=whole, src=src, i=i,
                   in_range=bool(0 <= i < seg[v]["n"]),
                   tech=r.get("technique", ""), kind=cls(r.get("technique")),
                   label_track=lt, gen_track=gt,
                   track_ok=(lt in ("", "None", "nan")) or (gt is not None and int(float(lt)) == int(gt)),
                   quality=r.get("quality", ""))
        out_rows.append(rec)
    # 汇总
    def c(f):
        return collections.Counter(f(x) for x in out_rows)
    print("总逐拍候选（快照里 kind=逐拍/平台逐拍 且 t_sec>0）：", len(out_rows))
    print("涉及视频：", len(set(x["video"] for x in out_rows)))
    print("整秒/非整秒：", c(lambda x: "整秒" if x["whole"] else "非整秒"))
    print("覆盖：", c(lambda x: "覆盖内" if x["in_range"] else "覆盖外"))
    print("人号：", c(lambda x: "同号" if x["track_ok"] else "异号"))
    print("技术类别：", c(lambda x: x["kind"]))
    both = [x for x in out_rows if x["in_range"] and x["track_ok"]]
    print("\n★ 覆盖内 + 同号：", len(both), " 其中技术类别：", collections.Counter(x["kind"] for x in both))
    print("★ 其中可判符号（弧圈+搓类）：", sum(1 for x in both if x["kind"] in ("弧圈", "搓类")))
    print("\n分视频（覆盖内+同号，按可判符号降序）：")
    byv = collections.defaultdict(lambda: collections.Counter())
    for x in both:
        byv[x["video"]][x["kind"]] += 1
    for v, cnt in sorted(byv.items(), key=lambda kv: -(kv[1].get("弧圈", 0) + kv[1].get("搓类", 0)))[:18]:
        print("  v%-4d 弧圈%-3d 搓类%-3d flat%-3d" % (v, cnt.get("弧圈", 0), cnt.get("搓类", 0), cnt.get("flat", 0)))
    json.dump(out_rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("\n写", a.out)


if __name__ == "__main__":
    main()
