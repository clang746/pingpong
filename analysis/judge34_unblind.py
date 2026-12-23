#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 破盲：把网页导出的「甲/乙/丙」换成真实模型名。

网页里一个模型名都不写（保证盲判），所以导出的 csv 只有甲乙丙。
本机用同目录的 plan json（含每行的 order）换回来。

    python analysis/judge34_unblind.py --raw 骨架判断_补_raw.csv \
        --plan 补判_检查.json --out 骨架判断_补.csv
"""

import argparse
import csv
import json
import os
import sys

ZH = {"甲": 0, "乙": 1, "丙": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = list(csv.DictReader(open(args.raw, encoding="utf-8-sig")))
    plan = json.load(open(args.plan, encoding="utf-8"))
    rows = plan["picked"] if isinstance(plan, dict) else plan
    # 用 (category, video_id, frame) 对齐，不依赖行号
    idx = {(r["category"], str(r["video_id"]), str(int(float(r["frame"])))): r for r in rows}

    out, miss, n = [], 0, 0
    for r in raw:
        k = (r["category"], str(r["video_id"]), str(int(float(r["frame"]))))
        p = idx.get(k)
        ch = (r.get("choice") or "").strip()
        if not ch:
            continue
        if p is None:
            miss += 1
            continue
        if ch in ZH:
            ch = p["order"][ZH[ch]]
        out.append({"category": r["category"], "video_id": r["video_id"],
                    "frame": r["frame"], "t": r.get("t", ""), "choice": ch,
                    "note": r.get("note", "")})
        n += 1

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "frame", "t", "choice", "note"])
        w.writeheader(); w.writerows(out)
    print(json.dumps({"写回": n, "对不上": miss, "out": args.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
