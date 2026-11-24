#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 9 步：按我们的 21 类出对照表 + 画面规格对比。

真库只读（mode=ro），不 import backend/db.py。
"""
import argparse
import collections
import csv
import os
import sqlite3
import sys
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from technique_taxonomy import TAXONOMY, to_slug, to_cn  # noqa: E402

DB = "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro"
OUT_DIR = DATA_ROOT + "/_wb_017"


def db_counts():
    con = sqlite3.connect(DB, uri=True)
    seen = collections.Counter()
    vids = collections.defaultdict(set)
    for tech, n, nv in con.execute(
            "SELECT technique, COUNT(*), COUNT(DISTINCT video_id) FROM labels "
            "WHERE deleted_at IS NULL GROUP BY technique"):
        slug = to_slug(tech)
        if not slug:
            slug = "未收录:" + str(tech)
        seen[slug] += n
        vids[slug] |= {tech}  # 只用于记录原始写法
    # 视频数要按 slug 重新数，不能把不同写法的视频数相加
    raw = list(con.execute("SELECT technique, video_id FROM labels WHERE deleted_at IS NULL"))
    vset = collections.defaultdict(set)
    for tech, vid in raw:
        vset[to_slug(tech) or ("未收录:" + str(tech))].add(vid)
    spec = list(con.execute(
        "SELECT height, ROUND(fps), COUNT(*) FROM videos WHERE id IN "
        "(SELECT DISTINCT video_id FROM labels WHERE deleted_at IS NULL) GROUP BY 1,2"))
    con.close()
    return seen, {k: len(v) for k, v in vset.items()}, spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default=os.path.join(OUT_DIR, "pub_segments_T3Set.csv"))
    ap.add_argument("--map", default=os.path.join(OUT_DIR, "pub_label_map.csv"))
    a = ap.parse_args()

    ours, our_vids, spec = db_counts()
    mapping = [r for r in csv.DictReader(open(a.map, encoding="utf-8-sig"))
               if r["dataset"] == "T3Set"]
    segs = collections.Counter()
    seg_vids = collections.defaultdict(set)
    for r in csv.DictReader(open(a.segments, encoding="utf-8-sig")):
        segs[r["label_raw"]] += 1
        seg_vids[r["label_raw"]].add(r["src_video"])

    # A. 我们的 21 类
    rows_a = []
    for g, items in TAXONOMY.items():
        for slug, cn, _ in items:
            cand = [m for m in mapping if m["我们的slug"] == slug]
            rows_a.append(dict(
                大类=g, our_slug=slug, 我们的中文名=cn,
                现有条数=ours.get(slug, 0), 现有视频数=our_vids.get(slug, 0),
                公开可补_确定=sum(segs[m["label_raw"]] for m in cand if m["状态"] == "确定"),
                待裁决候选条数=sum(segs[m["label_raw"]] for m in cand if m["状态"] == "待用户裁决"),
                候选公开类="、".join(m["label_raw"] for m in cand) or "—"))
    with open(os.path.join(OUT_DIR, "pub_gap_ours.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_a[0].keys()))
        w.writeheader()
        w.writerows(rows_a)

    # B. 公开类单独列（待裁决 / 我们没有）
    rows_b = []
    for m in mapping:
        rows_b.append(dict(dataset="T3Set", label_raw=m["label_raw"],
                           条数=segs[m["label_raw"]],
                           原视频数=len(seg_vids[m["label_raw"]]),
                           映射状态=m["状态"], 我们的slug=m["我们的slug"],
                           我们的中文名=m["我们的中文名"]))
    with open(os.path.join(OUT_DIR, "pub_gap_pubonly.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_b[0].keys()))
        w.writeheader()
        w.writerows(rows_b)

    print("A. 我们的 21 类（条数 / 视频数 / 公开可补）")
    for r in rows_a:
        if r["现有条数"] or r["待裁决候选条数"]:
            print(f"  {r['我们的中文名']:8s} {r['现有条数']:4d}/{r['现有视频数']:<3d} "
                  f"确定+{r['公开可补_确定']:<5d} 待裁决候补+{r['待裁决候选条数']:<5d} {r['候选公开类']}")
    print("\nB. T3Set 7 个公开类")
    for r in rows_b:
        print(f"  {r['label_raw']:10s} {r['条数']:5d} 条 / {r['原视频数']:3d} 视频  "
              f"{r['映射状态']}  {r['我们的slug']}")
    print("\nC. 我们有标注的视频画面规格")
    for h, fps, n in spec:
        print(f"  {h}px {fps}fps  {n} 个")


if __name__ == "__main__":
    main()
