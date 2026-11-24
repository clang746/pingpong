#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-013 第 1 步：从平台库收正反手标注，每拍一行清单。

**不自写取标注的逻辑**：训练那边（`retrain_with_labels.harvest_db`）已经有一套
「以最新为准、去重复视频、配到哪一拍」的取法，自己另写一套一定对不上。

产物：`<DATA_ROOT>/_wb_013\\strokes.csv`
只读库（`_db_ro()` 走 `file:...?mode=ro`），不写任何东西。
"""

import csv
import os
import sqlite3
import sys
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))

import retrain_with_labels as R          # noqa: E402
import technique_taxonomy as TX          # noqa: E402

OUT = DATA_ROOT + "/_wb_013"
DB = DATA_ROOT + "/platform/pingpong.db"

POS_GROUP = {"正手": 1, "反手": 0}       # 二分：正手 1 / 反手 0；发球、组合不进


def video_meta(con, vids):
    q = ("SELECT id, orig_name, work_dir, stored_path, fps, session_key, "
         "duration, width, height, n_frames FROM videos WHERE id IN (%s)"
         % ",".join("?" * len(vids)))
    return {r["id"]: dict(r) for r in con.execute(q, list(vids))}


def main():
    os.makedirs(OUT, exist_ok=True)
    X, y, g, p, counts = R.harvest_db()
    man = list(R.DB_MANIFEST)

    con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    vids = sorted({m["video_id"] for m in man})
    vmeta = video_meta(con, vids)
    con.close()

    rows, skipped = [], {"发球": 0, "组合": 0, "分类表外": 0}
    for m in man:
        cat = TX.group_of(m["slug"])
        if cat in POS_GROUP:
            lab = POS_GROUP[cat]
        else:
            skipped[cat if cat in skipped else "分类表外"] += 1
            lab = ""
        t = m.get("matched")
        if not isinstance(t, (int, float)):
            t = m.get("used")
        vm = vmeta.get(m["video_id"], {})
        rows.append({
            "label_id": m["label_id"],
            "video_id": m["video_id"],
            "video": m["video"],
            "group": m["group"],
            "session_key": vm.get("session_key") or "",
            "label_sec": m["sec"],
            "t": t,
            "t_src": "matched" if isinstance(m.get("matched"), (int, float)) else "label_time",
            "slug": m["slug"],
            "tech_cn": TX.to_cn(m["slug"]),
            "cat": cat,
            "y": lab,
            "track_id": m.get("track_id"),
            "skel": m.get("skel") or "",
            "kind": m.get("kind") or "",
            "how": m.get("how") or "",
            "work_dir": vm.get("work_dir") or "",
            "stored_path": vm.get("stored_path") or "",
            "fps": vm.get("fps") or "",
            "width": vm.get("width") or "",
            "height": vm.get("height") or "",
        })

    # 排序：按分组 → 视频 → 时刻，方便人看
    rows.sort(key=lambda r: (str(r["group"]), r["video_id"], float(r["t"] or 0)))

    path = os.path.join(OUT, "strokes.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("=== harvest_db 的 counts（原样）===")
    for k, v in counts.items():
        print("%-32s %s" % (k, v))
    print()
    print("manifest 条数        %d" % len(man))
    print("二分可用（正+反）    %d" % sum(1 for r in rows if r["y"] != ""))
    print("  正手               %d" % sum(1 for r in rows if r["y"] == 1))
    print("  反手               %d" % sum(1 for r in rows if r["y"] == 0))
    print("不进二分             %s" % skipped)
    print("分组数（有正反手）   %d" %
          len({r["group"] for r in rows if r["y"] != ""}))
    print("分组数（有正手）     %d" %
          len({r["group"] for r in rows if r["y"] == 1}))
    print("skel 取值            %s" % sorted({r["skel"] for r in rows}))
    print("t_src 取值           %s" % sorted({r["t_src"] for r in rows}))
    print("缺 t 的行            %d" % sum(1 for r in rows if r["t"] in (None, "")))
    print()
    print("=== 有正手的分组（正/反/合计）===")
    by = {}
    for r in rows:
        if r["y"] == "":
            continue
        d = by.setdefault(str(r["group"]), [0, 0])
        d[0 if r["y"] == 1 else 1] += 1
    for k in sorted(by, key=lambda k: -by[k][0]):
        a, b = by[k]
        print("  %-34s 正 %3d  反 %3d  合计 %3d" % (k, a, b, a + b))
    print()
    print("写出 %s（%d 行）" % (path, len(rows)))


if __name__ == "__main__":
    main()
