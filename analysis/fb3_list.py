#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-019 第 1 步：列出 8 个场次里全部有效正反手拍，标出哪些已经有 3D。

口径和 `fb_harvest.py` / `retrain_with_labels.harvest_db()` 完全一致（以最新为准、
去重复视频、配到哪一拍），不自己另写一套。

每拍检查 `_wb_011\\clips\\<vid>_3d.npz` 的 `frames` 里有没有：
    击球帧 ±1 三个帧，以及击球前 0.3 秒那一帧
（和任务-013 第 5 步进 3D 子集的条件一样。）

同时把要补传的拍按视频合并成「不重叠的时间段」计划，供第 2 步切片用。

产物：`_wb_019\\list.csv`、`_wb_019\\segments.csv`
"""

import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))

OUT = r"E:\pingpong_data\_wb_019"
CLIPS = r"E:\pingpong_data\_wb_011\clips"
VIDS = (14, 65, 66, 70, 71, 72, 73, 74)
WIN = 0.75          # 上传窗口：击球帧前后各 0.75 秒
PRE = 0.30          # 特征要用的「击球前 0.3 秒」


def main():
    os.makedirs(OUT, exist_ok=True)
    import retrain_with_labels as R
    import technique_taxonomy as TX
    R.harvest_db()
    man = [m for m in R.DB_MANIFEST if m["video_id"] in VIDS]
    all_man = list(man)
    # 只留正手 / 反手；发球、组合不进二分，也不上传
    man = [m for m in man if TX.group_of(m["slug"]) in ("正手", "反手")]
    n_serve = len(all_man) - len(man)

    rows, segs = [], []
    for vid in VIDS:
        d = np.load(os.path.join(CLIPS, "%d_3d.npz" % vid), allow_pickle=True)
        kd = np.load(os.path.join(CLIPS, "%d_kp.npz" % vid), allow_pickle=True)
        fset = set(int(f) for f in np.asarray(kd["frames"]))
        fps = float(np.asarray(kd["fps"]).ravel()[0])
        mine = [m for m in man if m["video_id"] == vid]
        mine.sort(key=lambda m: float(m.get("matched") if isinstance(m.get("matched"), (int, float))
                                       else m.get("used")))
        covered = need = 0
        wins = []
        for m in mine:
            t = m.get("matched") if isinstance(m.get("matched"), (int, float)) else m.get("used")
            t = float(t)
            f = int(round(t * fps))
            ok = all((f + k) in fset for k in (-1, 0, 1)) and int(round((t - PRE) * fps)) in fset
            covered += ok
            need += (not ok)
            rows.append({"video_id": vid, "video": m["video"], "group": m["group"],
                         "label_id": m["label_id"], "slug": m["slug"],
                         "y": 1 if TX.group_of(m["slug"]) == "正手" else 0,
                         "t": round(t, 3), "frame": f, "fps": round(fps, 3),
                         "in_3d": int(ok)})
            if not ok:
                wins.append((t - WIN, t + WIN))
        # 合并同视频内重叠/相接的窗口
        wins.sort()
        merged = []
        for a, b in wins:
            if merged and a <= merged[-1][1] + 0.05:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            segs.append({"video_id": vid, "start": round(max(a, 0.0), 3), "end": round(b, 3),
                         "dur": round(b - max(a, 0.0), 3),
                         "n_strokes": sum(1 for w in wins if w[0] >= a - 1e-6 and w[1] <= b + 1e-6),
                         "src": mine[0]["video"] if mine else ""})
        print("视频 %-3d %-30s 拍 %2d  已有 3D %2d  要补 %2d  片段 %d 段 / %.1f 秒"
              % (vid, (mine[0]["video"][:28] if mine else "-"), len(mine), covered, need,
                 len(merged), sum(b - a for a, b in merged)))

    with open(os.path.join(OUT, "list.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "segments.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(segs[0].keys()))
        w.writeheader()
        w.writerows(segs)

    n = len(rows)
    c = sum(r["in_3d"] for r in rows)
    print()
    print("=== 汇总 ===")
    print("8 个场次的标注 %d 条，其中发球 %d 条（不进二分、不上传）" % (len(all_man), n_serve))
    print("正反手拍 总数 %d（正 %d / 反 %d）"
          % (n, sum(r["y"] for r in rows), sum(1 - r["y"] for r in rows)))
    print("已有 3D 覆盖 %d，要补传 %d" % (c, n - c))
    print("补传片段 %d 段，合计 %.1f 秒" % (len(segs), sum(s["dur"] for s in segs)))
    print("写出 %s\\list.csv、segments.csv" % OUT)


if __name__ == "__main__":
    main()
