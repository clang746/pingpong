# -*- coding: utf-8 -*-
"""球台"大概位置"粗检测 —— 不追求精确四角，只判断球台在画面哪个区域。

复用 table_detect._quad_candidates 的候选四边形，但跳过白边/中线/边外反差
这些精细判据（它们把"框偏但位置对"的候选也毙掉了）。只按弱先验挑：
  - 球台在地上 → 中心在画面下半
  - 球台是画面里较大的块 → 面积适中
  - 整张台在画面内 → 不压边缘

输出球台大概中心 (cx, cy) 归一化坐标，供"定粗朝向"用。
"""
import sys
import os
import json
import sqlite3

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD

DB = DATA_ROOT + "/platform\pingpong.db"
CACHE = DATA_ROOT + "/table_cache"


def rough_table_center(bg):
    """→ (cx, cy, area_frac) 归一化，或 None"""
    h, w = bg.shape[:2]
    best = None
    try:
        cands = TD._quad_candidates(bg)
    except Exception:
        return None
    for quad, area in cands:
        if area > 0.55:
            continue
        c = quad.mean(axis=0)
        cx, cy = c[0] / w, c[1] / h
        if cy < 0.35:                      # 球台在地上，不在画面上方
            continue
        edge = sum(1 for p in quad
                   if p[0] <= 3 or p[1] <= 3 or p[0] >= w - 4 or p[1] >= h - 4)
        if edge > 1:                       # 台子被画面裁掉，位置不可信
            continue
        # 优先面积大、且中心在下半的候选
        score = area
        if best is None or score > best[0]:
            best = (score, cx, cy, area)
    return (best[1], best[2], best[3]) if best else None


def load_manifest():
    with open(os.path.join(CACHE, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-fail", action="store_true",
                    help="只测 detect_table 失败的机位")
    args = ap.parse_args()

    manifest = load_manifest()
    labels_path = DATA_ROOT + "/table_label_results.json"
    labels = json.load(open(labels_path, encoding="utf-8")) if os.path.exists(labels_path) else {}

    # 找视频路径：manifest 没有存 stored_path，从 db 反查
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    sp = {r["session_key"]: r["stored_path"]
          for r in con.execute("SELECT session_key, stored_path FROM videos "
                               "WHERE stored_path IS NOT NULL").fetchall()}
    con.close()

    targets = []
    for e in manifest:
        sk = e["session_key"]
        st = labels.get(sk, {}).get("status")
        if args.only_fail:
            if e.get("ok"):
                continue                       # 只测 detect_table 失败的
        elif st == "good":
            continue                           # 全量时跳过已知准的
        targets.append(e)
    if args.limit:
        targets = targets[:args.limit]

    ok_n, fail_n, cy_dist, cx_dist = 0, 0, [], []
    for i, e in enumerate(targets, 1):
        sk = e["session_key"]
        p = sp.get(sk)
        if not p or not os.path.exists(p):
            fail_n += 1
            continue
        try:
            bg = TD.background(p)
            r = rough_table_center(bg)
        except Exception:
            r = None
        if r:
            ok_n += 1
            cx, cy, area = r
            cx_dist.append(cx)
            cy_dist.append(cy)
        else:
            fail_n += 1
            print("[%d/%d] %s -> 无候选" % (i, len(targets), sk))
        if i % 20 == 0:
            print("  进度 %d/%d  覆盖 %d" % (i, len(targets), ok_n), flush=True)

    print("\n===== 粗检测结果 =====")
    print("目标机位 %d，给出大概中心 %d，仍失败 %d" % (len(targets), ok_n, fail_n))
    if cy_dist:
        cy = np.array(cy_dist)
        cx = np.array(cx_dist)
        print("中心 cy: 均值 %.2f  std %.2f  下半(>0.5)占比 %.0f%%"
              % (cy.mean(), cy.std(), (cy > 0.5).mean() * 100))
        print("中心 cx: 均值 %.2f  std %.2f" % (cx.mean(), cx.std()))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
