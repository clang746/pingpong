# -*- coding: utf-8 -*-
"""预计算（多进程并行）：遍历所有机位，跑 detect_table，缓存背景帧+检测结果。

标注流水线只读缓存，秒开。本脚本多进程并行，约 1~2 分钟跑完全量。

用法：
  python analysis/table_precompute.py --limit 5   # 先试跑 5 个
  python analysis/table_precompute.py             # 全量
  python analysis/table_precompute.py --workers 8 # 指定进程数
"""
import sys
import os
import json
import argparse
import sqlite3
import multiprocessing as mp

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD

DB = DATA_ROOT + "/platform\pingpong.db"
CACHE_DIR = DATA_ROOT + "/table_cache"
SCALE = 0.5          # 缩到一半跑 detect_table，快约 4 倍


def load_videos():
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute("""
        SELECT session_key sk, stored_path sp, width w, height h
        FROM videos
        WHERE stored_path IS NOT NULL AND session_key IS NOT NULL
        GROUP BY session_key
        ORDER BY MIN(id)
    """).fetchall()
    con.close()
    return [dict(r) for r in rows]


def _process(args):
    """单个机位：background + detect_table + 画框 + 写 jpg。→ manifest 条目"""
    i, r = args
    sp = r["sp"]
    entry = {"idx": i, "session_key": r["sk"], "ok": False,
             "corners": [], "flip": False, "focal": None}
    if not os.path.exists(sp):
        return entry
    try:
        bg = TD.background(sp)
        small = cv2.resize(bg, None, fx=SCALE, fy=SCALE)
        res = TD.detect_table(small)
    except Exception as e:
        entry["err"] = str(e)[:60]
        return entry

    if res:
        corners = (np.array(res["corners"], float) / SCALE).tolist()
        entry.update({"ok": True, "corners": corners,
                      "flip": bool(res["flip"]),
                      "focal": float(res["focal"]) if res.get("focal") else None,
                      "center": float(res["center"]), "white": float(res["white"])})
        info = "c%.0f w%.0f" % (100 * res["center"], 100 * res["white"])
    else:
        info = "FAIL:" + TD.last_reason()[:30]

    img = bg.copy()
    if entry["ok"]:
        c = np.array(corners, int)
        cv2.polylines(img, [c], True, (0, 255, 0), 3)
        for pt in c:
            cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)
    cv2.putText(img, "#%d %s  %s" % (i, r["sk"], info),
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    img_path = os.path.join(CACHE_DIR, "img_%04d.jpg" % i)
    if not cv2.imwrite(img_path, img, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        # 极端情况回退 imencode
        buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        with open(img_path, "wb") as f:
            f.write(buf.tobytes())
    entry["img"] = os.path.basename(img_path)
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    videos = load_videos()
    if args.limit:
        videos = videos[:args.limit]
    os.makedirs(CACHE_DIR, exist_ok=True)
    nw = args.workers or min(6, mp.cpu_count() or 4)

    print("共 %d 机位，%d 进程并行..." % (len(videos), nw))
    manifest = []
    done = 0
    with mp.Pool(nw) as pool:
        for entry in pool.imap_unordered(_process, enumerate(videos, 1)):
            manifest.append(entry)
            done += 1
            if done % 20 == 0 or done == len(videos):
                print("  %d/%d" % (done, len(videos)), flush=True)

    manifest.sort(key=lambda e: e["idx"])
    with open(os.path.join(CACHE_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    ok = sum(1 for e in manifest if e["ok"])
    print("\n完成：缓存 %d 机位，detect_table 成功 %d / 失败 %d"
          % (len(manifest), ok, len(manifest) - ok))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
