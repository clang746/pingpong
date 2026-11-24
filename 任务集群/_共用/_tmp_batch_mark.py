# -*- coding: utf-8 -*-
"""批量跑 detect_table，画多个不同机位的球台标定，拼成一张图供用户筛。"""
import sys, os
from paths import DATA_ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import sqlite3
import table_detect as TD

p = DATA_ROOT + "/platform\pingpong.db"
con = sqlite3.connect("file:" + p.replace("\\", "/") + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row
rows = con.execute("""
SELECT orig_name, stored_path, session_key, width, height
FROM videos
WHERE work_dir IS NOT NULL AND stored_path IS NOT NULL
ORDER BY id
""").fetchall()
con.close()

# 按 session_key 去重，取前 6 个不同机位
seen = set()
picked = []
for r in rows:
    sk = r["session_key"]
    if sk in seen:
        continue
    seen.add(sk)
    if os.path.exists(r["stored_path"]):
        picked.append(r)
    if len(picked) >= 6:
        break

print("选取", len(picked), "个不同机位:")
cells = []
for r in picked:
    video = r["stored_path"]
    print("  ", r["session_key"], "->", os.path.basename(video))
    try:
        bg = TD.background(video)
        res = TD.detect_table(bg)
    except Exception as e:
        print("      异常:", e)
        continue
    img = bg.copy()
    tag = r["session_key"]
    if res:
        c = res["corners"].astype(int)
        cv2.polylines(img, [c], True, (0, 255, 0), 3)
        for i, pt in enumerate(c):
            cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)
        tag += "  c%.0f w%.0f" % (100 * res["center"], 100 * res["white"])
    else:
        tag += "  FAIL:" + TD.last_reason()[:20]
    cv2.putText(img, tag, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cells.append(cv2.resize(img, (480, 270)))

if cells:
    while len(cells) % 3:
        cells.append(np.zeros_like(cells[0]))
    grid = [np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)]
    big = np.vstack(grid)
    out = DATA_ROOT + "/table_batch_check.jpg"
    ok = cv2.imwrite(out, big, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved:", ok, out)
else:
    print("无可用视频")
