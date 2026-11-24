# -*- coding: utf-8 -*-
"""批量球台检测 + 画图 + 编号，供用户逐张筛准/不准。"""
import sys, os
from paths import DATA_ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import sqlite3
import table_detect as TD

DB = DATA_ROOT + "/platform\pingpong.db"
N = 27
PER_PAGE = 9

con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
con.row_factory = sqlite3.Row
# 每个机位取第一个有 stored_path 的视频
rows = con.execute("""
SELECT v.session_key sk, v.stored_path sp, v.width w, v.height h
FROM videos v
WHERE v.stored_path IS NOT NULL
GROUP BY v.session_key
ORDER BY MIN(v.id)
""").fetchall()
con.close()

cells = []
manifest = []
for i, r in enumerate(rows):
    if len(cells) >= N:
        break
    if not os.path.exists(r["sp"]):
        continue
    try:
        bg = TD.background(r["sp"])
        res = TD.detect_table(bg)
    except Exception as e:
        continue
    img = bg.copy()
    num = len(cells) + 1
    if res:
        c = res["corners"].astype(int)
        cv2.polylines(img, [c], True, (0, 255, 0), 3)
        for pt in c:
            cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), -1)
        tag = "#%d %s" % (num, r["sk"])
    else:
        tag = "#%d %s FAIL" % (num, r["sk"])
    cv2.putText(img, tag, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cells.append(cv2.resize(img, (480, 270)))
    manifest.append((num, r["sk"]))

# 拼九宫格，每 9 个一张
pages = []
for start in range(0, len(cells), PER_PAGE):
    page = cells[start:start + PER_PAGE]
    while len(page) < PER_PAGE:
        page.append(np.zeros_like(cells[0]))
    grid = [np.hstack(page[i:i + 3]) for i in range(0, PER_PAGE, 3)]
    pages.append(np.vstack(grid))

out_dir = DATA_ROOT
paths = []
for pi, pg in enumerate(pages):
    p = os.path.join(out_dir, "table_screen_%02d.jpg" % (pi + 1))
    ok = cv2.imwrite(p, pg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    paths.append((p, ok))

print("共", len(cells), "个机位，分", len(pages), "张图")
for p, ok in paths:
    print("  ", "OK" if ok else "FAIL", p)
print("\n编号 -> 机位名:")
for num, sk in manifest:
    print("  #%d %s" % (num, sk))
