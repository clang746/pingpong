# -*- coding: utf-8 -*-
"""把球台四角画到背景帧：红=人工标定，蓝=detect_table 自动检测，让用户核对。"""
import sys, os
from paths import DATA_ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import table_detect as TD

VIDEO = DATA_ROOT + "/dataset\backhand_push_block\ball_trajectory__side__002.mp4"
HUMAN = np.array([[255, 531], [415, 406], [966, 406], [1156, 530]], float)
OUT = DATA_ROOT + "/table_mark_check.jpg"

bg = TD.background(VIDEO)
img = bg.copy()

# 红 = 人工标定
cv2.polylines(img, [HUMAN.astype(int)], True, (0, 0, 255), 3)
for i, p in enumerate(HUMAN.astype(int)):
    cv2.circle(img, (int(p[0]), int(p[1])), 9, (0, 0, 255), -1)
    cv2.putText(img, "H%d" % i, (int(p[0]) + 14, int(p[1]) + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

# 蓝 = 自动检测
res = TD.detect_table(bg)
if res:
    c = res["corners"].astype(int)
    cv2.polylines(img, [c], True, (255, 0, 0), 3)
    for i, p in enumerate(c):
        cv2.circle(img, (int(p[0]), int(p[1])), 9, (255, 0, 0), -1)
        cv2.putText(img, "A%d" % i, (int(p[0]) + 14, int(p[1]) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.putText(img, "auto: center %.0f%% white %.0f%% aspect %s"
                % (100 * res["center"], 100 * res["white"],
                   ("%.2f" % res["aspect"]) if res["aspect"] else "n/a"),
                (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    print("auto corners:", c.tolist())
else:
    cv2.putText(img, "auto: 检测失败 " + TD.last_reason(), (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    print("auto 检测失败:", TD.last_reason())

cv2.putText(img, "red=human  blue=auto", (14, img.shape[0] - 18),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
ok = cv2.imwrite(OUT, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("saved:", ok, OUT)
if not ok:
    print("!! imwrite 失败，改用 imencode 写")
    ext = os.path.splitext(OUT)[1]
    buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    with open(OUT, "wb") as f:
        f.write(buf.tobytes())
    print("imencode saved:", os.path.exists(OUT))
