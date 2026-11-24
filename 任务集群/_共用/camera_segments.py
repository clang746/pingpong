"""镜头位移分段：算出每个场次哪些时间段镜头是静止的。

做法：相位相关（cv2.phaseCorrelate）逐段估计相邻采样帧的平移量，480×270 缩略图。
判据：|位移| ≤ 0.25 px/帧（缩略图尺度）算"静止"，连续静止 ≥ 3 秒算一段可用片段。

为什么只做平移：手持摇镜主要是平移；旋转会让整幅图的行列相关性下降，相位相关的响应值同时掉，
所以把"响应值低"也当成不可用。

产物：`<DATA_ROOT>/_wb_011\\camera_segments.json`
只读视频，不写库。
"""
import json
import os
import sqlite3

import cv2
import numpy as np
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_011"
STEP = 5               # 每 5 帧采一次
SCALE = (480, 270)
STILL = 0.25           # px/帧（缩略图尺度）
MIN_SEC = 3.0


def main():
    pnp = json.load(open(os.path.join(D, "session_pnp.json"), encoding="utf-8"))
    con = sqlite3.connect("file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    out = {}
    print("%-28s %6s %8s %10s %s" % ("场次", "帧", "中位px/帧", "累计px@1920", "最长静止段"))
    for sk, p in pnp.items():
        vid = p["video"]
        row = con.execute("SELECT stored_path, fps FROM videos WHERE id=?", (vid,)).fetchone()
        cap = cv2.VideoCapture(row["stored_path"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = row["fps"] or 30.0
        win = cv2.createHanningWindow(SCALE, cv2.CV_32F)
        prev = None
        mags = []          # 每个采样的 |位移| px/帧
        idx = 0
        i = 0
        while i < n:
            if not cap.grab():
                break
            if i % STEP == 0:
                ok, img = cap.retrieve()
                if not ok:
                    break
                g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), SCALE)
                g = cv2.GaussianBlur(g, (5, 5), 0)
                if prev is not None:
                    (dx, dy), _ = cv2.phaseCorrelate(np.float32(prev), np.float32(g), win)
                    mags.append(float(np.hypot(dx, dy) / STEP))
                    idx += 1
                prev = g
            i += 1
        cap.release()
        if not mags:
            continue
        m = np.array(mags)
        # 找最长连续静止段
        still = m <= STILL
        best = (0, 0)
        run = 0
        for j, s in enumerate(still):
            if s:
                run += 1
                if run > best[1] - best[0]:
                    best = (j - run + 1, j)
            else:
                run = 0
        span = (best[1] - best[0] + 1) * STEP / fps if best[1] > best[0] else 0.0
        out[sk] = dict(frames=n, fps=float(fps), median_px_per_frame=float(np.median(m)),
                       cum_px_1920=float(m.sum() * 4), still_ratio=float(still.mean()),
                       longest_still_sec=float(span),
                       longest_still_range_frame=[int(best[0] * STEP), int(best[1] * STEP)],
                       mags=[round(float(x), 3) for x in m])
        print("%-28s %6d %8.3f %10.0f   %.1f s（帧 %d–%d），静止占比 %.0f%%" % (
            sk, n, np.median(m), m.sum() * 4, span, best[0] * STEP, best[1] * STEP, 100 * still.mean()))

    json.dump(out, open(os.path.join(D, "camera_segments.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print("\n写出", os.path.join(D, "camera_segments.json"))


if __name__ == "__main__":
    main()
