# -*- coding: utf-8 -*-
"""58 段视频的元信息：帧数、fps、原始尺寸（ctrack 的 n 是否等于视频总帧数）。"""
import json

import cv2

T = json.load(open("/gemini/data-1/tbl50_human/tracks_all.json", encoding="utf-8"))
rows = []
tot = 0.0
for vid in sorted(T, key=int):
    n = int(T[vid]["n"])
    p = "/gemini/data-1/videos/v%s.mp4" % vid
    cap = cv2.VideoCapture(p)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = cnt / fps if fps else 0
    tot += dur
    rows.append(dict(video_id=int(vid), n=n, frames=cnt, fps=round(float(fps), 3),
                     W=w, H=h, dur=round(dur, 1), ok=T[vid].get("ok")))
print("段数 %d，总时长 %.1f 分钟" % (len(rows), tot / 60.0))
print("n 与视频总帧数不一致的：", [(r["video_id"], r["n"], r["frames"]) for r in rows if abs(r["n"] - r["frames"]) > 2][:8])
print("分辨率分布：", sorted({(r["W"], r["H"]) for r in rows}))
print("fps 分布：", sorted({r["fps"] for r in rows}))
print("最长 3：", sorted(rows, key=lambda r: -r["dur"])[:3])
json.dump(rows, open("/gemini/data-1/tbl50_human/vid_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("META_OK")
