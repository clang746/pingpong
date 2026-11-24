#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032 第 3 步：从 83 张难画面生成短片段清单 `_wb_032\\clips.csv`。

每张难画面取前后各 1.5 秒；同一段视频里重叠（或间隔 <2 秒）的片段合并。
每段帧数不少于 2 秒（兜底）。只列清单，不剪视频——剪片在服务器跑的时候做。

输入：
- E:/pingpong_data/_wb_025/挑中的画面.csv
- E:/pingpong_data/_wb_012/camera_segments.json（fps；视频 21 用平台库只读补）
输出：
- E:/pingpong_data/_wb_032/clips.csv，列：video_id,session_key,start_frame,end_frame,
  frames_ids(含的难画面帧号，分号分隔),fps,duration_s
"""
import csv
import json
import os
import sqlite3

PICKED = r"E:\pingpong_data\_wb_025\挑中的画面.csv"
CAMSEG = r"E:\pingpong_data\_wb_012\camera_segments.json"
OUT = r"E:\pingpong_data\_wb_032\clips.csv"
PAD_S = 1.5          # 前后各 1.5 秒
MIN_S = 2.0          # 合并后每段最少 2 秒
GAP_S = 2.0          # 间隔小于 2 秒就合并


def main():
    rows = list(csv.DictReader(open(PICKED, encoding="utf-8-sig")))
    camseg = json.load(open(CAMSEG, encoding="utf-8"))

    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro", uri=True)
    db = {r[0]: r[1:] for r in con.execute("SELECT id,fps,n_frames FROM videos")}
    con.close()

    by_vid = {}
    for r in rows:
        vid = r["video_id"]
        fps = (camseg.get(r["session_key"], {}).get("fps")) or db.get(int(vid), (0, 0))[0]
        by_vid.setdefault(vid, {"fps": fps, "n": db.get(int(vid), (0, 0))[1],
                                "sess": r["session_key"], "items": []})
        by_vid[vid]["items"].append((int(r["frame"]), r["category"]))

    out_rows = []
    for vid, info in sorted(by_vid.items(), key=lambda kv: int(kv[0])):
        fps = info["fps"] or 30.0
        n_total = info["n"] or 0
        pad = round(PAD_S * fps)
        min_len = round(MIN_S * fps)
        gap = round(GAP_S * fps)
        fs = sorted(f for f, _ in info["items"])
        # 合并
        segs = []
        for f in fs:
            s, e = max(0, f - pad), (min(n_total - 1, f + pad) if n_total else f + pad)
            if segs and s <= segs[-1][1] + gap:
                segs[-1][1] = max(segs[-1][1], e)
                segs[-1][2].append(f)
            else:
                segs.append([s, e, [f]])
        # 兜底：每段不少于 2 秒
        for s in segs:
            if s[1] - s[0] + 1 < min_len:
                grow = (min_len - (s[1] - s[0] + 1)) // 2
                s[0] = max(0, s[0] - grow)
                s[1] = s[1] + grow if not n_total else min(n_total - 1, s[1] + grow)
        for s, e, ids in segs:
            out_rows.append({
                "video_id": vid, "session_key": info["sess"],
                "start_frame": s, "end_frame": e,
                "frames_ids": ";".join(str(x) for x in sorted(set(ids))),
                "n_hard": len(ids), "fps": round(fps, 2),
                "duration_s": round((e - s + 1) / fps, 2),
            })

    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    total_hard = sum(r["n_hard"] for r in out_rows)
    print(f"视频 {len(out_rows) and len(set(r['video_id'] for r in out_rows))} 段 → 片段 {len(out_rows)} 条，"
          f"覆盖难画面 {total_hard}/83")
    for r in out_rows:
        print(f"  v{r['video_id']}: {r['start_frame']}-{r['end_frame']} "
              f"({r['duration_s']}s, {r['n_hard']} 张难画面)")


if __name__ == "__main__":
    main()
