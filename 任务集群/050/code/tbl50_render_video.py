# -*- coding: utf-8 -*-
"""把「视频级持续标注」那一轮（任务-050 第十五节）的逐帧四角烧进视频，给核对台看。

用户 11-21：要「视频上一直附着有一个框」的版式，不要一张张静图。
四角来自 /gemini/data-1/tbl50_human/tracks_all.json（58 段、逐帧 0..n-1、960 宽空间）。
为了体积和播放流畅：输出 640 宽、~10 fps、H.264（crf 30）。

用法：
  python tbl50_render_video.py --shard 0 --of 4
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human"
OUT = os.path.join(A, "page_video")
FFMPEG = "/gemini/code/envs/d1_video_check/bin/ffmpeg"
COL = (60, 200, 60)
COR = (40, 40, 230)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--vids", default="", help="只渲染这些视频，逗号分隔")
    ap.add_argument("--tracks", default=os.path.join(A, "tracks_stab.json"))
    ap.add_argument("--outdir", default=os.path.join(A, "page_video2"))
    ap.add_argument("--quad-space", default="960", choices=("960", "orig"),
                    help="四角在 960 宽空间还是原视频像素")
    a = ap.parse_args()
    global OUT
    OUT = a.outdir
    os.makedirs(OUT, exist_ok=True)

    # 用时间稳定化之后的四角（用户 11-22 反馈：框在飘/点歪），并遵守 show 标记（宁缺毋滥）
    _t = json.load(open(a.tracks, encoding="utf-8"))
    T = _t["videos"] if "videos" in _t else _t
    M = {r["video_id"]: r for r in json.load(open(os.path.join(A, "vid_meta.json"), encoding="utf-8"))}
    if a.vids:
        vids = [x.strip() for x in a.vids.split(",") if x.strip()]
    else:
        vids = [v for i, v in enumerate(sorted(T, key=int)) if i % a.of == a.shard]

    for k, vid in enumerate(vids):
        dst = os.path.join(OUT, "v%s.mp4" % vid)
        if os.path.exists(dst) and os.path.getsize(dst) > 20000:
            print("[%d/%d] v%s 已有，跳过" % (k + 1, len(vids), vid), flush=True)
            continue
        src = "/gemini/data-1/videos/v%s.mp4" % vid
        if not T[vid].get("ok") or not T.get(vid, {}).get("frames"):
            print("v%s 无逐帧结果，跳过" % vid, flush=True)
            continue
        meta = M[int(vid)]
        W0, H0 = meta["W"], meta["H"]
        fps = meta["fps"] or 30.0
        stride = max(1, int(round(fps / a.fps)))
        ow = a.width
        oh = int(round(H0 * ow / float(W0) / 2.0)) * 2
        cap = cv2.VideoCapture(src)
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "%dx%d" % (ow, oh), "-r", str(a.fps), "-i", "-",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        idx, n_out = 0, 0
        frames = T[vid]["frames"]
        show = T[vid].get("show", {})
        sc = (ow / 960.0) if a.quad_space == "960" else (ow / float(W0))
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if idx % stride:
                idx += 1
                continue
            q = frames.get(str(idx))
            img = cv2.resize(fr, (ow, oh), interpolation=cv2.INTER_AREA)
            if q is not None and show.get(str(idx), 1):
                pts = (np.asarray(q, float).reshape(-1, 2) * sc).astype(np.int32)
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, COL, 2, cv2.LINE_AA)
                for p in pts:
                    cv2.circle(img, tuple(p), 3, COR, -1, cv2.LINE_AA)
            cv2.putText(img, "v%s  %.1fs" % (vid, idx / fps), (6, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
            try:
                proc.stdin.write(img.tobytes())
            except Exception:
                break
            idx += 1
            n_out += 1
        cap.release()
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait()
        print("[%d/%d] v%s  %dx%d %.1fs → %d 帧 %.1f MB"
              % (k + 1, len(vids), vid, ow, oh, meta["dur"], n_out,
                 os.path.getsize(dst) / 1e6 if os.path.exists(dst) else -1), flush=True)
    print("SHARD_OK %d/%d" % (a.shard, a.of))


if __name__ == "__main__":
    main()
