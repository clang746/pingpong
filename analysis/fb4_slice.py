#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-020 第 2 步（本机侧）：切片段，**按实际大小控制 30 MB**。

顺序照任务单：先放全部正手，再一段一段地放陪考反手，累计到 30 MB 就停。
切片做法照 019（按帧号逐帧读 → rawvideo 管道 → ffmpeg 重编码），片段第 k 帧就是原视频第 keep[k] 帧。

产物：`_wb_020\\upload\\<vid>_s<i>.mp4`、`<vid>_s<i>_kp.npz`、`manifest.csv`
"""

import csv
import glob
import os
import subprocess
import sys

import cv2
import numpy as np

OUT = r"E:\pingpong_data\_wb_020"
UP = os.path.join(OUT, "upload")
HALF = 0.75
LIMIT_MB = 30.0


def load_kp(work_dir):
    f = glob.glob(os.path.join(work_dir, "*_keypoints.npz"))[0]
    d = np.load(f, allow_pickle=True)
    return (d["kpts"], d["scores"], np.asarray(d["frames"]).astype(np.int64),
            float(np.asarray(d["fps"]).ravel()[0]))


def main():
    os.makedirs(UP, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(OUT, "pick.csv"), encoding="utf-8-sig")))
    byv = {}
    for r in rows:
        byv.setdefault(int(r["video_id"]), []).append(r)

    # 先算每个视频的片段（窗口合并），标一下这段里有没有正手
    plan = []
    for vid, rs in sorted(byv.items()):
        fps = float(rs[0]["fps"]) if rs[0]["fps"] else load_kp(rs[0]["work_dir"])[3]
        wins = sorted((int(round((float(r["t"]) - HALF) * fps)),
                       int(round((float(r["t"]) + HALF) * fps))) for r in rs)
        merged = []
        for a, b in wins:
            if merged and a <= merged[-1][1] + 2:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            has_f = any(r["cat"] == "正手" and a <= int(round(float(r["t"]) * fps)) <= b
                        for r in rs)
            n_f = sum(1 for r in rs if r["cat"] == "正手"
                      and a <= int(round(float(r["t"]) * fps)) <= b)
            n_b = sum(1 for r in rs if r["cat"] == "反手"
                      and a <= int(round(float(r["t"]) * fps)) <= b)
            plan.append({"vid": vid, "a": a, "b": b, "has_f": has_f, "fps": fps,
                         "n_f": n_f, "n_b": n_b, "wd": rs[0]["work_dir"]})

    import sqlite3
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro",
                          uri=True, timeout=30)
    SRC = {r[0]: r[1] for r in con.execute("SELECT id, stored_path FROM videos")}
    HGT = {r[0]: int(r[1] or 720) for r in con.execute("SELECT id, height FROM videos")}
    con.close()

    # 正手段先切；反手段按「分辨率低的、短的」优先，同样 30 MB 能多放几段
    f_segs = [p for p in plan if p["has_f"]]
    b_segs = sorted([p for p in plan if not p["has_f"]],
                    key=lambda p: (HGT.get(p["vid"], 720), p["b"] - p["a"]))
    order = f_segs + b_segs

    man, total, skipped = [], 0.0, []
    for p in order:
        vid, a, b, fps = p["vid"], p["a"], p["b"], p["fps"]
        kpts, scores, frames, fps2 = load_kp(p["wd"])
        a, b = max(0, a), min(len(frames) - 1, b)
        keep = np.arange(a, b + 1)
        name = "%d_s%d" % (vid, sum(1 for m in man if m["video_id"] == vid) + 1)
        out_mp4 = os.path.join(UP, name + ".mp4")
        src = SRC[vid]
        cap = cv2.VideoCapture(src)
        Wi, Hi = int(cap.get(3)), int(cap.get(4))
        okopen = cap.isOpened() and Wi > 0 and Hi > 0
        cap.release()
        if not okopen:
            skipped.append((name, 0.0, p["n_f"], p["n_b"], "视频打不开: " + src))
            print("!! %s 视频打不开，跳过：%s" % (name, src))
            continue
        cap = cv2.VideoCapture(src)
        pos = 0
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", "%dx%d" % (Wi, Hi), "-r", "%.6f" % fps, "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
             "-an", out_mp4], stdin=subprocess.PIPE)
        for fi in keep:
            while pos < fi:
                cap.grab()
                pos += 1
            ok, img = cap.read()
            pos += 1
            if not ok:
                break
            ff.stdin.write(img.tobytes())
        ff.stdin.close()
        ff.wait()
        cap.release()
        mb = os.path.getsize(out_mp4) / 1e6
        if total + mb > LIMIT_MB:
            os.remove(out_mp4)
            skipped.append((name, round(mb, 2), p["n_f"], p["n_b"], "超 30 MB"))
            continue
        total += mb
        np.savez(os.path.join(UP, name + "_kp.npz"), kpts=kpts[keep], scores=scores[keep],
                 frames=frames[keep], fps=np.float64(fps),
                 ranges=np.array([[a, b]]))
        man.append({"file": name + ".mp4", "video_id": vid, "start_s": round(a / fps, 2),
                    "end_s": round(b / fps, 2), "frames": int(len(keep)),
                    "n_fore": p["n_f"], "n_back": p["n_b"], "size_mb": round(mb, 2),
                    "w": Wi, "h": Hi, "fps": round(fps, 3)})
        print("%-12s 视频#%-3d %6.2f-%6.2f s  帧 %4d  正 %d 反 %d  %5.2f MB  累计 %.2f"
              % (name, vid, a / fps, b / fps, len(keep), p["n_f"], p["n_b"], mb, total))

    with open(os.path.join(UP, "manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(man[0].keys()))
        w.writeheader()
        w.writerows(man)

    print()
    print("片段 %d 个，合计 %.2f MB（上限 %.0f）" % (len(man), total, LIMIT_MB))
    print("覆盖 正手 %d 拍 / 反手 %d 拍" % (sum(m["n_fore"] for m in man),
                                           sum(m["n_back"] for m in man)))
    if skipped:
        print("因超上限跳过 %d 段：%s" % (len(skipped), skipped[:10]))
    if sum(m["n_fore"] for m in man) == 0:
        print("!! 正手一段都没切出来，停。")


if __name__ == "__main__":
    main()
