#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量补球轨迹:给 reference_analysis 里每个已做姿态分析的视频生成 <名>_ball.csv。

有了它,2D 诊断界面(app_2d)对所有视频自动启用"球事件过滤真挥拍"。
只处理能从 dataset/ 反解出源视频的条目(英文命名可逆);跳过已有 CSV 的(幂等)。

用法:
    python batch_ball_tracks.py [--subsets forehand_drive backhand_push_block]
"""

import argparse
import glob
import os
import re
import sys
from video_io import open_video

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

ROOT = P.under("reference_analysis")
DATASET = P.under("dataset")
def resolve_source(tech, folder_name):
    """分析目录名 -> 源视频。

    【曾经的 bug】这里原本自己写了一份弱版:只在 dataset/<技术>/ 下面找。
    可 lessons/students 的视频躺在 dataset/unlabeled/ 里,于是这个脚本
    对它们一律返回 None,报"待处理 0 个视频"就退出了 —— 看起来像"都跑完了",
    其实一个都没跑。改为复用 make_scoring_package 里那份健壮的实现
    (依次找 子集/unlabeled/全库/原始中文目录,并处理非ASCII路径)。
    """
    import make_scoring_package as msp
    p = msp.resolve_source(tech, folder_name)
    return msp.ascii_video(p, folder_name) if p else None


def main():
    ap = argparse.ArgumentParser(description="批量补球轨迹CSV")
    ap.add_argument("--subsets", nargs="*", default=None,
                    help="只处理这些子集(默认: 所有与 dataset 技术同名的子集)")
    args = ap.parse_args()

    import cv2
    import numpy as np
    from ball_tracker import track_ball, detect_events

    subsets = args.subsets or [d for d in os.listdir(ROOT)
                               if os.path.isdir(os.path.join(DATASET, d))]
    todo = []
    for sub in subsets:
        for vd in sorted(glob.glob(os.path.join(ROOT, sub, "*"))):
            if not os.path.isdir(vd):
                continue
            name = os.path.basename(vd)
            if not glob.glob(os.path.join(vd, "*_angles.csv")):
                continue
            ball_csv = os.path.join(vd, f"{name}_ball.csv")
            if os.path.exists(ball_csv):
                continue
            src = resolve_source(sub, name)
            if src:
                todo.append((src, ball_csv))
    print(f"待处理 {len(todo)} 个视频")

    for k, (src, out_csv) in enumerate(todo, 1):
        print(f"[{k}/{len(todo)}] {os.path.basename(src)}", flush=True)
        try:
            cap = open_video(src)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            cap.release()
            track = track_ball(frames)
            n_det = int((~np.isnan(track[:, 0])).sum())
            import csv as _csv
            with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
                w = _csv.writer(f)
                w.writerow(["frame", "time_s", "x_px", "y_px"])
                for i, (x, y) in enumerate(track):
                    w.writerow([i, round(i / fps, 4),
                                "" if np.isnan(x) else round(float(x), 1),
                                "" if np.isnan(y) else round(float(y), 1)])
            print(f"    检出 {n_det}/{len(frames)} 帧 "
                  f"({n_det/max(1,len(frames))*100:.0f}%)", flush=True)
        except Exception as e:
            print(f"    [跳过] {e}", flush=True)
    print("全部完成")


if __name__ == "__main__":
    main()
