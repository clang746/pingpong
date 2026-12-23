#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T3Set：把「每一拍的击球时刻」展开成一条条片段。

T3Set 的标注在 `<受试者>/<技术>/round_XX/pose/aligned_downsampled.json`：
每个 round 是一条多球训练，里面 16～27 拍，每拍只给一个 `stroke_time_in_video`
（击球时刻，挂钟时间）和 11 帧下采样骨架（33 点，归一化坐标，不是我们要的 26 点）。
所以片段 = 击球时刻前后各 0.5 秒，帧号按视频实测 fps 换算。

用法：
    python analysis/pub_parse.py --t3set E:/pingpong_data/_wb_017/_dl/t3set \
        --cd E:/pingpong_data/_wb_017/_dl/cd.json \
        --probe E:/pingpong_data/_wb_017/_dl/probe.csv \
        --out E:/pingpong_data/_wb_017/pub_segments_T3Set.csv
"""
import argparse
import collections
import csv
import json
import os
import re
from datetime import datetime, timedelta

ROOT = "T3Set_release_full_data/"
DEF_FPS, DEF_W, DEF_H = 60.0, 1920, 1080
HALF = 0.5          # 片段前后各留 0.5 秒


def parse_clock(s):
    return datetime.strptime(s, "%Y:%m:%d %H:%M:%S.%f")


def parse_name(s):
    """视频文件名里的起始钟点，形如 2024-03-13 20-02-05（可能带 ' (2)' 后缀）。"""
    m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2})", s)
    if not m:
        raise ValueError(f"文件名里没有钟点：{s}")
    return datetime.strptime(m.group(1), "%Y-%m-%d %H-%M-%S")


def load_videos(cd_path):
    """round 目录 → [(view, 文件名, 相对路径)]，按文件名（=起始钟点）排序。"""
    ents = [e for e in json.load(open(cd_path, encoding="utf-8")) if e["usz"] > 0]
    out = collections.defaultdict(list)
    for e in ents:
        n = e["name"]
        if not n.lower().endswith((".mkv", ".mp4")):
            continue
        rel = n[len(ROOT):] if n.startswith(ROOT) else n
        p = rel.split("/")
        if len(p) < 6 or p[3] != "video":
            continue
        out["/".join(p[:3])].append((p[4], p[-1], rel))
    for k in out:
        out[k].sort(key=lambda x: x[1])
    return out


def load_probe(path):
    """视频相对路径 → (fps, w, h, n_frames)。"""
    m = {}
    if not path or not os.path.exists(path):
        return m
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            m[r["rel"]] = (float(r["fps"]), int(r["w"]), int(r["h"]), int(r["n"]))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t3set", default=r"E:\pingpong_data\_wb_017\_dl\t3set")
    ap.add_argument("--cd", default=r"E:\pingpong_data\_wb_017\_dl\cd.json")
    ap.add_argument("--probe", default=r"E:\pingpong_data\_wb_017\_dl\probe.csv")
    ap.add_argument("--out", default=r"E:\pingpong_data\_wb_017\pub_segments_T3Set.csv")
    a = ap.parse_args()

    videos = load_videos(a.cd)
    probe = load_probe(a.probe)
    rows, skipped = [], collections.Counter()
    per_tech = collections.Counter()

    for subj in sorted(os.listdir(a.t3set)):
        sdir = os.path.join(a.t3set, subj)
        if not os.path.isdir(sdir):
            continue
        for tech in sorted(os.listdir(sdir)):
            tdir = os.path.join(sdir, tech)
            if not os.path.isdir(tdir):
                continue
            for rnd in sorted(os.listdir(tdir)):
                jf = os.path.join(tdir, rnd, "pose", "aligned_downsampled.json")
                if not os.path.exists(jf):
                    continue
                key = f"{subj}/{tech}/{rnd}"
                cand = videos.get(key, [])
                if not cand:
                    skipped["no_video"] += 1
                    continue
                # 主视角优先取 remote（侧面固定机位），没有就取 right
                views = [c for c in cand if c[0] == "remote"] or [c for c in cand if c[0] == "right"] or cand
                views = sorted(views, key=lambda x: x[1])
                strokes = json.load(open(jf, encoding="utf-8"))
                for i, s in enumerate(strokes):
                    t = parse_clock(s["stroke_time_in_video"])
                    pick = None
                    # 本机已经拿到实测时长的视频优先按"时间落在视频区间内"来定，
                    # 这样能把同一 round 的另一段视频也用上，样本不会全挤在一个人身上
                    for view, name, rel in views:
                        pr = probe.get(rel)
                        if not pr or not pr[3]:
                            continue
                        st = parse_name(os.path.splitext(name)[0])
                        if st <= t <= st + timedelta(seconds=pr[3] / pr[0]):
                            pick = (view, name, rel)
                            break
                    if pick is None:
                        for view, name, rel in views:
                            if parse_name(os.path.splitext(name)[0]) <= t:
                                pick = (view, name, rel)
                    if pick is None:
                        skipped["before_first_video"] += 1
                        continue
                    fps, w, h, n = probe.get(pick[2], (DEF_FPS, DEF_W, DEF_H, 0))
                    off = (t - parse_name(os.path.splitext(pick[1])[0])).total_seconds()
                    if n and off > n / fps:
                        skipped["after_video_end"] += 1
                        continue
                    sf = max(0, int(round((off - HALF) * fps)))
                    ef = int(round((off + HALF) * fps))
                    if n:
                        ef = min(ef, n - 1)
                    if ef <= sf:
                        skipped["empty"] += 1
                        continue
                    rows.append(dict(
                        dataset="T3Set", clip_id=f"t3s_{subj[-4:]}_{tech}_{rnd[-2:]}_{i:02d}",
                        src_video=pick[2], start_frame=sf, end_frame=ef,
                        fps=fps, width=w, height=h, label_raw=tech, player="unknown",
                    ))
                    per_tech[tech] += 1

    rows.sort(key=lambda r: (r["label_raw"], r["src_video"], r["start_frame"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "clip_id", "src_video", "start_frame",
                                          "end_frame", "fps", "width", "height",
                                          "label_raw", "player"])
        w.writeheader()
        w.writerows(rows)
    print(f"片段 {len(rows)} 条 → {a.out}")
    for k, v in sorted(per_tech.items(), key=lambda kv: -kv[1]):
        print(f"  {k:10s} {v:5d}")
    print("跳过：", dict(skipped))
    print(f"覆盖视频 {len({r['src_video'] for r in rows})} 个")


if __name__ == "__main__":
    main()
