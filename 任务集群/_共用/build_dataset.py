#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把挑战杯视频重组成"英文命名 + 按技术动作归类"的数据集树,供批量处理/训练用。

关键设计(受磁盘限制):
    E 盘只剩几 GB,源视频 6.9GB → **不能复制**。改用**硬链接**(os.link):
    同一份视频字节在 NTFS 上被两个路径引用,零额外磁盘,原文件原封不动。
    删任一个名字另一个仍在(inode 引用计数),安全。

产出:
    <DATA_ROOT>/dataset\\<技术英文名>\\<来源>__<视角>__NNN.<ext>   (硬链接)
    <DATA_ROOT>/dataset\\manifest.csv                              (中英对照+标签+规格)
    控制台打印每技术/每来源计数

分类逻辑:
    - 技术: 从文件名关键词判定(顺序敏感,具体优先)。文件名不含技术信息的
      (如"1.mp4""视频3.mp4"这类多拍训练录像)归入 unlabeled/,留待用打标签表人工标注。
    - 来源: 顶层目录(王老师=wang_teaching / 校队=school_team / …)
    - 视角: 文件名里的 侧面/后方/正面/特写 等(球的轨迹子集有)

用法:
    python build_dataset.py [--root 源目录] [--out 目标] [--dry-run]
"""

import argparse
import csv
import os
import re
from collections import Counter

import cv2
from video_io import open_video
from paths import DATA_ROOT

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".MP4", ".MOV", ".flv")

# 技术分类规则(顺序敏感,先具体后一般):每条 = (需全部命中的关键词, 英文slug, 中文名)
TECH_RULES = [
    (["前冲弧圈"], "forehand_loop_drive", "正手前冲弧圈"),
    (["高吊弧圈"], "forehand_loop_slow", "正手高吊弧圈"),
    (["侧身"], "pivot_forehand", "侧身正手攻"),
    (["滑板"], "forehand_glide", "正手滑板攻"),
    (["左推右攻"], "combo_push_attack", "左推右攻"),
    (["平击发球"], "serve_flat", "正手平击发球"),
    (["发", "侧下旋"], "serve_side_backspin", "发侧下旋球"),
    (["发", "侧上"], "serve_side_topspin", "发侧上旋球"),
    (["发", "下旋"], "serve_backspin", "发下旋球"),
    (["发球"], "serve", "发球"),
    (["快拨"], "backhand_flick", "反手快拨"),
    (["远攻"], "backhand_far_attack", "反手远攻"),
    (["反手", "扣杀"], "backhand_smash", "反手扣杀"),
    (["扣杀"], "forehand_smash", "正手扣杀"),
    (["反手", "快攻"], "backhand_drive", "反手快攻"),
    (["正手", "快攻"], "forehand_drive", "正手快攻"),
    (["推挡"], "backhand_push_block", "反手推挡"),
    (["反手", "慢搓"], "backhand_push_short", "反手慢搓"),
    (["反手", "搓"], "backhand_push_short", "反手搓球"),
    (["正手", "搓"], "forehand_push_short", "正手快搓"),
    (["反手", "弧圈"], "backhand_loop", "反手弧圈"),
    (["弧圈"], "forehand_loop", "正手弧圈"),
    (["拉球"], "forehand_loop", "正手拉球"),
    (["拉攻"], "forehand_loop", "正手拉攻"),
    (["拉"], "forehand_loop", "正手拉球"),
    (["正手攻"], "forehand_drive", "正手攻球"),
    (["反手攻"], "backhand_drive", "反手攻球"),
    (["正手"], "forehand_drive", "正手攻球"),
]

VIEW_RULES = [(["正侧面"], "front_side"), (["侧面"], "side"),
              (["后方"], "back"), (["背面"], "back"), (["正面"], "front"),
              (["特写"], "closeup"), (["全景"], "wide")]

SOURCE_MAP = {
    "王老师的教学视频": "wang_teaching", "校队训练": "school_team",
    "球的轨迹": "ball_trajectory", "看见自己": "students",
    "乒乓教学": "lessons", "赛事": "matches",
}


def classify(name, rules, default=None):
    for keys, *labels in rules:
        if all(k in name for k in keys):
            return labels
    return [default] if not isinstance(default, tuple) else list(default)


def dedup_key(path):
    base = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"-[0-9a-f]{6,}$", "", base)


def source_of(root, path):
    rel = os.path.relpath(path, root)
    top = rel.split(os.sep)[0]
    return SOURCE_MAP.get(top, re.sub(r"[^A-Za-z0-9]", "", top) or "other")


def main():
    ap = argparse.ArgumentParser(description="重组为英文归类数据集(硬链接)")
    ap.add_argument("--root", default=DATA_ROOT + "/挑战杯视频")
    ap.add_argument("--out", default=DATA_ROOT + "/dataset")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    # 收集 + 去重
    seen = {}
    for dirpath, _, files in os.walk(args.root):
        for f in sorted(files):
            if not f.endswith(VIDEO_EXT) or f.startswith("._"):
                continue
            p = os.path.join(dirpath, f)
            cap = open_video(p)
            if not cap.isOpened():
                cap.release()
                continue
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = round(cap.get(cv2.CAP_PROP_FPS), 1)
            cap.release()
            if n < 10:
                continue
            key = (os.path.relpath(dirpath, args.root), dedup_key(p), n)
            if key not in seen:
                seen[key] = (p, n, w, h, fps)

    vids = sorted(seen.values())
    print(f"去重后 {len(vids)} 个视频")

    manifest, tech_counter, src_counter = [], Counter(), Counter()
    counters = Counter()  # 每 (技术,来源,视角) 的序号
    for path, n, w, h, fps in vids:
        fname = os.path.basename(path)
        tech, tech_cn = classify(fname, TECH_RULES, default=("unlabeled", "未标注"))
        (view,) = classify(fname, VIEW_RULES, default="na")
        source = source_of(args.root, path)
        tech_counter[tech] += 1
        src_counter[source] += 1

        ckey = (tech, source, view)
        counters[ckey] += 1
        idx = counters[ckey]
        view_part = f"{view}__" if view != "na" else ""
        dest_name = f"{source}__{view_part}{idx:03d}{os.path.splitext(path)[1].lower()}"
        dest_dir = os.path.join(args.out, tech)
        dest = os.path.join(dest_dir, dest_name)

        manifest.append({
            "英文路径": os.path.relpath(dest, args.out), "技术": tech,
            "技术中文": tech_cn, "来源": source, "视角": view,
            "分辨率": f"{w}x{h}", "fps": fps, "帧数": n,
            "原始路径": os.path.relpath(path, args.root),
        })

        if not args.dry_run:
            os.makedirs(dest_dir, exist_ok=True)
            if not os.path.exists(dest):
                try:
                    os.link(path, dest)
                except OSError as e:
                    print(f"  [硬链接失败] {fname}: {e}")

    print("\n=== 按技术动作 ===")
    for t, c in tech_counter.most_common():
        print(f"  {t:<22} {c:>3}")
    print("\n=== 按来源 ===")
    for s, c in src_counter.most_common():
        print(f"  {s:<18} {c:>3}")

    if not args.dry_run:
        os.makedirs(args.out, exist_ok=True)
        mpath = os.path.join(args.out, "manifest.csv")
        with open(mpath, "w", newline="", encoding="utf-8-sig") as f:
            w_ = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
            w_.writeheader()
            w_.writerows(manifest)
        print(f"\n数据集: {args.out}")
        print(f"清单:   {mpath}  ({len(manifest)} 条)")
        n_unlabeled = tech_counter.get("unlabeled", 0)
        if n_unlabeled:
            print(f"\n提示: {n_unlabeled} 个视频文件名不含技术信息 → unlabeled/,"
                  "属多拍训练/比赛录像,可用《训练打标签表》人工标注。")
    else:
        print("\n[dry-run] 未创建链接")


if __name__ == "__main__":
    main()
