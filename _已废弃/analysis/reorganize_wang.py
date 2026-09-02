#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 wang_all 的分析结果按技术动作归位到 reference_analysis/<技术>/,
使王老师的每个单技术示范在 2D 诊断界面可选、可作为该技术的参考基准。

零算力:纯复制已有分析产物(角度CSV/曲线图/关键帧),不重跑姿态。
幂等:目标已存在则跳过。wang_all 原目录保留作档案。
"""

import csv
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_dataset import TECH_RULES  # 复用同一套分类规则,避免两处规则漂移

SRC = r"E:\pingpong_data\reference_analysis\wang_all"
ROOT = r"E:\pingpong_data\reference_analysis"


def classify(name):
    for keys, slug, cn in TECH_RULES:
        if all(k in name for k in keys):
            return slug, cn
    return None, None


def main():
    idx = os.path.join(SRC, "_index.csv")
    if not os.path.exists(idx):
        sys.exit("[错误] wang_all/_index.csv 不存在")
    with open(idx, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    moved, skipped = 0, 0
    for r in rows:
        if r.get("错误"):
            continue
        name, safe = r.get("原文件名", ""), r.get("安全名", "")
        slug, cn = classify(name)
        if not slug:
            print(f"[未分类] {name}")
            continue
        src_dir = os.path.join(SRC, safe)
        if not os.path.isdir(src_dir):
            continue
        dst_dir = os.path.join(ROOT, slug, safe)
        if os.path.exists(dst_dir):
            skipped += 1
            continue
        os.makedirs(os.path.join(ROOT, slug), exist_ok=True)
        shutil.copytree(src_dir, dst_dir)
        # 该技术子集的 index 追加一行(reference_stats 依赖 原文件名+触球肘角)
        sub_idx = os.path.join(ROOT, slug, "_index.csv")
        exists = os.path.exists(sub_idx)
        with open(sub_idx, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(r.keys()))
            if not exists:
                w.writeheader()
            w.writerow(r)
        print(f"{cn:<10} <- {name}")
        moved += 1
    print(f"\n归位 {moved} 个,跳过(已存在) {skipped} 个")


if __name__ == "__main__":
    main()
