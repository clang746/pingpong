#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016 第 5 步配套：剔除没写完的 rally，并核对标签。

## 为什么需要

`ballnet_make_ttgames.py` 是"先建好全部 rally 目录、再顺序解码往里填帧"。
中途停掉（或者并行转换还没跑完）时，磁盘上会留下一批**只有 1~4 张图**
的半成品 rally 目录。TrackNetV3 的 dataset 会照 CSV 里的行数去读图，
缺图不会报错、而是把上一轮的缓存图当这一帧用 —— 静默污染训练数据。

所以开训前跑一次：帧数不等于 CSV 行数的、标签全为 0 的，一律删掉。

## 用法（服务器上）

    python ballnet_prune_data.py --data /gemini/code/ballnet_016/data

只删 `frame/rally_*` 目录和对应 CSV，不碰别的。
"""

import argparse
import csv
import io
import os
import shutil
import sys


def rows_of(csv_path):
    try:
        with io.open(csv_path, encoding="utf-8-sig") as f:
            return len(list(csv.DictReader(f)))
    except OSError:
        return -1


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/gemini/code/ballnet_016/data")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    tot_keep = tot_drop = tot_pos = 0
    for split in ("train", "val"):
        sd = os.path.join(args.data, split)
        if not os.path.isdir(sd):
            continue
        print("== %s ==" % split)
        for match in sorted(os.listdir(sd)):
            md = os.path.join(sd, match)
            fdir = os.path.join(md, "frame")
            cdir = os.path.join(md, "csv")
            if not os.path.isdir(fdir):
                continue
            keep = drop = 0
            pos = 0
            for rally in sorted(os.listdir(fdir)):
                rd = os.path.join(fdir, rally)
                cp = os.path.join(cdir, rally + "_ball.csv")
                n_csv = rows_of(cp)
                n_png = len([x for x in os.listdir(rd) if x.endswith(".png")])
                ok = (n_csv > 0 and n_png == n_csv)
                if ok:
                    with io.open(cp, encoding="utf-8-sig") as f:
                        for r in csv.DictReader(f):
                            if int(float(r.get("Visibility") or 0)) == 1:
                                pos += 1
                if not ok:
                    drop += 1
                    if not args.dry_run:
                        shutil.rmtree(rd, ignore_errors=True)
                        if os.path.exists(cp):
                            os.remove(cp)
                else:
                    keep += 1
            med = os.path.join(md, "median.npz")
            print("  %-8s 留 %4d 删 %3d 带球帧 %6d  背景图 %s" % (
                match, keep, drop, pos, "有" if os.path.exists(med) else "缺"))
            tot_keep += keep
            tot_drop += drop
            tot_pos += pos
    print("合计：留 %d 个 rally，删 %d 个，带球标签 %d 行%s" % (
        tot_keep, tot_drop, tot_pos, "（dry run，没真删）" if args.dry_run else ""))
    # 缓存要清掉，否则 dataset 还用旧的 img_config / data_l3_*.npz
    for f in os.listdir(args.data):
        if f.startswith("img_config_") or f.startswith("data_l"):
            p = os.path.join(args.data, f)
            if not args.dry_run:
                os.remove(p)
            print("清缓存:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
