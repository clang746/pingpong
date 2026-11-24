#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重建 growth_reference.json —— 雷达图和分技术卡片的刻度。

## 它是"素材分布",不是"水平基准"

分位数来自平台已有的素材(网上爬的 + 用户传的),里面既有专业训练视频
也有业余对打。落在 p90 只说明"比这批素材里 90% 的片段快",
**不等于水平高**。界面上必须照这个说法写。

## 为什么要有这个脚本

第一版的分位数是临时算出来手写进 json 的,没留脚本 —— 后来加了三个
运动学指标就没法补进去,只能整份重算。素材还会继续涨,这种事会再发生。

用法:
    python analysis/build_growth_reference.py            # 重算并写回
    python analysis/build_growth_reference.py --dry      # 只看不写
"""

import argparse
import glob
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import growth_metrics as G  # noqa: E402
import paths as P  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "growth_reference.json")

# 要建刻度的指标。**只放"越大/越小有明确好坏方向"的量** ——
# 拍数、时长这种规模量放进来会被当成能力分。
KEYS = ["swings_per_min", "wrist_speed_med", "wrist_speed_p90",
        "hip_speed_med", "rhythm_cv", "elbow_rom",
        "recover_s", "contact_spread", "repeat_sim"]
MIN_N = 30      # 少于这么多个视频的指标不建刻度:分位数会被个别视频决定


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    # 跳过衍生骨架子目录(<分析目录>/me/<轨迹号>/ 等):那是同一段视频里某个人
    # 重跑的另一副骨架,不是新素材;算进来刻度就多了一段别人的数据(见 paths.is_derived)
    dirs = sorted({os.path.dirname(p) for p in glob.glob(
        os.path.join(P.DATA_ROOT, "**", "*_angles.csv"), recursive=True)
        if not P.is_derived(p)})
    print("扫描 %d 个已分析目录" % len(dirs))

    vals = {k: [] for k in KEYS}
    ok = 0
    for i, d in enumerate(dirs):
        try:
            m = G.video_metrics(d)
        except Exception:
            continue
        if not m:
            continue
        ok += 1
        for k in KEYS:
            v = m.get(k)
            if v is not None and np.isfinite(v):
                vals[k].append(float(v))
        if (i + 1) % 40 == 0:
            print("  %d/%d ..." % (i + 1, len(dirs)))

    ref = {}
    print("\n算得出指标的视频 %d 个\n" % ok)
    for k in KEYS:
        a = np.array(vals[k], float)
        if len(a) < MIN_N:
            print("  %-16s n=%-4d 样本太少,不建刻度" % (k, len(a)))
            continue
        q = np.percentile(a, [10, 25, 50, 75, 90])
        ref[k] = {"p10": round(float(q[0]), 4), "p25": round(float(q[1]), 4),
                  "p50": round(float(q[2]), 4), "p75": round(float(q[3]), 4),
                  "p90": round(float(q[4]), 4), "n": int(len(a))}
        print("  %-16s n=%-4d p10 %8.3f  p50 %8.3f  p90 %8.3f"
              % (k, len(a), q[0], q[2], q[4]))

    if args.dry:
        print("\n--dry,没有写回")
        return
    with io.open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(ref, ensure_ascii=False, indent=1))
    print("\n已写回 %s" % OUT)


if __name__ == "__main__":
    main()
