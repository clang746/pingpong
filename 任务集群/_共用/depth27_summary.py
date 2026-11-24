#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 9 步：把速度/显存/权重的实测值汇总成一张 markdown 表。

    python analysis/depth27_summary.py
    python analysis/depth27_summary.py --bench <bench目录> --weights weights.json

读两处：
  - `bench/*.json`（depth27_run.py 写的：每秒帧数、峰值显存、开跑前空闲显存）
  - `weights.json`（depth27_weights.py 写的：文件大小、sha256、许可）

许可 → "能不能用于以后组员（只限校内科研）"：
  apache-2.0       可以
  cc-by-nc-4.0     可以（校内科研/非商用，不许转发）
  apple-amlr       仅限科研（Apple 的许可和 GitHub 上的写法有矛盾，照实写）
"""
import argparse
import glob
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import depth27_paths as P      # noqa: E402
from depth27_run import MODELS  # noqa: E402

USE = {
    "apache-2.0": "可以",
    "cc-by-nc-4.0": "可以（仅校内科研/非商用，不许转发）",
    "apple-amlr": "仅限科研（许可有矛盾，见备注）",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="")
    ap.add_argument("--weights", default="")
    a = ap.parse_args()
    bench = a.bench or os.path.join(P.out_dir(), "bench")
    wp = a.weights or os.path.join(P.out_dir(), "weights.json")

    wmap = {}
    if os.path.isfile(wp):
        with io.open(wp, encoding="utf-8") as f:
            for w in json.load(f):
                wmap[w["file"]] = w

    metas = {}
    for p in glob.glob(os.path.join(bench, "*.json")):
        with io.open(p, encoding="utf-8") as f:
            m = json.load(f)
        metas[m["model"]] = m

    print("| 模型 | 跑在哪 | 输入尺寸 | 每批帧数 | 精度 | 每秒帧数 | 峰值显存 | 开跑前空闲 | 权重大小 | sha256 前 12 | 许可 | 组员能不能用 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in ["dav2_s", "dav2_b", "dav2_l", "dav2m_hyp_l",
                 "vda_s", "vda_b", "vda_l", "depthpro"]:
        m = metas.get(name)
        w = wmap.get(MODELS[name][2], {})
        lic = w.get("license", "未写明")
        use = "可以" if lic == "apache-2.0" else (
            "可以（仅校内科研/非商用）" if lic.startswith("cc-by-nc") else
            ("仅限科研（有矛盾）" if lic.startswith("有矛盾") or lic == "apple-amlr"
             else "未写明，按非商用对待"))
        if m:
            row = [name, "服务器 A40", str(m.get("input_size", "")),
                   "32（视频版窗口）/ 单帧（图片版）" if name.startswith("vda") else "单帧",
                   "fp16" if (name.startswith("vda") and not m.get("fp32")) else "fp32",
                   "%.2f" % m.get("frames_per_sec", 0),
                   "%.2f GB" % m.get("peak_mem_gb", 0),
                   "%.2f GB" % m.get("free_mem_before_gb", 0),
                   "%.2f GB" % w.get("gb", 0), w.get("sha256", "")[:12], lic, use]
        else:
            row = [name, "服务器 A40", "", "", "", "（没跑）", "", "", 
                   "%.2f GB" % w.get("gb", 0) if w else "", w.get("sha256", "")[:12],
                   lic, use]
        print("| " + " | ".join(row) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
