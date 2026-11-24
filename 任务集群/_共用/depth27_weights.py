#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扫服务器权重目录，记下每个文件的 名字/大小/sha256/来源网址/许可。

    python analysis/depth27_weights.py                 # 扫默认目录
    python analysis/depth27_weights.py --dir <目录>    # 扫别处

输出（默认写到 `<DATA_ROOT>/_wb_027\\`，服务器上写到权重目录旁边）：
  - `weights.json`：机器可读
  - `weights.md`  ：给人看的表

许可来源：2026-11-05 用 `curl https://hf-mirror.com/<repo>/resolve/main/README.md`
抓每个模型页的 YAML 头（`license:` 一行），不是凭记忆写的。
Depth Pro 的 GitHub LICENSE（Apple Sample Code License）和 HF 上标的 apple-amlr
有矛盾，照任务单写"有矛盾"。
"""
import argparse
import hashlib
import io
import json
import os
import sys
from paths import DATA_ROOT

if os.name == "nt":
    DEF_DIR = DATA_ROOT + "/_wb_027\weights"
    DEF_OUT = DATA_ROOT + "/_wb_027"
else:
    DEF_DIR = "/gemini/code/zoo/depth27/weights"
    DEF_OUT = "/gemini/code/zoo/depth27"

# 文件名 → (HF 仓库, 许可, 备注)
META = {
    "depth_anything_v2_vits.pth": (
        "depth-anything/Depth-Anything-V2-Small", "apache-2.0", "24.8M 参数"),
    "depth_anything_v2_vitb.pth": (
        "depth-anything/Depth-Anything-V2-Base", "cc-by-nc-4.0", "97.5M 参数"),
    "depth_anything_v2_vitl.pth": (
        "depth-anything/Depth-Anything-V2-Large", "cc-by-nc-4.0", "335.3M 参数"),
    "video_depth_anything_vits.pth": (
        "depth-anything/Video-Depth-Anything-Small", "apache-2.0", "28.4M 参数"),
    "video_depth_anything_vitb.pth": (
        "depth-anything/Video-Depth-Anything-Base", "cc-by-nc-4.0", "113.1M 参数"),
    "video_depth_anything_vitl.pth": (
        "depth-anything/Video-Depth-Anything-Large", "cc-by-nc-4.0", "381.8M 参数"),
    "depth_anything_v2_metric_hypersim_vitl.pth": (
        "depth-anything/Depth-Anything-V2-Metric-Hypersim-Large", "apache-2.0",
        "室内米制，max_depth=20；**HF 页面写的是 apache-2.0**（和 Base/Large 的相对版不同）"),
    "depth_pro.pt": (
        "apple/DepthPro", "有矛盾：GitHub 标 Apple Sample Code License，"
        "HF 标 apple-amlr（仅限科研）", "可选"),
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEF_DIR)
    ap.add_argument("--out", default=DEF_OUT)
    a = ap.parse_args()

    if not os.path.isdir(a.dir):
        print("[错] 目录不在:", a.dir)
        return 2
    rows = []
    for name in sorted(os.listdir(a.dir)):
        p = os.path.join(a.dir, name)
        if not os.path.isfile(p) or name.lower().endswith((".json", ".md")):
            continue
        repo, lic, note = META.get(name, ("（未登记）", "未写明，按非商用对待", ""))
        rows.append(dict(
            file=name,
            bytes=os.path.getsize(p),
            gb=round(os.path.getsize(p) / 1e9, 3),
            sha256=sha256_of(p),
            url="https://hf-mirror.com/%s/resolve/main/%s" % (repo, name),
            repo=repo, license=lic, note=note))

    os.makedirs(a.out, exist_ok=True)
    with io.open(os.path.join(a.out, "weights.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    lines = ["| 文件 | 大小(GB) | sha256(前16) | 许可 | 来源 |",
             "|---|---:|---|---|---|"]
    for r in rows:
        lines.append("| `%s` | %.3f | `%s` | %s | %s |"
                     % (r["file"], r["gb"], r["sha256"][:16], r["license"], r["repo"]))
    lines.append("")
    lines.append("说明：许可是 2026-11-05 从 hf-mirror 上各模型 README 的 YAML 头"
                 "（`license:`）抓的。")
    md = "\n".join(lines)
    with io.open(os.path.join(a.out, "weights.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")

    print(md)
    total = sum(r["gb"] for r in rows)
    print("\n共 %d 个文件，合计 %.2f GB" % (len(rows), total))
    print("写出 %s" % os.path.join(a.out, "weights.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
