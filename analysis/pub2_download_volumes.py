#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""服务器端分卷下载器（wget 循环的替代品，纯 python，断点续传）。

- 清单来自 Zenodo 元数据（volume_sizes.json：文件名 → 精确字节数）；
- 已完整（大小一致）的跳过；不完整的用 Range 从断点续；
- 每个文件最多重试 5 轮，轮间睡 60 秒；全部下完打印 ALL_DONE 并退出。
用法（服务器上）：
    nohup python3 pub2_download_volumes.py > download.log 2>&1 &
"""
import json
import os
import sys
import time
import urllib.request

ZIPS = "/gemini/data-1/public_datasets/t3set/_zips"
SIZES = "/gemini/code/pub022/volume_sizes.json"
BASE = "https://zenodo.org/api/records/15516144/files/{}/content"


def fetch(name, want):
    dst = os.path.join(ZIPS, name)
    part = dst + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if os.path.exists(dst) and os.path.getsize(dst) == want:
        return "skip"
    url = BASE.format(name)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url)
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    have += len(chunk)
            if have >= want:
                os.replace(part, dst)
                return "ok"
        except Exception as e:  # noqa: BLE001
            print(f"{name} attempt {attempt}: {e} (have {have}/{want})", flush=True)
            time.sleep(60)
    return "fail"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0, help="分片序号 0..n-1")
    ap.add_argument("--nshard", type=int, default=1, help="总分片数，每片只下自己名下的分卷")
    a = ap.parse_args()
    sizes = json.load(open(SIZES))
    order = sorted(sizes, key=lambda k: (0 if k.startswith("T3Set_full_data.z") else 1, k))
    if a.nshard > 1:
        order = [k for i, k in enumerate(order) if i % a.nshard == a.shard]
    for name in order:
        want = sizes[name]
        r = fetch(name, want)
        print(f"{name}: {r} ({want/1e6:.0f} MB)", flush=True)
        if r == "fail":
            print("RETRY_NEEDED", flush=True)
            return
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
