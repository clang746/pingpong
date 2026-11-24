# -*- coding: utf-8 -*-
"""任务-058 · CPU 侧编排：把 GVHMR 产物收集成生产命名的平坦目录，然后依次调
`hum40_batch_f.py`（M2→F，用 056 标定）和 `hum40_batch_h.py`（F→H）。

**不自己实现 F/H**——完全复用生产脚本，避免口径跑偏。

用法（ks2 tmux）：
  python rv58_cpu.py --stage collect
  python rv58_cpu.py --stage f      # 调 batch_f
  python rv58_cpu.py --stage h      # 调 batch_h
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

NESTED_GLOB = "/gemini/code/zoo/hum32/out/batch/v58b*"   # GVHMR 产物（6 批，每段一个子目录）
FLAT = "/gemini/data-1/wb058/m2flat"                     # 收集后的平坦目录（生产命名）
OUT_F = "/gemini/data-1/wb058/f"
OUT_H = "/gemini/data-1/wb058/h"
PNP = "/gemini/code/zoo/rv58_pnp.json"
CODE = "/gemini/code/zoo/rv58/code"
PY = "/gemini/code/envs/hum32_gvhmr/bin/python"


def log(m):
    print(m, flush=True)


def collect():
    os.makedirs(FLAT, exist_ok=True)
    src = sorted(glob.glob(os.path.join("/gemini/code/zoo/hum32/out/batch", "v58b*", "*", "hum32_v*.npz")))
    n = 0
    for p in src:
        b = os.path.basename(p)                            # hum32_v113_0_5551.npz
        if not b.startswith("hum32_v"):
            continue
        dst = os.path.join(FLAT, "v1_" + b)                # v1_hum32_v113_0_5551.npz
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(p):
            continue
        shutil.copy2(p, dst)
        n += 1
    log("收集 %d 个（新拷 %d）→ %s" % (len(src), n, FLAT))
    return 0


def run_f(only):
    cmd = [PY, os.path.join(CODE, "hum40_batch_f.py"), "--src", FLAT, "--out-dir", OUT_F,
           "--csv", "/gemini/data-1/wb058/F指标.csv", "--pnp", PNP]
    if only:
        cmd += ["--only", only]
    log("跑 F：" + " ".join(cmd))
    return subprocess.call(cmd)


def run_h(only):
    cmd = [PY, os.path.join(CODE, "hum40_batch_h.py"), "--dir", OUT_F,
           "--csv", "/gemini/data-1/wb058/H指标.csv", "--pnp", PNP]
    if only:
        cmd += ["--one", only]
    log("跑 H：" + " ".join(cmd))
    return subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="collect", choices=["collect", "f", "h", "all"])
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.stage in ("collect", "all"):
        collect()
    if a.stage in ("f", "all"):
        run_f(a.only)
    if a.stage in ("h", "all"):
        run_h(a.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
