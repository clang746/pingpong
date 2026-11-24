#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032：扫服务器上的仓库 / 权重 / 环境，出 inventory.json + markdown 表。

第 1 步要求「每个方法都要有据可查」：代码提交号、权重文件名/字节数/sha256、
来源与许可、能不能给组员。本脚本只负责客观事实（提交号、字节数、sha256、
环境版本），许可与来源由结果文件人工核过原文后填写。

在服务器上跑：
  /gemini/code/envs/hum32_gvhmr/bin/python /gemini/code/zoo/hum32/code/hum32_inventory.py \
      --out /gemini/code/zoo/hum32/out/inventory.json \
      --md  /gemini/code/zoo/hum32/out/inventory.md

再取回本机 <DATA_ROOT>/_wb_032/：
  ssh ks2 "cat /gemini/code/zoo/hum32/out/inventory.json" > <DATA_ROOT>/_wb_032/inventory.json

只用 CPU / 磁盘，不占显卡；可在等 gpu_big.lock 的时候跑。
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from paths import DATA_ROOT

DEFAULT_ROOT = "/gemini/code/zoo/hum32"
ENVS_GLOB = "/gemini/code/envs"


def sha256(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git_head(repo):
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, timeout=20).decode().strip()
    except Exception:
        return None


def env_info(env_dir):
    py = Path(env_dir) / "bin" / "python"
    if not py.exists():
        return {"python": None}
    code = ("import sys,json;d={'python':sys.version.split()[0]};"
            "import torch;d['torch']=torch.__version__;d['cuda']=torch.version.cuda;"
            "print(json.dumps(d))")
    try:
        out = subprocess.check_output([str(py), "-c", code],
                                      stderr=subprocess.DEVNULL, timeout=120).decode().strip()
        return json.loads(out.splitlines()[-1])
    except Exception:
        return {"python": "read-failed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=DEFAULT_ROOT + "/out/inventory.json")
    ap.add_argument("--md", default=DEFAULT_ROOT + "/out/inventory.md")
    ap.add_argument("--min-size", type=int, default=1024,
                    help="小于此字节数的文件跳过 sha256")
    args = ap.parse_args()

    root = Path(args.root)
    t0 = time.time()
    repos, weights, envs = [], [], []

    rd = root / "repos"
    if rd.exists():
        for repo in sorted(rd.iterdir()):
            if repo.is_dir():
                repos.append({"name": repo.name, "head": git_head(repo),
                              "path": str(repo)})

    wd = root / "weights"
    if wd.exists():
        for f in sorted(wd.rglob("*")):
            if not f.is_file():
                continue
            size = f.stat().st_size
            item = {"path": str(f.relative_to(wd)), "bytes": size}
            if size >= args.min_size:
                item["sha256"] = sha256(f)
            else:
                item["sha256"] = None
            weights.append(item)

    ed = Path(ENVS_GLOB)
    if ed.exists():
        for e in sorted(ed.glob("hum32_*")):
            if e.is_dir():
                envs.append({"name": e.name, "path": str(e), **env_info(e)})

    data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "root": str(root),
        "repos": repos,
        "weights": weights,
        "envs": envs,
        "elapsed_s": None,
        "note": "sha256 是本地实测值。官方给了校验码的（PromptHMR bedlam2_phmr.sha256）"
                "要对官方值；官方没给的（GVHMR/WHAM）以负责人从官方链接下那份为准；"
                "第三方转存必须和它对得上才能用。",
    }
    data["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(data, indent=2, ensure_ascii=False),
                              encoding="utf-8")

    lines = ["# 任务-032 权重 / 仓库 / 环境清单（自动扫，%s）" % data["generated_at"],
             "", "扫描耗时 %.1f 秒。许可与来源见 `交接/任务-032-结果.md`。" % data["elapsed_s"],
             "", "## 仓库", "", "| 仓库 | 提交号 |", "|---|---|"]
    for r in repos:
        lines.append("| %s | `%s` |" % (r["name"], r["head"] or "非 git 仓库"))
    lines += ["", "## 环境", "", "| 环境 | Python | torch | CUDA |", "|---|---|---|---|"]
    for e in envs:
        lines.append("| %s | %s | %s | %s |" %
                     (e["name"], e.get("python"), e.get("torch"), e.get("cuda")))
    lines += ["", "## 权重", "", "| 文件 | 字节数 | sha256 前 12 位 |",
              "|---|---:|---|"]
    for w in weights:
        lines.append("| %s | %d | `%s` |" %
                     (w["path"], w["bytes"], (w["sha256"] or "-")[:12]))
    lines += ["", "> sha256 依据见 JSON 的 note 字段；**不许用来路不明的转存。**", ""]
    Path(args.md).write_text("\n".join(lines), encoding="utf-8")

    print("INVENTORY_OK repos=%d weights=%d envs=%d elapsed=%.1fs -> %s" %
          (len(repos), len(weights), len(envs), data["elapsed_s"], args.out))


if __name__ == "__main__":
    main()
