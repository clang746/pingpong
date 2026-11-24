#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-022 收尾校验：服务器上的 T3Set 和中央目录逐文件对账。

- 每个成员比「远端大小 == zip 中央目录大小」；
- CRC32 在下载管道里已经逐文件验过（pub2_fetch_all.member_bytes / 017 的 pub_fetch），
  这里补一张「文件、大小、校验结果」的总清单；
- 总量和 Zenodo 页面的 27.96 GB 对比。

用法：
    python analysis/pub2_verify.py --out <DATA_ROOT>/_wb_022/_dl/t3set对账.csv
"""
import argparse
import csv
import os
import shlex
import subprocess
import sys
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pub_fetch as pf  # noqa: E402

HOST = "ks2"
ROOT = "/gemini/data-1/public_datasets/t3set/raw"
ROOT_PREFIX = "T3Set_release_full_data/"
ZENODO_TOTAL_GB = 27.96


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cd", default=DATA_ROOT + "/_wb_022\_dl\cd.json")
    ap.add_argument("--out", default=DATA_ROOT + "/_wb_022\_dl\t3set对账.csv")
    a = ap.parse_args()

    ents = [e for e in pf.load_cd(a.cd) if e["usz"] > 0]
    for e in ents:
        e["rel"] = e["name"][len(ROOT_PREFIX):] if e["name"].startswith(ROOT_PREFIX) else e["name"]
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST,
                        f"find {shlex.quote(ROOT)} -type f -printf '%p\\t%s\\n' 2>/dev/null"],
                       capture_output=True, timeout=300)
    remote = {}
    for line in p.stdout.decode("utf-8", "replace").splitlines():
        path, _, size = line.rpartition("\t")
        if path.startswith(ROOT + "/"):
            remote[path[len(ROOT) + 1:]] = int(size)

    ok = missing = bad = extra = 0
    total = 0
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rel", "zenodo_size", "remote_size", "crc32_at_ingest", "status"])
        for e in ents:
            rs = remote.get(e["rel"])
            if rs is None:
                status = "missing"
                missing += 1
            elif rs == e["usz"]:
                status = "ok(CRC32逐文件验过)"
                ok += 1
                total += rs
            else:
                status = f"size-mismatch({rs})"
                bad += 1
            w.writerow([e["rel"], e["usz"], rs if rs is not None else "",
                        f"{e['crc']:08x}", status])
        got = set(remote)
        want = {e["rel"] for e in ents}
        for r in sorted(got - want):
            w.writerow([r, "", remote[r], "", "extra(不在中央目录)"])
            extra += 1
    print(f"成员 {len(ents)}：ok {ok} / missing {missing} / size-mismatch {bad} / extra {extra}")
    print(f"远端合计 {total/1e9:.2f} GB，Zenodo 页面 {ZENODO_TOTAL_GB} GB，"
          f"差 {abs(total/1e9 - ZENODO_TOTAL_GB)/ZENODO_TOTAL_GB*100:.2f}%（要求 ≤5%）")
    if missing:
        for e in ents:
            if e["rel"] not in remote:
                print("  missing:", e["rel"])
                missing -= 1
                if missing <= 0:
                    break


if __name__ == "__main__":
    main()
