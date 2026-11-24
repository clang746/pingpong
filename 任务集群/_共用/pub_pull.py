#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 T3Set 的标注 / 视频按需送到该去的地方。

- 标注 JSON：直接下到本机（很小），用于统计全部片段。
- 视频：本机 E 盘放不下，也不许放；解压后直接 `| ssh ks2 "cat > 文件"` 送到服务器。

用法：
    python analysis/pub_pull.py rounds --out <DATA_ROOT>/_wb_017/_dl/t3set --jobs 4
    python analysis/pub_pull.py videos --plan <DATA_ROOT>/_wb_017/_dl/sample_plan.json --jobs 6
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pub_fetch as pf  # noqa: E402

CD = DATA_ROOT + "/_wb_017\_dl\cd.json"
ROOT = "T3Set_release_full_data/"


def load_entries():
    ents = [e for e in json.load(open(CD, encoding="utf-8")) if e["usz"] > 0]
    for e in ents:
        e["rel"] = e["name"][len(ROOT):] if e["name"].startswith(ROOT) else e["name"]
    return ents


def fetch_file(ent, out_dir):
    path = os.path.join(out_dir, ent["rel"])
    if os.path.exists(path) and os.path.getsize(path) == ent["usz"]:
        return "skip"
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    data = pf.member_bytes(ent)
    with open(path, "wb") as f:
        f.write(data)
    return "ok"


def stream_to_server(ent, remote_dir, host="ks2"):
    remote_path = remote_dir.rstrip("/") + "/" + ent["rel"]
    q = shlex.quote(remote_path)
    mk = subprocess.run(["ssh", "-o", "BatchMode=yes", host,
                         f"mkdir -p {shlex.quote(os.path.dirname(remote_path))}"],
                        capture_output=True)
    if mk.returncode != 0:
        raise RuntimeError(mk.stderr.decode("utf-8", "replace")[:300])
    p1 = subprocess.Popen([sys.executable, os.path.join(HERE, "pub_fetch.py"), "cat", ent["name"]],
                          stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["ssh", "-o", "BatchMode=yes", host, f"cat > {q}"], stdin=subprocess.PIPE)
    n = 0
    while True:
        chunk = p1.stdout.read(1 << 20)
        if not chunk:
            break
        p2.stdin.write(chunk)
        n += len(chunk)
    p2.stdin.close()
    p1.wait()
    p2.wait()
    if p1.returncode != 0:
        raise RuntimeError(f"本地取数失败 {ent['name']} rc={p1.returncode}")
    if p2.returncode != 0:
        raise RuntimeError(f"远端写入失败 {ent['name']} rc={p2.returncode}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rounds", "videos", "probe"])
    ap.add_argument("--out", default=DATA_ROOT + "/_wb_017\_dl\t3set")
    ap.add_argument("--plan", default=DATA_ROOT + "/_wb_017\_dl\sample_plan.json")
    ap.add_argument("--remote", default="/gemini/data-1/public_datasets/t3set/raw")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    ents = load_entries()
    lock = threading.Lock()

    if a.cmd == "rounds":
        sel = [e for e in ents if e["name"].endswith("/pose/aligned_downsampled.json")]
        print(f"标注 {len(sel)} 个，共 {sum(e['usz'] for e in sel)/1e6:.1f} MB")

        def job(e):
            r = fetch_file(e, a.out)
            with lock:
                print(("  " + r + " " + e["rel"]), flush=True)
            return r

        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            res = list(ex.map(job, sel))
        print("完成", {k: res.count(k) for k in set(res)})
        return

    if a.cmd == "videos":
        plan = json.load(open(a.plan, encoding="utf-8"))
        names = [p[1] for p in plan]
        by_name = {e["name"]: e for e in ents}
        sel = [by_name[n] for n in names]
        print(f"视频 {len(sel)} 个，共 {sum(e['usz'] for e in sel)/1e6:.1f} MB → {a.remote}")

        def job(e):
            try:
                n = stream_to_server(e, a.remote)
                msg = f"  ok {n/1e6:6.1f}MB {e['name'].split('/')[-1]}"
            except Exception as ex:  # noqa: BLE001
                msg = f"  FAIL {e['name']}: {ex}"
            with lock:
                print(msg, flush=True)

        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(job, sel))
        return

    if a.cmd == "probe":
        for e in ents[:0]:
            pass


if __name__ == "__main__":
    main()
