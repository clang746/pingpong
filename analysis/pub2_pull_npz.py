#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-022 第 3 步：把服务器上的 npz 拉回本机（骨架小，视频不拉）。

- 拉之前看 E 盘剩余，低于 3 GB 就不拉，只打印服务器路径（任务单规定）。
- 用远端清单做断点续传：本地已有且大小一致的跳过。
- 顺带出一张「本机/服务器」两侧的 npz 对账表。

用法：
    python analysis/pub2_pull_npz.py --local E:/pingpong_data/public_datasets/T3Set/keypoints
"""
import argparse
import csv
import os
import shlex
import subprocess

HOST = "ks2"
REMOTE = "/gemini/data-1/public_datasets/t3set/keypoints"
E_MIN_FREE_GB = 3.0


def remote_listing():
    """远端 npz 清单：名字 → 大小（按名字对账会漏掉拉坏的文件，必须比大小）。"""
    p = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST,
                        f"cd {shlex.quote(REMOTE)} && find . -maxdepth 1 -name '*.npz' "
                        f"-printf '%f\\t%s\\n' 2>/dev/null; "
                        f"du -sb {shlex.quote(REMOTE)} | cut -f1"],
                       capture_output=True, timeout=120)
    lines = p.stdout.decode("utf-8", "replace").splitlines()
    total = int(lines[-1]) if lines and lines[-1].isdigit() else 0
    out = {}
    for l in lines[:-1]:
        name, _, size = l.rpartition("\t")
        if name.endswith(".npz"):
            out[name] = int(size)
    return out, total


def local_free_gb(d="E:/"):
    import shutil
    return shutil.disk_usage(d).free / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=r"E:\pingpong_data\public_datasets\T3Set\keypoints")
    ap.add_argument("--report", default=r"E:\pingpong_data\_wb_022\_dl\npz_两侧对账.csv")
    a = ap.parse_args()

    names, rbytes = remote_listing()
    os.makedirs(a.local, exist_ok=True)
    have = {f: os.path.getsize(os.path.join(a.local, f))
            for f in os.listdir(a.local) if f.endswith(".npz")}
    missing = [n for n, sz in names.items() if have.get(n) != sz]
    print(f"服务器 {len(names)} 个 npz（{rbytes/1e6:.1f} MB），本机已有 {len(have)}，缺 {len(missing)}")

    free = local_free_gb()
    print(f"E 盘剩余 {free:.2f} GB（底线 3 GB）")
    pulled = 0
    if missing:
        if free < E_MIN_FREE_GB:
            print("低于 3 GB，不拉了；npz 只在服务器：", REMOTE)
        else:
            # 实测：`ssh tar czf -` 的裸流在本机环境 ~23 MB 处会被掐断，
            # 改成「服务器先打包成文件 → scp 拉回 → 解包」，稳。
            # 打包文件放 t3set/_trash/（自己的临时物，不删，留给用户处置）
            import tarfile
            trash = REMOTE.rsplit("/", 1)[0] + "/_trash"
            tgz = os.path.join(os.path.dirname(a.report) or ".", "_npz.tgz")
            listfile = os.path.join(os.path.dirname(a.report) or ".", "_missing.txt")
            with open(listfile, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(missing) + "\n")
            subprocess.run(["ssh", "-o", "BatchMode=yes", HOST,
                            f"mkdir -p {shlex.quote(trash)}"], check=True)
            subprocess.run(["scp", "-O", "-q", "-o", "BatchMode=yes", listfile,
                            f"{HOST}:{trash}/_missing.txt"], check=True)
            p = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", HOST,
                 f"cd {shlex.quote(REMOTE)} && tar czf {shlex.quote(trash)}/_pull.tgz -T "
                 f"{shlex.quote(trash)}/_missing.txt && ls -l {shlex.quote(trash)}/_pull.tgz"],
                capture_output=True)
            if p.returncode != 0:
                sys.exit(f"远端打包失败: {p.stderr.decode('utf-8', 'replace')[:200]}")
            subprocess.run(["scp", "-O", "-q", "-o", "BatchMode=yes",
                            f"{HOST}:{trash}/_pull.tgz", tgz], check=True)
            with tarfile.open(tgz, "r:gz") as t:
                members = [m for m in t.getmembers() if m.name.endswith(".npz")]
                t.extractall(a.local, members=members)
            pulled = len(members)
            os.remove(listfile)
            os.remove(tgz)
            print(f"本次拉回 {pulled} 个（服务器留了 {trash}/_pull.tgz，约 25 MB，处置权归用户）")
    # 对账
    have = {f: os.path.getsize(os.path.join(a.local, f))
            for f in os.listdir(a.local) if f.endswith(".npz")}
    with open(a.report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["npz", "local_size", "remote_size", "status"])
        for n, sz in names.items():
            st = "已拉回" if have.get(n) == sz else "只在服务器"
            w.writerow([n, have.get(n, ""), sz, st])
    lb = sum(have.values())
    print(f"本机 {len(have)} 个 / {lb/1e6:.1f} MB；服务器 {len(names)} 个 / {rbytes/1e6:.1f} MB → {a.report}")


if __name__ == "__main__":
    main()
