#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-022 第 1 步：T3Set 整包进服务器。

017 的办法放大：Zenodo 的 34 个分卷 zip 不整包下，按中央目录逐成员 Range 取，
本机内存里解压 + CRC32 校验，直接 `| ssh ks2 "cat > 路径"` 写进服务器 raw/，
本机磁盘（C、E）都不落原始数据。断点续传：开工先拿一次远端文件清单，
大小对得上的跳过；跑的过程中每 300 个文件刷新一次清单。

用法：
    python analysis/pub2_fetch_all.py --cd E:/pingpong_data/_wb_022/_dl/cd.json \
        --out E:/pingpong_data/_wb_022/_dl/checklist.csv --jobs 6 [--limit 20]
"""
import argparse
import csv
import io
import os
import shlex
import struct
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pub_fetch as pf  # noqa: E402  017 的脚本，只借用常量和中央目录，不改它

HOST = "ks2"
ROOT = "/gemini/data-1/public_datasets/t3set/raw"
ROOT_PREFIX = "T3Set_release_full_data/"
CHUNK = 2 * 1024 * 1024            # 限流期(~20KB/s/连接)单块要 <900s，24MB 永远超时，改 2MB


def range_bytes(url, start, end):
    """取 [start, end] 闭区间。比 pub_fetch.http_range 放宽了超时（大视频要跑几分钟）。"""
    import subprocess
    want = end - start + 1
    last = None
    for i in range(6):
        p = subprocess.run(
            ["curl", "-sS", "--http1.1", "--tlsv1.2", "--max-time", "900",
             "--retry", "4", "--retry-delay", "3", "--retry-all-errors",
             "-r", f"{start}-{end}", url],
            capture_output=True)
        if p.returncode == 0 and len(p.stdout) == want:
            return p.stdout
        last = f"rc={p.returncode} got={len(p.stdout)} want={want}"
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"range {start}-{end}: {last}")


def read_abs(off, n):
    out = bytearray()
    while n > 0:
        disk = off // pf.PART
        within = off - disk * pf.PART
        part_len = pf.PART if disk < pf.N_PARTS else 67883329
        take = min(n, part_len - within, CHUNK)
        url = f"{pf.BASE}/{pf.part_name(disk)}?download=1"
        out += range_bytes(url, within, within + take - 1)
        off += take
        n -= take
    return bytes(out)


def member_bytes(ent):
    """取成员 + 解压 + CRC32 校验（017 同款，但走本文件的分块读取）。"""
    head = read_abs(ent["dsk"] * pf.PART + ent["lho"], 30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError("本地头签名不对")
    nlen, elen = struct.unpack("<HH", head[26:30])
    data_off = ent["dsk"] * pf.PART + ent["lho"] + 30 + nlen + elen
    raw = read_abs(data_off, ent["csz"])
    if ent["meth"] == 0:
        data = raw
    elif ent["meth"] == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"压缩方式 {ent['meth']} 不支持")
    if (zlib.crc32(data) & 0xFFFFFFFF) != ent["crc"]:
        raise ValueError("CRC32 校验失败")
    return data


class Server:
    """远端写文件 + 已有文件清单（线程安全）。"""

    def __init__(self):
        self.dirs = {}
        self.lock = threading.Lock()

    def _ensure_dir(self, d):
        """同一目录的 mkdir 只做一次；别的线程等它做完再写（不然 cat 会撞上目录还没建成）。"""
        with self.lock:
            ev = self.dirs.get(d)
            if ev is None:
                ev = threading.Event()
                self.dirs[d] = ev
                first = True
            else:
                first = False
        if first:
            subprocess.run(["ssh", "-o", "BatchMode=yes", HOST,
                            f"mkdir -p {shlex.quote(ROOT + '/' + d)}"],
                           capture_output=True)
            ev.set()
        else:
            ev.wait()

    def listing(self):
        p = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", HOST,
             f"find {shlex.quote(ROOT)} -type f -printf '%p\\t%s\\n' 2>/dev/null"],
            capture_output=True, timeout=120)
        out = {}
        for line in p.stdout.decode("utf-8", "replace").splitlines():
            path, _, size = line.rpartition("\t")
            if path.startswith(ROOT + "/"):
                out[path[len(ROOT) + 1:]] = int(size)
        return out

    def write(self, rel, data):
        path = ROOT + "/" + rel
        d = os.path.dirname(rel)
        if d:
            self._ensure_dir(d)
        p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", HOST, f"cat > {shlex.quote(path)}"],
                             stdin=subprocess.PIPE)
        p.stdin.write(data)          # 数据在内存里，直接灌给 ssh，本机不落盘
        p.stdin.close()
        p.wait()
        if p.returncode != 0:
            raise RuntimeError(f"远端写入失败 rc={p.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cd", default=r"E:\pingpong_data\_wb_022\_dl\cd.json")
    ap.add_argument("--out", default=r"E:\pingpong_data\_wb_022\_dl\checklist.csv")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--refresh-every", type=int, default=300)
    ap.add_argument("--videos-first", action="store_true",
                    help="先下视频（mkv/mp4）再下标注音频：任何时刻断掉，服务器上已有的视频都成套，骨架能多跑")
    a = ap.parse_args()

    ents = [e for e in pf.load_cd(a.cd) if e["usz"] > 0]
    for e in ents:
        e["rel"] = e["name"][len(ROOT_PREFIX):] if e["name"].startswith(ROOT_PREFIX) else e["name"]
    have = Server().listing()
    todo = [e for e in ents if have.get(e["rel"]) != e["usz"]]
    if a.videos_first:
        todo.sort(key=lambda e: (0 if e["rel"].lower().endswith((".mkv", ".mp4")) else 1, e["rel"]))
    if a.limit:
        todo = todo[:a.limit]
    total_mb = sum(e["usz"] for e in todo) / 1e6
    print(f"成员 {len(ents)}，远端已有 {len(have)}，待传 {len(todo)} 个共 {total_mb/1000:.2f} GB", flush=True)

    srv = Server()
    lock = threading.Lock()
    done = {"ok": 0, "skip": 0}
    fail = []
    bytes_done = [0]
    t0 = time.time()
    ck = open(a.out, "w", newline="", encoding="utf-8-sig")
    w = csv.writer(ck)
    w.writerow(["rel", "usz", "crc", "status", "sec"])

    def job(e):
        t1 = time.time()
        try:
            data = member_bytes(e)
            srv.write(e["rel"], data)
            with lock:
                done["ok"] += 1
                bytes_done[0] += e["usz"]
                w.writerow([e["rel"], e["usz"], f"{e['crc']:08x}", "ok",
                            round(time.time() - t1, 1)])
                n = done["ok"] + done["skip"]
                if n % 25 == 0:
                    ck.flush()
                    el = time.time() - t0
                    print(f"[{n}/{len(todo)}] ok={done['ok']} fail={len(fail)} "
                          f"{bytes_done[0]/1e6:.0f}MB {bytes_done[0]/max(el,1)/1e6:.2f}MB/s",
                          flush=True)
                if done["ok"] % a.refresh_every == 0:
                    new = srv.listing()
                    print(f"  远端文件数 {len(new)}", flush=True)
        except Exception as ex:  # noqa: BLE001
            with lock:
                fail.append((e["rel"], str(ex)[:120]))
                w.writerow([e["rel"], e["usz"], f"{e['crc']:08x}", "FAIL",
                            str(ex)[:120]])

    try:
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(job, todo))
    finally:
        ck.flush()
        ck.close()
    el = time.time() - t0
    print(f"完成 ok={done['ok']} fail={len(fail)} 用时 {el/60:.1f}min "
          f"平均 {bytes_done[0]/max(el,1)/1e6:.2f} MB/s")
    for rel, err in fail[:15]:
        print("  FAIL", rel, err)
    if fail:
        print("重跑本脚本即可续传（远端大小对得上的会跳过）")


if __name__ == "__main__":
    main()
