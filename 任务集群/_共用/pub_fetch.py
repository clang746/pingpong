#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 Zenodo 的分卷 zip 里按需取单个成员（不整包下载）。

背景：T3Set（Zenodo 15516144）是 39 个分卷的 zip，共 27.96 GB。
学校服务器到 Zenodo 只有 ~120 KB/s，整包要两天多；本机并发能到 ~2.7 MB/s。
本脚本用 HTTP Range 请求，按中央目录里的偏移直接取需要的成员，
解压后写到本地，再由调用方 scp 到服务器。

用法：
    python analysis/pub_fetch.py list --tech topspin --limit 20
    python analysis/pub_fetch.py get <archive 内完整路径> --out DIR
    python analysis/pub_fetch.py get-round anonymous_0000/topspin/round_00 --out DIR --json-only
"""
import argparse
import io
import json
import os
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from paths import DATA_ROOT

RECORD = "15516144"
BASE = f"https://zenodo.org/records/{RECORD}/files"
PART = 734003200          # 每个 .zNN 分卷的字节数（Zenodo 元数据里 38 个分卷都一样大）
N_PARTS = 38
LAST = "T3Set_full_data.zip"

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "t3set_cd.json")
DEFAULT_CD = DATA_ROOT + "/_wb_017\_dl\cd.json"


def part_name(disk):
    if disk < N_PARTS:
        return f"T3Set_full_data.z{disk + 1:02d}"
    return LAST


def http_range(url, start, end):
    """取 [start, end] 闭区间，返回 bytes。

    用 curl 而不是 urllib：本机走 WorkBuddy 的本地代理，Python 的 ssl
    会报 UNEXPECTED_EOF_WHILE_READING，curl 没事。Zenodo 并发一多会短暂
    拒连（返回 000），所以带重试和退避。
    """
    import subprocess
    import time
    want = end - start + 1
    last = None
    for i in range(5):
        p = subprocess.run(
            ["curl", "-sS", "--http1.1", "--tlsv1.2", "--max-time", "180",
             "--retry", "6", "--retry-delay", "2", "--retry-all-errors",
             "-r", f"{start}-{end}", url],
            capture_output=True,
        )
        if p.returncode == 0 and len(p.stdout) == want:
            return p.stdout
        last = f"rc={p.returncode} got={len(p.stdout)} want={want}"
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"range 请求失败 {start}-{end}: {last}")


def read_abs(off, n):
    """从「把所有分卷首尾相接」的虚拟文件里读 n 字节。可能跨分卷。"""
    out = bytearray()
    while n > 0:
        disk = off // PART
        within = off - disk * PART
        part_len = PART if disk < N_PARTS else 67883329
        take = min(n, part_len - within)
        url = f"{BASE}/{part_name(disk)}?download=1"
        out += http_range(url, within, within + take - 1)
        off += take
        n -= take
    return bytes(out)


def load_cd(path=DEFAULT_CD):
    if not os.path.exists(path):
        sys.exit(f"找不到中央目录清单：{path}")
    return json.load(open(path, encoding="utf-8"))


def abs_off(ent):
    """中央目录里的 lho 是「相对所在分卷」的偏移，要加上分卷起点。"""
    return ent.get("dsk", 0) * PART + ent["lho"]


def member_bytes(ent):
    """取一个成员并解压，返回 bytes（不写盘）。"""
    head = read_abs(abs_off(ent), 30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError(f"本地头签名不对：{ent['name']}")
    nlen, elen = struct.unpack("<HH", head[26:30])
    data_off = abs_off(ent) + 30 + nlen + elen
    raw = read_abs(data_off, ent["csz"])
    if ent["meth"] == 0:
        data = raw
    elif ent["meth"] == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"不支持的压缩方式 {ent['meth']}")
    if (zlib.crc32(data) & 0xFFFFFFFF) != ent["crc"]:
        raise ValueError(f"CRC 校验失败：{ent['name']}")
    return data


def get_member(ent, out_dir, verbose=True):
    """按中央目录条目取一个成员，解压写盘。"""
    head = read_abs(ent["lho"], 30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError(f"本地头签名不对：{ent['name']}")
    nlen, elen = struct.unpack("<HH", head[26:30])
    data_off = ent["lho"] + 30 + nlen + elen
    raw = read_abs(data_off, ent["csz"])
    if ent["meth"] == 0:
        data = raw
    elif ent["meth"] == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise ValueError(f"不支持的压缩方式 {ent['meth']}")
    crc = zlib.crc32(data) & 0xFFFFFFFF
    if crc != ent["crc"]:
        raise ValueError(f"CRC 校验失败：{ent['name']}")
    path = os.path.join(out_dir, ent["rel"])
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    with open(path, "wb") as f:
        f.write(data)
    if verbose:
        print(f"  ok {ent['usz']:>9} {ent['rel']}")
    return path


def norm(ents):
    root = "T3Set_release_full_data/"
    for e in ents:
        e["rel"] = e["name"][len(root):] if e["name"].startswith(root) else e["name"]
        e["crc"] = e.get("crc", 0)
    return ents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "get", "get-round", "stats", "cat"])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--cd", default=DEFAULT_CD)
    ap.add_argument("--out", default=DATA_ROOT + "/_wb_017\_dl\t3set")
    ap.add_argument("--tech", default=None)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--json-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    ents = load_cd(a.cd)
    files = [e for e in ents if e["usz"] > 0]

    if a.cmd == "stats":
        import collections
        c = collections.Counter(e["name"].split("/")[2] for e in ents
                                if e["name"].startswith("T3Set_release_full_data/anonymous"))
        print("技术类目：", dict(c))
        vids = [e for e in files if e["name"].lower().endswith((".mkv", ".mp4"))]
        print(f"视频 {len(vids)} 个，共 {sum(e['usz'] for e in vids)/1e9:.2f} GB")
        return

    if a.cmd == "list":
        sel = [e for e in files if a.tech is None or f"/{a.tech}/" in e["name"]]
        for e in sel[: a.limit]:
            print(f"{e['usz']:>10}  {e['name']}")
        print(f"共 {len(sel)} 个")
        return

    if a.cmd == "cat":
        # 解压后写到标准输出，供 `| ssh ks2 "cat > 文件"` 直接送到服务器，不占本机磁盘
        hit = [e for e in files if e["name"] == a.target or e["name"].endswith("/" + a.target)]
        if len(hit) != 1:
            sys.exit(f"匹配到 {len(hit)} 个成员，需唯一")
        sys.stdout.buffer.write(member_bytes(hit[0]))
        sys.stdout.buffer.flush()
        return

    if a.cmd == "get":
        hit = [e for e in files if e["name"].endswith(a.target) or e["name"] == a.target]
        if not hit:
            sys.exit("没找到这个成员")
        norm(hit)
        for e in hit:
            get_member(e, a.out)
        return

    if a.cmd == "get-round":
        pre = "T3Set_release_full_data/" + a.target.strip("/") + "/"
        hit = [e for e in files if e["name"].startswith(pre)]
        if a.json_only:
            hit = [e for e in hit if not e["name"].lower().endswith((".mkv", ".mp4"))]
        norm(hit)
        print(f"取 {len(hit)} 个文件，共 {sum(e['usz'] for e in hit)/1e6:.1f} MB")
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            list(ex.map(lambda e: get_member(e, a.out), hit))


if __name__ == "__main__":
    main()
