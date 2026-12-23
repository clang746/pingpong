#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""服务器端顺序解包器：从 _zips/ 里已下好的分卷直接抽成员进 raw/。

不走网络。多分卷 zip 的中央目录在最后一个分卷里（最后才下完），
所以这里不读中央目录，按本地头 PK\x03\x04 顺序把分卷串起来解析：
每个本地头自带文件名/大小/CRC，抽出来逐个 CRC32 校验后写 raw/。
已经存在且大小一致的跳过 → 反复运行就是增量补。

用法（服务器上）：
    python3 extract_local.py --zips /gemini/data-1/public_datasets/t3set/_zips \
        --raw /gemini/data-1/public_datasets/t3set/raw
"""
import argparse
import os
import struct
import sys
import zlib

PART = 734003200
N_PARTS = 38
LAST_SIZE = 67883329
ROOT = "T3Set_release_full_data/"


def volume_path(zips, d):
    name = "T3Set_full_data.zip" if d >= N_PARTS else f"T3Set_full_data.z{d+1:02d}"
    return os.path.join(zips, name)


def iter_members(vols):
    """vols: 按卷序打开的文件对象列表，yield (rel, usz, crc, data)。"""
    pending = b""
    for vi, f in enumerate(vols):
        buf = pending + f.read()
        pending = b""
        pos = 0
        while True:
            sig_at = buf.find(b"PK\x03\x04", pos)
            if sig_at < 0:
                pending = buf[pos:]
                break
            if len(buf) - sig_at < 30:
                pending = buf[sig_at:]
                break
            nlen, elen = struct.unpack("<HH", buf[sig_at+26:sig_at+30])
            hdr_end = sig_at + 30 + nlen + elen
            if len(buf) < hdr_end + 4:
                pending = buf[sig_at:]
                break
            name = buf[sig_at+30:sig_at+30+nlen].decode("utf-8", "replace")
            meth = struct.unpack("<H", buf[sig_at+8:sig_at+10])[0]
            crc, csz, usz = struct.unpack("<III", buf[sig_at+14:sig_at+26])
            data = buf[hdr_end:hdr_end+csz]
            if len(data) < csz:
                # 成员跨卷：把这一段存起来，拼上下一个卷
                rest = csz - len(data)
                nxt = vols[vi+1].read(rest) if vi+1 < len(vols) else b""
                data = data + nxt
                buf = b""
                pos = 0
            else:
                pos = hdr_end + csz
            if usz == 0 or name.endswith("/"):
                continue
            if not name.startswith(ROOT):
                continue
            rel = name[len(ROOT):]
            if meth == 8:
                try:
                    out = zlib.decompress(data, -15)
                except zlib.error:
                    sys.stderr.write(f"解压失败（卷还没下完整？）{rel}\n")
                    return
            else:
                out = data
            if (zlib.crc32(out) & 0xFFFFFFFF) != crc:
                sys.stderr.write(f"CRC 不符 {rel}\n")
                return
            yield rel, usz, crc, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", default="/gemini/data-1/public_datasets/t3set/_zips")
    ap.add_argument("--raw", default="/gemini/data-1/public_datasets/t3set/raw")
    a = ap.parse_args()

    vols = []
    d = 0
    while True:
        p = volume_path(a.zips, d)
        if not os.path.exists(p):
            break
        sz = os.path.getsize(p)
        want = LAST_SIZE if d >= N_PARTS else PART
        if d > 0 and sz < want:          # 最后一卷例外；其余卷不满就是没下完
            sys.stderr.write(f"卷 {d} 不完整（{sz}/{want}），到此为止\n")
            break
        vols.append(open(p, "rb"))
        d += 1
        if d > N_PARTS:
            break
    if not vols:
        print("一个完整分卷都没有")
        return
    print(f"打开 {len(vols)} 个完整分卷")

    have = {}
    for dp, _, fs in os.walk(a.raw):
        for fn in fs:
            p = os.path.join(dp, fn)
            have[os.path.relpath(p, a.raw)] = os.path.getsize(p)
    n = 0
    for rel, usz, crc, data in iter_members(vols):
        if have.get(rel) == usz:
            continue
        dst = os.path.join(a.raw, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dst)
        n += 1
        if n % 100 == 0:
            print(f"已抽 {n} 个成员", flush=True)
    print(f"本次新抽 {n} 个成员，raw 共 {len(have)+n} 个文件")


if __name__ == "__main__":
    main()
