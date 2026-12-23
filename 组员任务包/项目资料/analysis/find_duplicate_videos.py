#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""找出"重复视频副本"—— 骨架和另一段视频一模一样的那些，把配对写成一张表。

## 为什么要有这个

2026-09-20 `backend/import_missing_videos.py` 补导了 8 段视频（223–230），
它们的 `content_hash` 以 `无源文件:` 开头（原片已经不在了）。其中 7 段其实是
库里已有视频的**复制品**：骨架要么完全一样，要么是原视频隔一帧取一帧。

后果是训练集里 **126 个样本被算了两遍**，其中 9 个两边技术还对不上
（例子：227 对 14 有 8 拍标成"反手攻球/反手推挡"两种）。

判断**只看数据，不看文件名**（同名不同片在这个项目里真发生过）：
  1. `angles.csv` 的 md5 完全一样 → 逐字节相同，铁证；
  2. 行数 ≈ 2 倍，且隔一行取一行后 4 个角度列逐值相同（≥99.5%）→ 隔帧复制。
     （`wrist_speed_px_s` 是相邻帧算出来的差分量，隔帧之后必然不同，不参与比较。）

阈值 99.5% 是照实测定的：真副本都在 99.9% 以上，唯一一段不是副本的（225）
只有 85.5%。把 225 判成副本会白扔 100 多个真样本，所以宁可严一点。

## 用法

    python analysis/find_duplicate_videos.py            # 只读，写 CSV
    python analysis/find_duplicate_videos.py --dry-run  # 只打印，不写文件

输出 `E:\\pingpong_data\\platform\\训练重复视频.csv`：
    重复视频id, 代表视频id, 证据

`代表视频id` 是保留下来、拿来训练的那一段（编号小的/有源文件的那个）。
`harvest_db()` 读这张表跳过副本上的标注；表不在就当没有副本。
"""

import argparse
import csv
import glob
import hashlib
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import paths as P
    DATA_ROOT = P.DATA_ROOT
except Exception:
    DATA_ROOT = r"E:\pingpong_data"

DB_PATH = os.environ.get("PINGPONG_DB", os.path.join(DATA_ROOT, "platform", "pingpong.db"))
OUT_CSV = os.path.join(DATA_ROOT, "platform", "训练重复视频.csv")
CACHE_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "video_dedup_旧缓存.json")

# 只比这四列：都是逐帧的几何量。wrist_speed 是差分量，隔帧后必然不同（见文件头）。
ANGLE_COLS = ("elbow_interior_deg", "shoulder_deg",
              "knee_interior_deg", "trunk_lean_deg")
SAME_TOL = 1e-6          # 逐值相同：浮点写成文本再读回来，容差给到小数点后 6 位
DUP_RATIO = 0.995        # 隔帧判定的相同比例阈值（实测真副本 ≥0.9994，非副本 0.855）


def _db_ro():
    con = sqlite3.connect("file:" + DB_PATH.replace("\\", "/") + "?mode=ro",
                          uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def _angles_path(work_dir):
    if not work_dir:
        return None
    fs = glob.glob(os.path.join(glob.escape(work_dir), "*_angles.csv"))
    return fs[0] if fs else None


def _load(p):
    """→ (数据 ndarray 的行列表, 列名->下标)。读不动就 (None, None)。"""
    try:
        with open(p, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh))
    except OSError:
        return None, None
    if len(rows) < 3:
        return None, None
    hdr, body = rows[0], rows[1:]
    idx = {h: i for i, h in enumerate(hdr)}
    out = []
    for row in body:
        try:
            out.append([float(x) if x not in ("", "nan", "NaN") else float("nan")
                        for x in row])
        except ValueError:
            out.append([float("nan")] * len(row))
    return out, idx


def _nrows(p):
    """数据行数（不算表头）。先按行数粗筛，别一上来就把 270 个表都转成浮点。"""
    n = 0
    try:
        with open(p, "rb") as fh:
            for _ in fh:
                n += 1
    except OSError:
        return 0
    return max(0, n - 1)


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_every_other(small, small_idx, big, big_idx):
    """small 是不是 big 隔一帧取一帧。→ 相同比例（0~1），没法比就 None"""
    cols = [c for c in ANGLE_COLS if c in small_idx and c in big_idx]
    if not cols:
        return None
    n = len(small)
    if n < 5 or len(big) < 2 * n - 2:
        return None
    si = [small_idx[c] for c in cols]
    bi = [big_idx[c] for c in cols]
    same = total = 0
    for i in range(n):
        row = small[i]
        other = big[i * 2]                     # 隔帧：原视频的第 2i 行
        for a, b in zip(si, bi):
            total += 1
            va, vb = row[a], other[b]
            if va == vb or abs(va - vb) <= SAME_TOL:
                same += 1
    return (same / total) if total else None


def _cache_pairs():
    """旧缓存里的 pairs（按文件名）→ {(名A, 名B)}。读不到就空集。"""
    import json
    try:
        d = json.load(open(CACHE_JSON, encoding="utf-8"))
        return {tuple(sorted(p)) for p in d.get("pairs", []) if len(p) == 2}
    except Exception:
        return set()


def find(verbose=True):
    """→ (rows, stats)。rows 里每项 {dup_id, dup_name, orig_id, orig_name, 证据}。"""
    con = _db_ro()
    vids = con.execute("SELECT id, orig_name, content_hash, work_dir, n_frames,"
                       " duration FROM videos ORDER BY id").fetchall()
    con.close()

    info = {}
    for r in vids:
        p = _angles_path(r["work_dir"])
        if p:
            info[r["id"]] = {"name": r["orig_name"] or "", "path": p,
                             "hash": r["content_hash"] or "",
                             "size": os.path.getsize(p),
                             "n": _nrows(p)}
    if verbose:
        print("有角度表的视频：%d 段" % len(info))

    cands = [vid for vid, d in info.items() if d["hash"].startswith("无源文件:")]
    if verbose:
        print("其中 content_hash 是『无源文件:』的候选：%d 段" % len(cands))

    # md5 只在"文件大小相同"的组里比 —— 逐字节相同的文件大小必然相同
    by_size = {}
    for vid, d in info.items():
        by_size.setdefault(d["size"], []).append(vid)
    md5_cache = {}

    def md5_of(vid):
        if vid not in md5_cache:
            md5_cache[vid] = _md5(info[vid]["path"])
        return md5_cache[vid]

    rows, stats = [], {"md5": 0, "隔帧": 0, "没找到": 0}
    for vid in cands:
        me = info[vid]
        best = None          # (证据, 代表视频id)
        # ① 逐字节相同
        for other in by_size.get(me["size"], []):
            if other == vid:
                continue
            if md5_of(other) == md5_of(vid):
                best = ("angles.csv md5 相同（逐字节一样）", other)
                stats["md5"] += 1
                break
        # ② 隔帧复制
        if best is None:
            small, sidx = _load(me["path"])
            if small:
                for other, od in info.items():
                    # 隔帧复制：行数必须是约 2 倍。先按行数筛掉 99% 的对手，
                    # 不然要把 270 张表都读成浮点（实测 65 秒）。
                    if other == vid or abs(od["n"] - 2 * me["n"]) > 2:
                        continue
                    big, bidx = _load(od["path"])
                    if not big:
                        continue
                    rate = _same_every_other(small, sidx, big, bidx)
                    if rate is not None and rate >= DUP_RATIO:
                        if best is None or rate > best[0]:
                            best = ("隔帧复制：隔一行取一行后 4 个角度列 %.1f%% 逐值相同"
                                    % (rate * 100), other)
                if best is not None:
                    stats["隔帧"] += 1
        if best is None:
            stats["没找到"] += 1
            if verbose:
                print("  #%-4s %-42s 没找到副本" % (vid, me["name"][:42]))
            continue
        ev, other = best
        rows.append({"dup_id": vid, "dup_name": me["name"],
                     "orig_id": other, "orig_name": info[other]["name"],
                     "证据": ev})
        if verbose:
            print("  #%-4s → #%-4s %-40s %s" % (vid, other, me["name"][:40], ev))

    # 和旧缓存交叉核对（只作参考，不改判）
    pairs = _cache_pairs()
    same = diff = 0
    for r in rows:
        key = tuple(sorted((r["dup_name"], r["orig_name"])))
        if key in pairs:
            same += 1
            r["证据"] += "；与旧缓存一致"
        else:
            diff += 1
            r["证据"] += "；旧缓存里没有这一对"
    stats["旧缓存一致"] = same
    stats["旧缓存不一致"] = diff
    if verbose:
        print("旧缓存交叉核对：一致 %d 对，不在缓存里 %d 对" % (same, diff))
    return rows, stats


def write_csv(rows, path=OUT_CSV):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["重复视频id", "代表视频id", "证据"])
        for r in rows:
            w.writerow([r["dup_id"], r["orig_id"], r["证据"]])
    return path


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="找出骨架完全重复的视频（只读）")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写 CSV")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    rows, stats = find(verbose=not a.quiet)
    print()
    print("结论：%d 段是副本（md5 相同 %d、隔帧 %d），另有 %d 段没找到副本"
          % (len(rows), stats["md5"], stats["隔帧"], stats["没找到"]))
    if a.dry_run:
        print("--dry-run：没有写文件")
        return
    p = write_csv(rows)
    print("已写：%s（%d 行）" % (p, len(rows)))


if __name__ == "__main__":
    main()
