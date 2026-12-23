#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
素材利用率盘点:手上有多少视频、用上了多少、剩下的卡在哪一步。

四道关,逐道统计:
    ① 有素材      原始视频树里的文件
    ② 去重后      按内容判重(同一段被复制成多个文件名的只算一份)
    ③ 已分析      跑过姿态,有 *_angles.csv,能提出挥拍特征
    ④ 已标注      有人工技术标注,能进训练集

每一道漏掉的都单独列出来,说明卡在哪、要做什么才能用上。

用法:
    python audit_coverage.py              # 概览 + 未利用清单
    python audit_coverage.py --csv 盘点.csv  # 导出逐个视频的明细
"""

import argparse
import collections
import csv
import glob
import hashlib
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
from technique_taxonomy import CN2SLUG, NOT_A_STROKE  # noqa: E402

RAW = P.under("挑战杯视频")
DATASET = P.under("dataset")
RA = P.under("reference_analysis")
SCORING_SHEET = P.under("待打分", "打分表.csv")
EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
HASH_BYTES = 8 * 1024 * 1024


def read_any(path):
    if not os.path.exists(path):
        return []
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            with open(path, encoding=enc) as f:
                return list(csv.DictReader(f))
        except (UnicodeDecodeError, LookupError):
            continue
    return []


def walk_videos(root):
    """原始树里的视频文件。跳过 macOS 的 ._ 伴随文件(不是真视频)。"""
    out = []
    for base, _dirs, files in os.walk(root):
        for fn in files:
            if fn.startswith("._") or not fn.lower().endswith(EXTS):
                continue
            out.append(os.path.join(base, fn))
    return sorted(out)


def content_key(path):
    """(大小, 前8MB哈希) —— 完全复制的副本会撞到同一个 key。"""
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    return (size, None)      # 先只用大小分桶,哈希延后算(省IO)


def dedup(paths):
    """→ {代表路径: [同内容的全部路径]}。同大小的才算哈希。"""
    bysize = collections.defaultdict(list)
    for p in paths:
        try:
            bysize[os.path.getsize(p)].append(p)
        except OSError:
            pass
    groups = {}
    for _size, ps in bysize.items():
        if len(ps) == 1:
            groups[ps[0]] = ps
            continue
        byhash = collections.defaultdict(list)
        for p in ps:
            try:
                h = hashlib.md5()
                with open(p, "rb") as f:
                    h.update(f.read(HASH_BYTES))
                byhash[h.hexdigest()].append(p)
            except OSError:
                byhash[p].append(p)
        for _h, g in byhash.items():
            # 代表取日期最新的那份(与 video_dedup 的裁决规则一致)
            rep = max(sorted(g), key=lambda x: os.path.getmtime(x))
            groups[rep] = sorted(g)
    return groups


def file_key(path):
    """内容指纹 (大小, 前8MB的MD5)。

    为什么不用路径/realpath 对齐: dataset 里的副本是**硬链接**,
    硬链接没有"目标路径"可解析,realpath 返回它自己 —— 用路径匹配
    会把 100 多个已分析视频全判成"没分析过"(第一版就踩了这个坑)。
    按内容指纹匹配则与是硬链、复制还是改名都无关。
    """
    try:
        size = os.path.getsize(path)
        h = hashlib.md5()
        with open(path, "rb") as f:
            h.update(f.read(HASH_BYTES))
        return (size, h.hexdigest())
    except OSError:
        return None


# reference_analysis 下这些是"来源"目录,不是技术标签 —— 视频只待在这里面
# 等于没有技术标签,进不了训练集(train_technique_classifier 也是这么排除的)
SOURCE_ONLY_SUBSETS = {"wang_all", "students", "lessons", "matches"}


def analyzed_index():
    """已分析的视频 → {内容指纹: [(子集, 分析目录名)]}(找不到源文件的单列)。"""
    import make_scoring_package as msp
    key2dirs = collections.defaultdict(list)
    unresolved = []
    for sub in sorted(os.listdir(RA)):
        sub_dir = os.path.join(RA, sub)
        if not os.path.isdir(sub_dir):
            continue
        for name in sorted(os.listdir(sub_dir)):
            vd = os.path.join(sub_dir, name)
            if not os.path.isdir(vd):
                continue
            if not glob.glob(os.path.join(vd, "*_angles.csv")):
                continue
            p = msp.resolve_source(sub, name)
            k = file_key(p) if p else None
            if k:
                key2dirs[k].append((sub, name))
            else:
                unresolved.append(name)
    return key2dirs, sorted(set(unresolved))


def labeled_videos():
    """有人工技术标注的分析目录名集合。"""
    out = set()
    srcs = [SCORING_SHEET]
    srcs += [os.path.join(RA, s, "_label_queue.csv") for s in ("matches",
                                                               "students")]
    for p in srcs:
        for r in read_any(p):
            cn = (r.get("动作类型") or "").strip()
            v = (r.get("视频文件名") or "").strip()
            if v and cn and cn not in NOT_A_STROKE and cn in CN2SLUG:
                out.add(v)
    return out


def main():
    ap = argparse.ArgumentParser(description="素材利用率盘点")
    ap.add_argument("--csv", default=None, help="导出逐视频明细")
    args = ap.parse_args()

    print("=" * 78)
    print("素材利用率盘点")
    print("=" * 78)

    raw = walk_videos(RAW)
    bydir = collections.Counter(
        os.path.relpath(p, RAW).split(os.sep)[0] for p in raw)
    print(f"① 原始素材: {len(raw)} 个视频")
    for d, n in sorted(bydir.items(), key=lambda kv: -kv[1]):
        print(f"      {n:>4}  {d}")

    groups = dedup(raw)
    n_dupfiles = len(raw) - len(groups)
    print(f"\n② 去重后独立内容: {len(groups)} 个"
          f"  (发现 {n_dupfiles} 个重复副本)")
    dups = {k: v for k, v in groups.items() if len(v) > 1}
    if dups:
        print(f"   重复组 {len(dups)} 组,例如:")
        for rep, g in list(sorted(dups.items()))[:3]:
            print(f"      {os.path.basename(rep)}  ← 与 "
                  f"{', '.join(os.path.basename(x) for x in g if x != rep)} 同内容")

    key2dirs, unresolved = analyzed_index()
    lab = labeled_videos()
    if unresolved:
        print(f"\n   注: {len(unresolved)} 个分析目录找不回源视频文件"
              f"(源可能已删/改名),不计入下面的对账")

    rows = []
    n_ana = n_lab = n_auto = 0
    for rep, g in sorted(groups.items()):
        # 组内任一副本被分析过,就算这段内容已分析(按内容指纹匹配)
        pairs = []
        for p in g:
            k = file_key(p)
            if k:
                pairs += key2dirs.get(k, [])
        dirs = [n for _s, n in pairs]
        subs = {s for s, _n in pairs}
        is_ana = bool(pairs)
        is_lab = any(d in lab for d in dirs)
        # 待在技术子集目录里 = 有"文件夹自动标签",能直接进训练
        tech_subs = sorted(subs - SOURCE_ONLY_SUBSETS)
        is_auto = bool(tech_subs)
        n_ana += is_ana
        n_lab += is_lab
        n_auto += (is_auto and not is_lab)
        if is_lab:
            state = "人工标注"
        elif is_auto:
            state = "文件夹自动标签"
        elif is_ana:
            state = "无任何技术标签"
        else:
            state = "未分析"
        rows.append({
            "视频": os.path.relpath(rep, RAW),
            "所在目录": os.path.relpath(rep, RAW).split(os.sep)[0],
            "同内容副本数": len(g),
            "已分析": "是" if is_ana else "否",
            "状态": state,
            "技术子集": ";".join(tech_subs),
            "分析目录": ";".join(sorted(set(dirs))),
        })

    print(f"\n③ 已做姿态分析: {n_ana} / {len(groups)} "
          f"({n_ana/len(groups)*100:.0f}%)")
    print(f"④ 能进训练集的(有技术标签): {n_lab + n_auto} / {len(groups)} "
          f"({(n_lab+n_auto)/len(groups)*100:.0f}%)"
          f"  = 人工标注 {n_lab} + 文件夹自动标签 {n_auto}")

    # ---- 未利用清单 --------------------------------------------------------
    not_ana = [r for r in rows if r["状态"] == "未分析"]
    no_label = [r for r in rows if r["状态"] == "无任何技术标签"]

    print("\n" + "-" * 78)
    print(f"【卡在第③关】还没跑姿态分析: {len(not_ana)} 个")
    print("-" * 78)
    if not_ana:
        for r in not_ana:
            print(f"      {r['视频']}")
        print("   要用上: 跑 batch_reference.py 做姿态分析(每视频约几分钟)")

    print("\n" + "-" * 78)
    print(f"【卡在第④关】姿态算好了、但没有任何技术标签: {len(no_label)} 个")
    print("   —— 这些是真正被浪费的素材: 算力已经花了,只差一个技术名就能进训练")
    print("-" * 78)
    if no_label:
        bd = collections.Counter(r["所在目录"] for r in no_label)
        for d, n in sorted(bd.items(), key=lambda kv: -kv[1]):
            print(f"   {n:>4}  {d}")
        top_dir = max(bd.items(), key=lambda kv: kv[1])[0]
        print(f"\n   其中 {bd[top_dir]} 个来自『{top_dir}』。这些视频文件名是"
              "哈希串、看不出技术,\n"
              "   只能靠人看。要不要标取决于它们拍的是不是当前缺样本的技术 ——"
              "\n   建议先抽查几个确认内容,再决定整批标还是只挑需要的。")
        print("\n   前 10 个:")
        for r in no_label[:10]:
            print(f"      {r['视频']}")
        if len(no_label) > 10:
            print(f"      … 其余见导出的 CSV")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n逐视频明细已存: {args.csv}")


if __name__ == "__main__":
    main()
