#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
识别"内容相同但文件名不同"的重复视频,给出规范分组。

为什么必须有(2026-08-29 实测发现):
    待打分的 30 个视频里有 7 对内容完全相同(同一段素材被复制成不同哈希名),
    实际只有 23 个独立视频。后果有两条,都很严重:

    ① **交叉验证作弊**:训练器按"视频名"分组(GroupKFold)防止模型背景记忆,
       但重复视频名字不同 → 同一段素材同时落进训练集和测试集,
       模型在测试集上见过一模一样的画面。报出来的跨视频准确率是虚高的。
    ② **基准虚假精确**:统计"几个视频支持这个基准"时,重复视频被当成
       独立证据。反手攻球侧面基准的 62 拍来自 2 个视频,而这 2 个是同一段。

## 2026-09-20 改过一次(任务 13B),两条新规矩

**一、判重的作用是防止同一素材跨折泄漏,不是删数据。**
老版本一旦判成重复,非代表那份的标注就整段不进训练。而判定本身会错 ——
拿分析目录的身份旁证核对老缓存里 9 组"是同一段"的断言:2 组被指纹证伪
(`front_side__002` 5,419,805 字节 vs `front_side__003` 5,254,053 字节,
根本是两个文件)、7 组判不了、**0 组证实**。那 2 组白丢了 60 条标注,
而且把两段不同的视频并进了同一个 GroupKFold 分组。所以现在分三档:

  - 指纹证明**是不同素材** → 各算各的,不同组,标注全进
  - 指纹证明**是同一素材** → 同一组,非代表那份不再重复计入(数据没丢,
    因为两份字节相同)
  - **判不了**(源文件已不在盘上) → **保守归到同一组,但标注照样进**:
    判错分组顶多让评估偏悲观,丢数据是实打实的、而且看不见

**二、找源文件只走记录路径,不按文件名全库搜。**
老版本用 `make_scoring_package.resolve_source`,最后一步是"全库按文件名找",
两段同名不同片的视频会搜到同一个文件、被判成同一段(任务 12 就是这么栽的);
而且分析目录只按名字收(`name in srcs` 先到先得),同名的第二个子集根本不看。
现在走 `video_identity.resolve_source`,按 (子集, 目录名) 逐个收,
按名字兜底找到的源文件标"存疑",**不参与"是不是同一段"的判定**。

用法:
    python video_dedup.py                 # 扫描并打印重复组
    python video_dedup.py --rebuild       # 强制重算缓存
    其他脚本: from video_dedup import canonical_id
"""

import argparse
import collections
import hashlib
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402
import video_identity as VI  # noqa: E402

RA = P.under("reference_analysis")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "models", "video_dedup.json")
HASH_BYTES = 16 * 1024 * 1024


def _hash_head(path, nbytes=HASH_BYTES):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()


def _entries():
    """盘上每个分析目录 -> (子集, 目录名, 指纹或None, 源文件路径或None)。

    指纹只认 `video_identity` 里**按原路径**找到的那一份;按名字兜底找到的
    一律给 None(存疑),宁可判不了也不能拿"名字一样"当"内容一样"。
    """
    out = []
    ds = P.under("dataset")
    for sub in sorted(os.listdir(RA)):
        sub_dir = os.path.join(RA, sub)
        if not os.path.isdir(sub_dir):
            continue
        idx = {}
        idx_path = os.path.join(sub_dir, "_index.csv")
        if os.path.exists(idx_path):
            import csv as _csv
            for enc in ("utf-8-sig", "gbk", "gb18030"):
                try:
                    with open(idx_path, encoding=enc) as f:
                        idx = {r.get("安全名"): r for r in _csv.DictReader(f)
                               if r.get("安全名")}
                    break
                except UnicodeDecodeError:
                    continue
        for name in sorted(os.listdir(sub_dir)):
            vd = os.path.join(sub_dir, name)
            if not os.path.isdir(vd) or name.startswith("_"):
                continue
            sc = VI.read_sidecar(vd)
            if sc and not sc.get("内容存疑"):
                out.append((sub, name, sc.get("指纹"), sc.get("相对路径")))
                continue
            # 没有旁证的现场算一次(只走记录路径,找不到就判不了)
            r = idx.get(name, {})
            rel = (r.get("相对路径") or r.get("原文件名") or "").strip()
            src, how = VI.resolve_source(ds, sub, rel, name)
            fp = None
            if src and how == VI.BY_PATH:
                try:
                    fp = VI.tag(src)
                except OSError:
                    fp = None
            out.append((sub, name, fp, src))
    return out


def scan(rebuild=False):
    """→ {分析目录名: 规范ID}。**只用于分组**,不表示"另一份该被丢掉"。

    合并规则见文件头三档。返回的 map 仍按目录名索引(老调用方不用改),
    要精确到 (子集, 目录名) 的用 `group_of_dir()`。
    """
    if not rebuild and os.path.exists(CACHE):
        try:
            with open(CACHE, encoding="utf-8") as f:
                d = json.load(f)
            if d.get("version") == 2:
                return d["map"]
        except (OSError, ValueError, KeyError):
            pass

    ents = _entries()
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    keys = [(sub, name) for sub, name, _fp, _src in ents]
    fp_of0 = {(sub, name): fp for sub, name, fp, _src in ents}
    for k in keys:
        find(k)
    # ① 指纹相同 → 同一组(真重复,可能不同名)
    byfp = collections.defaultdict(list)
    for sub, name, fp, _src in ents:
        if fp:
            byfp[fp].append((sub, name))
    for fp, lst in byfp.items():
        for k in lst[1:]:
            union(lst[0], k)
    # ② 同名、但至少一边判不了 → 保守合并(宁可评估偏悲观,不丢数据)
    #    两边指纹都有且不同 → **不合并**(任务 12 查实的那 8 组真撞车)
    byname = collections.defaultdict(list)
    for sub, name, fp, _src in ents:
        byname[name].append((sub, name, fp))
    for name, lst in byname.items():
        if len(lst) < 2:
            continue
        fps = [fp for _s, _n, fp in lst]
        if all(fps) and len(set(fps)) == len(fps):
            continue                      # 都算得出指纹且两两不同 = 确实是不同片子
        unknown = [(s2, n2) for s2, n2, fp in lst if not fp]
        if unknown:                       # 有判不了的,整组保守合并
            for k in lst[1:]:
                union((lst[0][0], lst[0][1]), (k[0], k[1]))

    # ③ 旧缓存判成同一段、现在又推不翻的 → 保守沿用它的分组。
    #    老缓存的判据(全库按名字找源文件再比 md5)已不可复现,但"推不翻"时
    #    拆开分组会让同一素材分到不同折、评估虚高;而合并的代价只是评估偏悲观。
    #    **只合并分组,不决定谁被丢掉** —— 这一组的标注全都照进。
    legacy = _legacy_pairs()
    dropped = []          # 旧配对没能沿用的,连原因一起记进缓存,别让它无声消失
    for a, b in legacy:
        ea = [k for k in keys if k[1] == a]
        eb = [k for k in keys if k[1] == b]
        if not ea or not eb:
            continue
        fa = {fp_of0[k] for k in ea if fp_of0[k]}
        fb = {fp_of0[k] for k in eb if fp_of0[k]}
        if fa and fb and not (fa & fb):
            dropped.append((a, b, "指纹证伪:两边内容不同"))
            continue
        # 旧缓存记的是**名字**。要是这个名字底下有两份内容不同的目录,
        # 就不知道它当年说的是哪一份 —— 硬并会把同名不同片的两段并成一组
        # (自测抓到过:back__007 的旧配对差点把 bpb 和 fd 两份 back__001 并了)。
        if len(fa) > 1 or len(fb) > 1:
            dropped.append((a, b, "这个名字底下有两份内容不同的目录,"
                                  "不知道旧缓存当年说的是哪一份"))
            continue
        for k in ea[1:] + eb:
            union(ea[0], k)

    # 代表:源文件日期最靠后的那份;拿不到日期就按名字排第一个
    groups = collections.defaultdict(list)
    src_of = {(sub, name): src for sub, name, _fp, src in ents}
    for k in keys:
        groups[find(k)].append(k)

    def _mt(k):
        p = src_of.get(k)
        try:
            return os.path.getmtime(p) if p else 0.0
        except OSError:
            return 0.0

    mapping, canon_dirs, why = {}, {}, {}
    fp_of = fp_of0
    for root, members in groups.items():
        rep = max(sorted(members), key=_mt)
        fps = {fp_of[m] for m in members if fp_of[m]}
        kind = ("独一份" if len(members) == 1 else
                ("指纹相同" if len(fps) == 1 and all(fp_of[m] for m in members)
                 else "判不了(保守合并)"))
        if kind == "判不了(保守合并)" and len({m[1] for m in members}) > 1:
            kind = "判不了(沿用旧缓存,保守合并)"
        for sub, name in members:
            # 目录名索引:同名不同片的两份各自成组,map 里只能记一个 ——
            # 这种情况记它自己,谁也不并谁(精确用 group_of_dir)
            mapping[name] = (name if _collides(byname, name, groups, find)
                             else rep[1])
            canon_dirs["%s/%s" % (sub, name)] = "%s/%s" % rep
            why["%s/%s" % (sub, name)] = kind
    out = {"version": 2, "map": mapping, "canon": canon_dirs, "why": why,
           "旧配对没沿用": [list(x) for x in dropped]}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return mapping


def _legacy_pairs():
    """旧缓存里"是同一段"的配对(见 models/video_dedup_旧缓存.json)。"""
    p = os.path.join(os.path.dirname(CACHE), "video_dedup_旧缓存.json")
    try:
        with open(p, encoding="utf-8") as f:
            return [tuple(x) for x in json.load(f).get("pairs", [])]
    except (OSError, ValueError):
        return []


def _collides(byname, name, groups, find):
    """同一个名字底下的几份,是不是被判成了不同素材(各成一组)。"""
    lst = byname.get(name, [])
    if len(lst) < 2:
        return False
    return len({find((s2, n2)) for s2, n2, _fp in lst}) > 1


def _cache():
    global _CACHE_OBJ
    if _CACHE_OBJ is None:
        scan()
        try:
            with open(CACHE, encoding="utf-8") as f:
                _CACHE_OBJ = json.load(f)
        except (OSError, ValueError):
            _CACHE_OBJ = {"map": {}, "canon": {}, "why": {}}
    return _CACHE_OBJ


_CACHE_OBJ = None


def group_of_dir(subset, name):
    """(子集, 目录名) → 这一份属于哪个分组(GroupKFold 用)。精确版。"""
    c = _cache()
    return c.get("canon", {}).get("%s/%s" % (subset, name), "%s/%s" % (subset, name))


def same_reason(subset, name):
    """这一份为什么被并进它那一组: 独一份 / 指纹相同 / 判不了(保守合并)。"""
    return _cache().get("why", {}).get("%s/%s" % (subset, name), "独一份")


_MAP = None


def canonical_id(video_name):
    """视频名 → 规范ID(重复视频返回同一个,即日期最靠后的那份)。"""
    global _MAP
    if _MAP is None:
        try:
            _MAP = scan()
        except Exception:
            _MAP = {}
    return _MAP.get(video_name, video_name)


def is_canonical(video_name):
    """这份是不是该组的代表。

    **只有"指纹证明是同一素材"的组才该拿它过滤数据** —— 那种情况下两份
    字节相同,丢掉副本不损失任何信息,只是避免同一拍被计两次。
    判不了的组不要用它过滤(用 `confirmed_duplicate()` 判),否则就是
    拿一个没验证的猜测去删真标注 —— 老版本就是这么白丢 60 条的。
    """
    return canonical_id(video_name) == video_name


def confirmed_duplicate(subset, name):
    """这一份是不是**指纹证实**的重复副本(不是代表的那份)。

    只有它返回 True 时,丢掉这一份的标注才是安全的。
    """
    c = _cache()
    key = "%s/%s" % (subset, name)
    return (c.get("why", {}).get(key) == "指纹相同"
            and c.get("canon", {}).get(key) != key)


def duplicates_of(video_name):
    """同组的其他副本名(不含自己)。"""
    global _MAP
    if _MAP is None:
        canonical_id(video_name)
    c = _MAP.get(video_name, video_name)
    return sorted(n for n, v in _MAP.items() if v == c and n != video_name)


def main():
    ap = argparse.ArgumentParser(description="重复视频检测")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    m = scan(rebuild=args.rebuild)
    groups = collections.defaultdict(list)
    for name, canon in m.items():
        groups[canon].append(name)
    dups = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    print("=" * 70)
    print("重复视频检测")
    print("=" * 70)
    print(f"分析目录 {len(m)} 个 → 独立内容 {len(groups)} 个 "
          f"(重复组 {len(dups)} 组,多余 {len(m)-len(groups)} 个)")
    c = _cache()
    for canon, names in sorted(dups.items()):
        kinds = {c.get("why", {}).get(k, "?") for k in c.get("why", {})
                 if k.split("/")[-1] in names}
        print(f"\n  归为一组 ×{len(names)}  ({'/'.join(sorted(kinds))}):")
        for n in names:
            print(f"      {n}" + ("   ← 代表" if n == canon else ""))
    nd = c.get("旧配对没沿用") or []
    if nd:
        print(f"\n旧缓存里没能沿用的配对 {len(nd)} 组(它们各自成组):")
        for a, b, w in nd:
            print(f"      {a}  \u21db  {b}    {w}")
    print("\n注:『判不了(保守合并)』的组只影响分组,标注照样进训练 ——"
          "\n    只有『指纹相同』才允许丢掉副本的标注。")
    print(f"\n缓存: {CACHE}")
    print("训练/统计脚本按规范ID分组,重复视频不再被当成独立证据。")


if __name__ == "__main__":
    main()
