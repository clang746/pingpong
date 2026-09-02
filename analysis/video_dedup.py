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

判重方法: 先按文件大小分桶(极快),同大小的再比前 16MB 的 MD5。
    转码/裁剪过的近似重复抓不到,但完全复制的这一类能全部抓住。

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

RA = P.under("reference_analysis")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "models", "video_dedup.json")
HASH_BYTES = 16 * 1024 * 1024


def _hash_head(path, nbytes=HASH_BYTES):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(nbytes))
    return h.hexdigest()


def scan(rebuild=False):
    """→ {视频分析目录名: 规范ID}。相同内容的视频共享同一个规范ID。"""
    if not rebuild and os.path.exists(CACHE):
        try:
            with open(CACHE, encoding="utf-8") as f:
                return json.load(f)["map"]
        except (OSError, ValueError, KeyError):
            pass

    import make_scoring_package as msp
    # 收集所有分析目录名 → 源视频路径
    srcs = {}
    for sub in sorted(os.listdir(RA)):
        sub_dir = os.path.join(RA, sub)
        if not os.path.isdir(sub_dir):
            continue
        for name in sorted(os.listdir(sub_dir)):
            vd = os.path.join(sub_dir, name)
            if not os.path.isdir(vd) or name in srcs:
                continue
            p = msp.resolve_source(sub, name)
            if p:
                srcs[name] = p

    bysize = collections.defaultdict(list)
    for name, p in srcs.items():
        try:
            bysize[os.path.getsize(p)].append(name)
        except OSError:
            continue

    mapping = {}
    for size, names in bysize.items():
        if len(names) == 1:
            mapping[names[0]] = names[0]
            continue
        byhash = collections.defaultdict(list)
        for n in names:
            try:
                byhash[_hash_head(srcs[n])].append(n)
            except OSError:
                mapping[n] = n
        for _h, group in byhash.items():
            # 代表 = 源文件**日期最靠后**的那个。
            # 用户定的冲突裁决规则(2026-08-29): 同一段素材被当成两个视频、
            # 标出了不同技术时,**日期靠后的标注是对的**(标得晚 = 看过更多视频、
            # 判断更成熟)。所以代表必须是日期最新的那份,它的标注说了算。
            def _mt(n):
                try:
                    return os.path.getmtime(srcs[n])
                except OSError:
                    return 0.0
            canon = max(sorted(group), key=_mt)
            for n in group:
                mapping[n] = canon
    # 没找到源文件的,各算各的
    for sub in sorted(os.listdir(RA)):
        sub_dir = os.path.join(RA, sub)
        if os.path.isdir(sub_dir):
            for name in os.listdir(sub_dir):
                if os.path.isdir(os.path.join(sub_dir, name)):
                    mapping.setdefault(name, name)

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump({"map": mapping}, f, ensure_ascii=False, indent=1)
    return mapping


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
    """这份是不是该重复组的代表(日期最靠后的那份)?

    取标注时用它过滤: 重复视频的标注只认代表那份 —— 一来落实"日期靠后的
    是对的"这条裁决规则,二来同一段素材的挥拍不会被重复计入两次
    (同内容双份会让某个技术的样本量凭空翻倍,基准和类别权重都被带偏)。
    """
    return canonical_id(video_name) == video_name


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
    for canon, names in sorted(dups.items()):
        print(f"\n  内容相同 ×{len(names)}:")
        for n in names:
            print(f"      {n}" + ("   ← 代表" if n == canon else ""))
    print(f"\n缓存: {CACHE}")
    print("训练/统计脚本按规范ID分组,重复视频不再被当成独立证据。")


if __name__ == "__main__":
    main()
