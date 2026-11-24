#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
技术动作分类表 —— 全项目唯一权威(用户 2026-08-29 确认)。

之前各脚本各自维护一份中英对照(retrain_with_labels 的 CN2SLUG 只有 9 条),
缺的技术被静默跳过,还出现过"模型分不开就把两个技术合并成一类"的错误做法。

**原则(用户明确纠正):不同的动作就是不同的动作,不因为模型分不开就合并。**
    模型分不开时正确的输出是"不确定"(可以附最像的几个候选),
    而不是宣称"这两个技术是同一个"。前者说的是模型的局限,
    后者是在篡改动作定义 —— 教练看到会认为系统不懂球。
"""

# 大类 → [(英文代号, 中文名, 别名...)]
TAXONOMY = {
    "正手": [
        ("forehand_drive", "正手攻球", ["正手快攻"]),
        ("forehand_loop", "正手弧圈", ["正手拉球", "正手拉攻"]),
        ("forehand_loop_drive", "正手前冲弧圈", []),
        ("forehand_loop_slow", "正手高吊弧圈", []),
        ("forehand_smash", "正手扣杀", []),
        ("forehand_glide", "正手滑板攻", []),
        ("forehand_push_short", "正手快搓", ["正手搓球"]),
        ("forehand_push_block", "正手推挡", []),   # 用户 2026-08-29 确认加入
        ("pivot_forehand", "侧身正手攻", []),
    ],
    "反手": [
        ("backhand_push_block", "反手推挡", []),
        ("backhand_drive", "反手快攻", ["反手攻球"]),
        ("backhand_flick", "反手快拨", []),
        ("backhand_far_attack", "反手远攻", []),
        ("backhand_smash", "反手扣杀", []),
        ("backhand_loop", "反手弧圈", ["反手拉球"]),
        ("backhand_push_short", "反手搓球", ["反手慢搓"]),
    ],
    "发球": [
        ("serve_flat", "平击发球", []),
        ("serve_backspin", "下旋", ["下旋发球"]),
        ("serve_side_backspin", "侧下旋", ["侧下旋发球"]),
        ("serve_side_topspin", "侧上旋", ["侧上旋发球", "勾手侧上"]),
    ],
    "组合": [
        ("combo_push_attack", "左推右攻", []),
    ],
}

# 派生表
SLUG2CN = {slug: cn for items in TAXONOMY.values() for slug, cn, _ in items}
SLUG2GROUP = {slug: g for g, items in TAXONOMY.items() for slug, _, _ in items}
ALL_SLUGS = list(SLUG2CN)

CN2SLUG = {}
for _g, _items in TAXONOMY.items():
    for _slug, _cn, _alias in _items:
        CN2SLUG[_cn] = _slug
        for _a in _alias:
            CN2SLUG[_a] = _slug

# 分类表里没有、但人工标注中实际出现过的说法 —— 一律不静默映射,
# 归属是打球的问题不是编程的问题,列在这里等用户裁决。
# (2026-08-29 已裁决两条:『正手推挡』确认为独立技术 forehand_push_block,
#  已加入分类表;『正手搓球』确认为『正手快搓』的另一个正确叫法,已设为别名。)
PENDING_CN = {}

# 非技术标记
NOT_A_STROKE = {"-", "", "无效"}


def to_slug(cn):
    """中文技术名 → 英文代号。不认识返回 None(绝不猜)。"""
    return CN2SLUG.get(str(cn).strip())


def to_cn(slug):
    return SLUG2CN.get(slug, slug)


def group_of(slug):
    """英文代号 → 大类(正手/反手/发球/组合)。用于"大类分对没有"的分层评估。"""
    return SLUG2GROUP.get(slug, "未知")


def describe(slug):
    return f"{to_cn(slug)}({slug})"


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"技术动作分类表 —— 共 {len(ALL_SLUGS)} 类")
    for g, items in TAXONOMY.items():
        print(f"\n【{g}类】{len(items)} 种")
        for slug, cn, alias in items:
            a = f"   别名: {'、'.join(alias)}" if alias else ""
            print(f"    {slug:<24}{cn}{a}")
    if PENDING_CN:
        print("\n【待裁决】标注里出现但不在分类表中的说法:")
        for cn, why in PENDING_CN.items():
            print(f"    {cn}: {why}")
