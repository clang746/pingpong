#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 5 步：把公开数据集的类名对到 analysis/technique_taxonomy.py 的 21 类。

三条硬规矩（任务书）：
  1. 一个公开类只对一个我们的类，不许一对多，也不许把两个我们的类当一个；
  2. 英文 push 是搓球、不是推挡；block 才是推挡；
  3. 拿不准的一律「待用户裁决」，分类表里没有的写 pub_only:<原名>。

状态只有三种：确定 / 待用户裁决 / 我们没有。
"""
import collections
import csv
import os
import sys
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from technique_taxonomy import to_slug, to_cn  # noqa: E402

OUT = DATA_ROOT + "/_wb_017\pub_label_map.csv"

# (dataset, label_raw, 我们的 slug 或 pub_only:xxx, 状态, 理由)
RAW = [
    # ---------------- T3Set：7 类，标注不带正反手 ----------------
    ("T3Set", "topspin", "forehand_loop", "待用户裁决",
     "上旋/弧圈。数据只写 topspin，不标正反手；正手=forehand_loop、反手=backhand_loop，二选一等于猜"),
    ("T3Set", "push", "backhand_push_short", "待用户裁决",
     "英文 push = 搓球（不是推挡）。数据不标正反手：正手快搓 / 反手搓球"),
    ("T3Set", "block", "backhand_push_block", "待用户裁决",
     "block = 挡/推挡。数据不标正反手：正手推挡 / 反手推挡"),
    ("T3Set", "attack", "forehand_drive", "待用户裁决",
     "攻球。数据不标正反手：正手攻球 / 反手快攻"),
    ("T3Set", "flick", "backhand_flick", "待用户裁决",
     "拧/挑/快拨，本身就有歧义，任务书要求 flick 一律待裁决"),
    ("T3Set", "short", "pub_only:short", "我们没有",
     "摆短/短球，分类表里没有单独这一类"),
    ("T3Set", "pendulum", "serve_side_topspin", "待用户裁决",
     "钟摆式发球，通常带侧旋，但数据不标旋转方向，无法在侧上/侧下/下旋之间定"),

    # ---------------- TTStroke-21：20 类，带正反手 ----------------
    ("TTStroke-21", "Serve Forehand Backspin", "serve_backspin", "确定",
     "正手下旋发球；我们的下旋只有一类，不分正反手"),
    ("TTStroke-21", "Serve Backhand Spin", "serve_side_topspin", "待用户裁决",
     "只写 Spin，没写上下旋"),
    ("TTStroke-21", "Serve Forehand Sidespin", "serve_side_topspin", "待用户裁决",
     "侧旋没写侧上还是侧下"),
    ("TTStroke-21", "Serve Backhand Sidespin", "serve_side_topspin", "待用户裁决",
     "侧旋没写侧上还是侧下"),
    ("TTStroke-21", "Serve Forehand Topspin", "serve_side_topspin", "待用户裁决",
     "上旋发球，和我们的侧上旋不完全等同"),
    ("TTStroke-21", "Serve Backhand Topspin", "serve_side_topspin", "待用户裁决",
     "上旋发球，和我们的侧上旋不完全等同"),
    ("TTStroke-21", "Serve Forehand Loop", "serve_side_topspin", "待用户裁决",
     "正手勾/奔球类发球，对应不上我们四类发球里的任何一类"),
    ("TTStroke-21", "Serve Backhand Loop", "serve_side_topspin", "待用户裁决",
     "反手发球，对应不上我们四类发球里的任何一类"),
    ("TTStroke-21", "Offensive Forehand Hit", "forehand_drive", "确定",
     "正手攻球"),
    ("TTStroke-21", "Offensive Backhand Hit", "backhand_drive", "确定",
     "反手攻球 = 我们的反手快攻（别名）"),
    ("TTStroke-21", "Offensive Forehand Loop", "forehand_loop", "确定",
     "正手弧圈"),
    ("TTStroke-21", "Offensive Backhand Loop", "backhand_loop", "确定",
     "反手弧圈"),
    ("TTStroke-21", "Offensive Forehand Flip", "pub_only:forehand_flip", "我们没有",
     "正手挑打/正手拧，分类表只有反手快拨，没有正手同类"),
    ("TTStroke-21", "Offensive Backhand Flip", "backhand_flick", "待用户裁决",
     "flip 是挑打还是快拨说不准，任务书要求待裁决"),
    ("TTStroke-21", "Defensive Forehand Push", "forehand_push_short", "确定",
     "push = 搓球；正手搓球是正手快搓的别名"),
    ("TTStroke-21", "Defensive Backhand Push", "backhand_push_short", "确定",
     "push = 搓球；反手搓球"),
    ("TTStroke-21", "Defensive Forehand Block", "forehand_push_block", "确定",
     "block = 推挡，正手推挡"),
    ("TTStroke-21", "Defensive Backhand Block", "backhand_push_block", "确定",
     "block = 推挡，反手推挡"),
    ("TTStroke-21", "Defensive Forehand Backspin", "forehand_push_short", "待用户裁决",
     "防御性下旋球，可能是搓也可能是削，数据没说清"),
    ("TTStroke-21", "Defensive Backhand Backspin", "backhand_push_short", "待用户裁决",
     "防御性下旋球，可能是搓也可能是削，数据没说清"),

    # ---------------- P2ANet：14 类，只核实到 6 个名字 ----------------
    ("P2ANet", "Side Spin Serve", "serve_side_topspin", "待用户裁决",
     "侧旋发球，没写侧上还是侧下"),
    ("P2ANet", "Side Spin", "serve_side_topspin", "待用户裁决",
     "论文正文只出现 Side Spin 这个说法，属发球还是相持球未核实"),
    ("P2ANet", "Neutral", "pub_only:neutral", "我们没有",
     "发球环节里的不规则/无效动作，不是一项技术"),
    ("P2ANet", "Drive", "forehand_drive", "待用户裁决",
     "drive = 攻球；转播画面里正反手都有，数据不分"),
    ("P2ANet", "Control", "pub_only:control", "我们没有",
     "归不进其他类的非发球动作，不是一项技术"),
    ("P2ANet", "Serve", "serve_side_topspin", "待用户裁决",
     "8 类粗分组里的「发球」大类，对应不到具体哪一种发球"),
    ("P2ANet", "（其余 8 类）", "pub_only:unverified", "我们没有",
     "完整 14 类名单只在论文 Figure 1 的图片里，正文未列出，未核实"),

    # ---------------- 没有挥拍类别的 ----------------
    ("OpenTTGames", "（无挥拍类别，只有 bounce / net / empty 事件）", "pub_only:no_stroke_label", "我们没有",
     "事件级标注，不含技术类别；按任务书不转骨架"),
    ("SPIN", "（无挥拍类别，只有球/姿态/旋转）", "pub_only:no_stroke_label", "我们没有",
     "只有球轨迹、15 点姿态、旋转三档；且没给出下载地址"),
]


def main():
    rows = []
    for ds, raw, slug, status, why in RAW:
        cn = to_cn(slug) if not slug.startswith("pub_only:") else ""
        if not slug.startswith("pub_only:"):
            assert to_slug(cn) == slug, f"分类表里没有 {slug}"
        rows.append(dict(dataset=ds, label_raw=raw, 我们的slug=slug, 我们的中文名=cn,
                         状态=status, 理由=why))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "label_raw", "我们的slug",
                                          "我们的中文名", "状态", "理由"])
        w.writeheader()
        w.writerows(rows)
    c = collections.Counter((r["dataset"], r["状态"]) for r in rows)
    print(f"{len(rows)} 行 → {OUT}")
    for k, v in sorted(c.items()):
        print(f"  {k[0]:14s} {k[1]:6s} {v}")
    hit = {r["我们的slug"] for r in rows if r["状态"] == "确定"}
    print(f"「确定」覆盖我们 {len(hit)}/21 类：", " ".join(sorted(hit)))


if __name__ == "__main__":
    main()
