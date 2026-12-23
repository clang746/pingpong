#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""盘活存量:盘上有、平台里没有的素材,按"能补哪个缺口"排出来。

## 为什么要单独做这件

采集通道被平台反爬挡住了(2026-09-20),新素材短期进不来。但盘上和
试验库里还有一批**早就下好、也剪好、却从没进平台**的片段 ——
这些的获取问题早就不存在,只差一步人工确认。

## 不能直接数文件

试验库的 `condensed/` 里混着三类东西,直接数会报出虚高的数字:

  1. **同一个源视频的多次重剪**(`v9_`、`v6_`、`r_` 前缀)——
     判据每改一轮就重跑一遍回归集,同一段素材躺着七八个版本
  2. **测试残留**(`smoke` 之类)
  3. **回归集里人工判定为「坏」的来源** —— 少儿集体课、画中画教学片,
     进平台只会浪费标注人力

所以按**源视频**去重,并读回归集的人工判定,坏的直接排除。

## 技术类别只能给"线索",不能给结论

盘上的片段没人标过,程序不知道里面是什么技术。唯一能用的线索是
**标题里的关键词**("forehand push"、"正手推挡")。这只是线索:
标题写着 forehand 的视频里也可能全是别的。所以输出里写的是
「标题线索」,不是「技术」—— 别把它当成已知信息去排优先级。

用法:
    python analysis/stock_report.py                 # 打印
    python analysis/stock_report.py --out 清单.md   # 存成文件
"""

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

# 标题关键词 -> 可能的技术。**只是线索**,不是判定。
HINTS = [
    (r"\bfore\s*hand\s+push\b|正手推挡|正手搓", "正手推挡"),
    (r"\bback\s*hand\s+(drive|flick|attack)\b|反手快攻|反手拨", "反手快攻"),
    (r"\bfore\s*hand\s+(drive|attack|smash)\b|正手攻|正手快攻", "正手攻球"),
    (r"\bfore\s*hand\s+(loop|topspin)\b|正手弧圈|正手拉", "正手弧圈"),
    (r"\bback\s*hand\s+(loop|topspin)\b|反手弧圈|反手拉", "反手弧圈"),
    (r"\bback\s*hand\s+push\b|反手推挡|反手搓", "反手推挡"),
    (r"\bserve\b|发球", "发球类"),
    (r"\bblock\b|挡球|防守", "防守/挡球"),
    (r"\bfootwork\b|步法|走位", "步法(非单一技术)"),
    (r"\bmultiball\b|多球", "多球(类别不定)"),
]
# 方向规划会话给的缺口优先级(2026-09-20):数字越小越急
GAP_RANK = {"正手推挡": 1, "反手快攻": 1, "正手攻球": 2, "正手弧圈": 2,
            "反手弧圈": 2, "发球类": 3, "反手推挡": 9}


def src_of(name):
    """从剪出来的文件名回推源视频 id。"""
    s = re.sub(r"^(ok_|v\d+_|r_|condensed_)", "", name)
    s = re.sub(r"_cam\d+", "", s)
    return os.path.splitext(s)[0]


def hint_of(title):
    t = (title or "").lower()
    got = [name for pat, name in HINTS if re.search(pat, t, re.I)]
    return got


def main():
    ap = argparse.ArgumentParser(description="盘上素材存量清单")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import db as D
    import import_trial as IT

    CD = os.path.join(os.path.dirname(IT.TRIAL_MEDIA), "condensed")
    if not os.path.isdir(CD):
        print("没有 condensed 目录")
        return 1
    files = [f for f in os.listdir(CD)
             if f.lower().endswith(".mp4") and not f.startswith("_")]

    # 回归集的人工判定 —— 坏的直接排除,别再浪费标注人力
    verdict = {}
    try:
        for it in json.load(open(os.path.join(HERE, "clip_regression.json"),
                                 encoding="utf-8")):
            verdict[os.path.splitext(os.path.basename(it["path"]))[0]] = \
                it.get("verdict", "")
    except Exception:
        pass

    con = D.init()
    inplat = {r["orig_name"] for r in con.execute("SELECT orig_name FROM videos")}
    ct = IT.tdb()

    by_src = {}
    for f in files:
        s = src_of(f)
        if not s or s in ("smoke",):
            continue
        d = by_src.setdefault(s, {"cuts": [], "in_plat": 0})
        d["cuts"].append(f)
        if f in inplat:
            d["in_plat"] += 1

    rows = []
    skipped_partial, skipped_bad = [], []
    for s, d in by_src.items():
        r = ct.execute("SELECT title FROM candidates WHERE url LIKE ?",
                       ("%" + s + "%",)).fetchone()
        title = (r["title"] if r and r["title"] else "")
        v = verdict.get(s, "")
        # **只保留"一段都没进平台"的。** 进了一部分的那些实测查过:
        # T5XrEhi55EY 平台里已有 6 段,盘上另外 8 段全是 `v6_`/`v7_` 前缀 ——
        # 那是判据每改一轮跑回归时对**同一段素材**的重剪,导进去就是重复内容。
        # 所以"部分已进"等于"人已经取过了",跳过是对的,不是漏。
        if d["in_plat"]:
            skipped_partial.append((s, d["in_plat"], len(d["cuts"]) - d["in_plat"]))
            continue
        if v == "坏":
            skipped_bad.append(s)
            continue
        hints = hint_of(title)
        rank = min([GAP_RANK.get(h, 5) for h in hints] or [5])
        best = sorted(d["cuts"],
                      key=lambda f: -os.path.getsize(os.path.join(CD, f)))[0]
        rows.append({
            "源": s, "标题": title, "判定": v or "没人看过",
            "剪出段数": len(d["cuts"]), "标题线索": hints, "急迫度": rank,
            "最大片段": best,
            "MB": os.path.getsize(os.path.join(CD, best)) / 2 ** 20,
        })
    rows.sort(key=lambda x: (x["急迫度"], -x["MB"]))

    L = []
    L.append("# 盘上存量素材清单(没进平台的)")
    L.append("")
    L.append("采集通道被平台反爬挡住,这批是**早就下好剪好、只差人工确认**的。")
    L.append("")
    L.append("**注意两点**:")
    L.append("")
    L.append("1. 「标题线索」是从视频标题里的关键词猜的,**不是已知的技术类别** ——")
    L.append("   盘上的片段没人标过,程序不知道里面实际是什么。别拿它当结论排优先级。")
    L.append("2. 回归集里人工判定为「坏」的来源已经排除,没列在下面。")
    L.append("")
    L.append("| 源视频 | 剪出段数 | 标题线索 | 人工判定 | 标题 |")
    L.append("|---|---|---|---|---|")
    for x in rows:
        L.append("| `%s` | %d | %s | %s | %s |"
                 % (x["源"], x["剪出段数"],
                    "、".join(x["标题线索"]) or "—", x["判定"],
                    (x["标题"] or "(没记标题)")[:46]))
    L.append("")
    L.append("共 %d 个源视频、%d 段剪好的片段没进平台。"
             % (len(rows), sum(x["剪出段数"] for x in rows)))
    L.append("")
    L.append("## 没列进来的(说明理由,免得以为是漏了)")
    L.append("")
    # 只列**盘上真有剩余**的。剩余为 0 的说明整个源已经导完了,
    # 那既不是"部分导入"也不是"漏了",列出来纯属噪音。
    part = [x for x in skipped_partial if x[2] > 0]
    full = len(skipped_partial) - len(part)
    if full:
        L.append("**已经全部导入平台的 %d 个源**:盘上没有剩余,无需处理。" % full)
        L.append("")
    if part:
        L.append("**已经取过一部分的 %d 个源**:" % len(part))
        for s2, a2, b2 in part:
            L.append("- `%s`:平台里已有 %d 段,盘上另有 %d 段" % (s2, a2, b2))
        L.append("")
        L.append("  这些盘上多出来的段,实测查过是**判据每改一轮跑回归时对同一段")
        L.append("  素材的重剪**(文件名带 `v6_`/`v7_` 之类的版本前缀),导进去")
        L.append("  就是重复内容。所以跳过是对的,不是漏。")
        L.append("")
    if skipped_bad:
        L.append("**回归集人工判定为「坏」的 %d 个源**:%s"
                 % (len(skipped_bad), "、".join("`%s`" % x for x in skipped_bad)))
        L.append("")
        L.append("  这些是讲解片/动画/集体课之类,进平台只会浪费标注人力。")
    txt = "\n".join(L)
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        print()
        print("已存:%s" % os.path.abspath(a.out))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
