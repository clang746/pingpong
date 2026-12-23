#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标注缺口报告:现在缺什么、库存里哪些素材能补、先标哪 10 段。

## 为什么改成"累计时长"不是"条数",也不再是"场次数"

2026-09-20 实测(见 analysis/models/baselines/场次与召回.csv):

    反手推挡  422 条 / 22 场次 → 该类召回 96%   ← 全库唯一学得会的
    反手快攻   79 条 /  5 场次 → 8%
    正手推挡   65 条 /  4 场次 → 2%
    正手攻球   42 条 /  7 场次 → 0%
    正手弧圈    4 条 /  3 场次 → 0%

条数早就过门槛的技术照样 0%,差别在素材量。**2026-11-03 用户定:不按场次
计数,按累计时间**(「不按场次计数,按累计时间。如果一个视频切镜头,我们也
把他切开,每一段是一个小素材」「禁止私自认为同一场球不同机位」)——
所以缺口现在按 `db.TARGET_MINUTES`(临时值 30 分钟)算,
"还差多少分钟"才是这张表的主列,口径见 `db.coverage()`。

## 这份报告只提示、不判定

哪段视频能补哪个技术,是拿**标题**猜的(`backend/title_hint.py`),
标题说是正手弧圈,片子里可能大半不是。所以:猜不出就老实写"不确定",
**绝不为了凑数硬派类别**,更不会把猜测预填进标注界面。

## 用法

    python backend/label_gap_report.py              # 看报告
    python backend/label_gap_report.py --top 20     # 多看几段
    python backend/label_gap_report.py --csv 缺口.csv
"""
import argparse
import collections
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

import db as D  # noqa: E402
import title_hint as TH  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def gap_table(con):
    """每个技术:条数 / 视频数 / 累计分钟 / 还差多少分钟。→ [dict]"""
    import technique_taxonomy as T
    have = {r["tech"]: r for r in D.coverage(con)}
    out = []
    for grp, items in T.TAXONOMY.items():
        for slug, cn, _alias in items:
            r = have.get(cn)
            n = r["n"] if r else 0
            nv = r["n_videos"] if r else 0
            mins = r["minutes"] if r else 0.0
            out.append({"技术": cn, "大类": grp, "条数": n, "视频数": nv,
                        "累计分钟": mins,
                        "还差分钟": round(max(0.0, D.TARGET_MINUTES - mins), 1),
                        "还差条数": max(0, D.TARGET_N - n),
                        "别名": "/".join(r.get("别名") or []) if r else ""})
    out.sort(key=lambda x: (-x["还差分钟"], x["条数"]))
    return out


def unlabeled(con):
    """还没有任何标注的、已处理完的视频。"""
    return con.execute(
        "SELECT v.*, (SELECT COUNT(*) FROM labels l WHERE l.video_id=v.id"
        "   AND l.deleted_at IS NULL) n"
        " FROM videos v WHERE v.status='processed'"
        " AND (SELECT COUNT(*) FROM labels l WHERE l.video_id=v.id"
        "      AND l.deleted_at IS NULL)=0"
        " ORDER BY v.id").fetchall()


def main():
    ap = argparse.ArgumentParser(description="标注缺口报告")
    ap.add_argument("--top", type=int, default=10, help="推荐先标几段")
    ap.add_argument("--csv", help="缺口表另存一份 CSV")
    a = ap.parse_args()
    con = D.init()

    print("=" * 74)
    print("标注缺口报告  —— 库: %s" % D.DB_PATH)
    print("=" * 74)
    tab = gap_table(con)
    print("\n【一】每个技术差多少(时长门槛 %d 分钟,条数门槛 %d)"
          % (D.TARGET_MINUTES, D.TARGET_N))
    print("%-12s%6s%8s%10s%10s%10s" % ("技术", "条数", "视频数", "累计分钟",
                                       "还差分钟", "还差条数"))
    for r in tab:
        mark = ""
        if r["累计分钟"] == 0:
            mark = "  ← 一条都没有"
        elif r["累计分钟"] < 1:
            mark = "  ← 累计不到 1 分钟,学不出泛化"
        elif r["还差分钟"]:
            mark = "  ← 时长不够(这是瓶颈)"
        print("%-12s%6d%8d%10.1f%10.1f%10d%s"
              % (r["技术"], r["条数"], r["视频数"], r["累计分钟"],
                 r["还差分钟"], r["还差条数"], mark))
        if r["别名"]:
            print("            (标注里还写作:%s,已按分类表归并)" % r["别名"])
    need = [r for r in tab if r["还差分钟"]]
    print("\n  %d 个技术时长不够,合计还差 %.1f 分钟。"
          % (len(need), sum(r["还差分钟"] for r in need)))
    print("  **按累计时长算**:带这个技术标注的视频时长求和,同一段视频只算一次;"
          "不同视频(含同一段的不同机位裁剪)互不相关,各算各的。")

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(tab[0].keys()))
            w.writeheader()
            w.writerows(tab)
        print("  缺口表已存:%s" % a.csv)

    # ---- 库存:还没标的素材能补哪些缺口 ----
    rows = unlabeled(con)
    print("\n【二】库存里还没标的素材:%d 段" % len(rows))
    hints = TH.video_hints(con, rows)
    guessed = [r for r in rows if hints.get(r["id"], {}).get("score", 0) > 0]
    print("  标题能对上缺口的 %d 段;猜不出或不缺的 %d 段(**不硬派类别**)"
          % (len(guessed), len(rows) - len(guessed)))
    by_tech = collections.Counter()
    for r in rows:
        why = hints.get(r["id"], {}).get("why") or ""
        if why:
            by_tech[why.split(":")[0]] += 1
    if by_tech:
        print("  按标题猜,能补的技术分布:")
        for t, n in by_tech.most_common(12):
            gap = next((x for x in tab if x["技术"] == t), None)
            g = ("还差 %.1f 分钟" % gap["还差分钟"]) if gap and gap["还差分钟"] else "不缺"
            print("      %-12s %3d 段可试  (%s)" % (t, n, g))

    # ---- 先标哪几段 ----
    print("\n【三】建议先标这 %d 段(逐段写理由;顺序 = 标注台默认顺序)" % a.top)
    ranked = sorted(rows, key=lambda r: -hints.get(r["id"], {}).get("score", 0))
    for i, r in enumerate(ranked[:a.top], 1):
        h = hints.get(r["id"], {})
        title = (h.get("title") or r["orig_name"] or "")[:52]
        why = h.get("why") or "标题猜不出技术 —— 不确定,只能靠人点开看"
        q = (r["quality_note"] if "quality_note" in r.keys() else "") or ""
        print("  %2d. #%-4s %s" % (i, r["id"], title))
        print("       理由: %s(缺口分 %d)" % (why, h.get("score", 0)))
        if q:
            print("       注意: 素材质量提示 —— %s" % q)
        print("       场次: %s" % (r["session_key"] or "未分场次"))
    if not ranked:
        print("  (没有待标素材)")

    print("\n注:哪段能补哪个技术是**按标题猜的**,只用来排顺序;"
          "标注界面不会预填技术,\n    标注者看到的仍然是空白选择框 ——"
          "猜错了顶多白点开一次,预填了就会诱导误标。")


if __name__ == "__main__":
    main()
