#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把"改文件夹名"式的人工标注,批量填进打分表。

用户的标注方式(2026-08-29):
    把关键帧文件夹改名成 `<视频名><技术><评价>`,例如
        ball_trajectory__back__001_ae077c反手推挡yes      → 整段: 反手推挡, 规范
        ball_trajectory__back__002_a0fb2f反手推挡重心过高  → 整段: 反手推挡, 不规范(重心过高)
    个别视频中途换技术或有废拍,则在名字里写例外,例如
        ...008_c2f0ac第1至67和70帧反手推挡yes第68至78帧正手攻球yes
    (这里的"帧"指关键帧序号 stroke_NNN,不是视频帧号。)

处理原则:
    - 整段统一的,直接按技术+评价铺满该视频所有拍。
    - 带例外的 8 个视频,解读**逐条写死在下面的 EXCEPTIONS 表里**并打印出来,
      方便你核对——中文范围表述(前四帧/第二十九帧/第567帧/后两帧)歧义太多,
      写正则去猜比人工列表更容易出错,而且错了不会报警。
    - 名字里没交代到的拍**留空**,不替你猜(见 UNSPECIFIED 输出)。
    - 标"无效"的拍按已有表约定填 动作类型="-"、动作是否规范留空。

用法:
    python fill_sheet_from_folders.py --dry-run   # 只看会填成什么,不写文件
    python fill_sheet_from_folders.py             # 真填(先自动备份)
"""

import argparse
import collections
import csv
import os
import re
import shutil
import sys
import zipfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import paths as P  # noqa: E402
ZIP = P.under("待打分", "关键帧 (2).zip")
SHEET = P.under("待打分", "打分表.csv")
USER_COLS = ["动作类型", "动作是否规范", "缺陷类型", "备注"]
# 备注里留下出处: 这批标注是**整段视频级**的(一个文件夹名管一整段),
# 不是逐拍看过来的。下游统计必须知道这件事,否则会高估标注的信息量。
PROVENANCE = "文件夹名整段标注(未逐拍复核)"

# 已知技术词(按长度降序匹配,避免"正手推挡"被"正手"截断)
TECHNIQUES = ["反手推挡", "正手推挡", "反手攻球", "正手攻球", "反手拉球",
              "正手拉球", "反手搓球", "正手搓球", "平击发球", "反手快撕"]

# ---------------------------------------------------------------------------
# 带例外的视频: 逐拍解读写死在这里,每条都打印出来供核对。
#   (起, 止, 技术, 是否规范, 备注)  —— 起止含两端,序号即关键帧#
# ---------------------------------------------------------------------------
EXCEPTIONS = {
    # "前四帧反手推挡yes,第六帧正手攻球yes"(共6拍)→ 第5拍名字里没提,留空
    "ball_trajectory__back__008_13cc40": [
        (1, 4, "反手推挡", "y", ""),
        (6, 6, "正手攻球", "y", ""),
    ],
    # "前28帧反手推挡yes,第二十九帧正手攻球yes"(共29拍)
    "ball_trajectory__front_side__003_40ad43": [
        (1, 28, "反手推挡", "y", ""),
        (29, 29, "正手攻球", "y", ""),
    ],
    # "前26帧反手推挡yes第27帧正手攻球yes"(共27拍)
    "ball_trajectory__front_side__006_90456e": [
        (1, 26, "反手推挡", "y", ""),
        (27, 27, "正手攻球", "y", ""),
    ],
    # "第1至67和70帧反手推挡yes第68至78帧正手攻球yes"(共78拍)
    # 第70拍两句都覆盖到 → 按"专门点名的更具体"处理: 70 判反手推挡,并在备注注明
    "ball_trajectory__front_side__008_c2f0ac": [
        (1, 67, "反手推挡", "y", ""),
        (68, 69, "正手攻球", "y", ""),
        (70, 70, "反手推挡", "y", "名字里第70帧被单独点名为反手推挡,已按此填"),
        (71, 78, "正手攻球", "y", ""),
    ],
    # "第一帧反手推挡yes,后四帧无效"(共5拍)
    "ball_trajectory__front_side__009_696092": [
        (1, 1, "反手推挡", "y", ""),
        (2, 5, "-", "", "无效拍"),
    ],
    # "正手拉球yes,后两帧无效"(共8拍)
    "school_team__wide__001_4f36fe": [
        (1, 6, "正手拉球", "y", ""),
        (7, 8, "-", "", "无效拍"),
    ],
    # "正手拉球yes,第五帧无效"(共8拍)
    "school_team__wide__002_3de882": [
        (1, 4, "正手拉球", "y", ""),
        (5, 5, "-", "", "无效拍"),
        (6, 8, "正手拉球", "y", ""),
    ],
    # "第567帧正手推挡yes,第十帧无效,其余为正手拉球yes"(共10拍)
    # "第567帧"在只有10拍的视频里只能是第5、6、7拍
    "school_team__wide__003_bbf0ae": [
        (1, 4, "正手拉球", "y", ""),
        (5, 7, "正手推挡", "y", "名字里'第567帧'解读为第5、6、7拍"),
        (8, 9, "正手拉球", "y", ""),
        (10, 10, "-", "", "无效拍"),
    ],
}


def read_any(path):
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            with open(path, encoding=enc) as f:
                return list(csv.DictReader(f))
        except (UnicodeDecodeError, LookupError):
            continue
    return []


def scan_zip(path):
    """压缩包 → {文件夹名: {关键帧#: 秒}}。"""
    out = collections.defaultdict(dict)
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            parts = [p for p in n.split("/") if p]
            if len(parts) == 4 and parts[3].lower().endswith(".jpg"):
                m = re.match(r"stroke_(\d+)_t([\d.]+)s\.jpg", parts[3])
                if m:
                    out[parts[2]][int(m.group(1))] = float(m.group(2))
    return out


def match_video(folder, videos):
    """文件夹名 → 打分表里的视频名。用户可能少打字符,取最长可前缀匹配。"""
    hits = [v for v in videos if folder.startswith(v)]
    if hits:
        return max(hits, key=len)
    # 用户漏字(实际出现过 ..._69609 少了尾字符): 逐个视频比对前缀公共长度
    best, best_len = None, 0
    for v in videos:
        i = 0
        while i < min(len(v), len(folder)) and v[i] == folder[i]:
            i += 1
        # 公共前缀要覆盖到视频名的哈希段才算数(只差最后1~2字符)
        if i >= len(v) - 2 and i > best_len and i > 20:
            best, best_len = v, i
    return best


def parse_uniform(folder, video):
    """整段统一的文件夹名 → (技术, 是否规范, 缺陷)。看不懂返回 None。"""
    tail = folder[len(video):].strip("_ -")
    tech = next((t for t in sorted(TECHNIQUES, key=len, reverse=True)
                 if tail.startswith(t)), None)
    if not tech:
        return None
    rest = tail[len(tech):].strip("，, 　")
    if rest.lower() in ("yes", "y", "规范", "ok"):
        return tech, "y", ""
    if not rest:
        return None
    return tech, "n", rest      # 剩下的中文即缺陷名


def build_labels(zipv, videos):
    """→ {(视频, 关键帧#): {动作类型, 动作是否规范, 缺陷类型, 备注}} + 审计信息。"""
    labels, audit, unknown = {}, [], []
    for folder, strokes in sorted(zipv.items()):
        video = match_video(folder, videos)
        if not video:
            unknown.append((folder, "对不上打分表里的任何视频"))
            continue
        n = max(strokes)
        if video in EXCEPTIONS:
            covered = set()
            for a, b, tech, flag, note in EXCEPTIONS[video]:
                for i in range(a, b + 1):
                    if i in strokes:
                        labels[(video, i)] = {
                            "动作类型": tech, "动作是否规范": flag,
                            "缺陷类型": "",
                            "备注": "; ".join(x for x in (PROVENANCE, note) if x),
                        }
                        covered.add(i)
            miss = sorted(set(strokes) - covered)
            audit.append((video, n, "逐拍例外", EXCEPTIONS[video], miss))
        else:
            p = parse_uniform(folder, video)
            if p is None:
                unknown.append((folder, "文件夹名里的技术/评价看不懂"))
                continue
            tech, flag, defect = p
            for i in strokes:
                labels[(video, i)] = {
                    "动作类型": tech, "动作是否规范": flag,
                    "缺陷类型": defect, "备注": PROVENANCE,
                }
            audit.append((video, n, "整段统一",
                          [(1, n, tech, flag, defect)], []))
    return labels, audit, unknown


def main():
    ap = argparse.ArgumentParser(description="用文件夹名标注批量填打分表")
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--sheet", default=SHEET)
    ap.add_argument("--dry-run", action="store_true", help="只预览,不写文件")
    args = ap.parse_args()

    rows = read_any(args.sheet)
    if not rows:
        sys.exit(f"[错误] 读不到打分表: {args.sheet}")
    videos = {r["视频文件名"].strip() for r in rows}
    zipv = scan_zip(args.zip)

    print("=" * 76)
    print("用关键帧文件夹名批量填打分表")
    print("=" * 76)
    print(f"打分表 {len(rows)} 行 / {len(videos)} 个视频")
    print(f"压缩包 {sum(len(v) for v in zipv.values())} 张图 / {len(zipv)} 个文件夹")

    labels, audit, unknown = build_labels(zipv, videos)

    print("\n" + "-" * 76)
    print("逐视频解读(请核对,尤其是标'逐拍例外'的)")
    print("-" * 76)
    for video, n, kind, spans, miss in audit:
        head = f"{video}  共{n}拍  [{kind}]"
        print(head)
        for a, b, tech, flag, note in spans:
            rng = f"第{a}拍" if a == b else f"第{a}-{b}拍"
            verdict = {"y": "规范", "n": "不规范", "": "—"}.get(flag, flag)
            extra = f"  缺陷={note}" if (flag == "n" and note) else (
                f"  ({note})" if note else "")
            print(f"    {rng:<12}{tech:<8}{verdict}{extra}")
        if miss:
            print(f"    ⚠️ 名字里没交代到的拍: {miss} —— 留空,没替你猜")

    if unknown:
        print("\n⚠️ 以下文件夹没能处理:")
        for f, why in unknown:
            print(f"    {f}\n        {why}")

    # ---- 写回 -------------------------------------------------------------
    n_fill = n_keep = 0
    for r in rows:
        key = (r["视频文件名"].strip(), int(r["关键帧#"]))
        lab = labels.get(key)
        if not lab:
            continue
        if r.get("动作是否规范", "").strip() or r.get("动作类型", "").strip():
            n_keep += 1          # 已有人工内容,不覆盖
            continue
        r.update(lab)
        n_fill += 1

    tech_cnt = collections.Counter(r["动作类型"] for r in rows if r["动作类型"])
    flag_cnt = collections.Counter(r["动作是否规范"] for r in rows
                                   if r["动作是否规范"])
    def_cnt = collections.Counter(r["缺陷类型"] for r in rows if r["缺陷类型"])
    blank = sum(1 for r in rows if not r["动作是否规范"].strip()
                and r["动作类型"].strip() != "-")

    print("\n" + "=" * 76)
    print("填表结果")
    print("=" * 76)
    print(f"新填 {n_fill} 拍" + (f",保留原有 {n_keep} 拍" if n_keep else ""))
    print(f"动作类型: {dict(tech_cnt.most_common())}")
    print(f"是否规范: {dict(flag_cnt)}   缺陷: {dict(def_cnt)}")
    print(f"仍为空白(名字没交代到): {blank} 拍")

    # 负样本里有多少其实是"单机位姿态测不了"的毛病 —— 上一轮就栽在这
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from validate_quality import lookup_defect
    except ImportError:
        lookup_defect = None
    if lookup_defect and def_cnt:
        print("\n负样本的缺陷类别(决定它们能不能喂姿态模型):")
        n_pose = n_non = 0
        for name, c in def_cnt.most_common():
            _dim, kind = lookup_defect(name)
            tag = {"posture": "✓ 姿态可测,可喂模型",
                   "nonpose": "✗ 单机位姿态测不了(球路/旋转/站位/战术)",
                   }.get(kind, "? 不在词表里")
            print(f"    {name:<10}{c:>4} 拍  {tag}")
            n_pose += c if kind == "posture" else 0
            n_non += c if kind == "nonpose" else 0
        if n_non:
            print(f"  → {n_non} 拍的'不规范'其实与身体姿态无关。填表照填,"
                  "但训练姿态模型时\n    必须把它们剔出去,"
                  "否则就是让模型盯着关节角度学'站位错误'。")

    # 视频级标注的统计后果: 同一视频全是同一个标签 → 没有视频内对比
    mixed = sum(1 for v in videos
                if len({r["动作是否规范"] for r in rows
                        if r["视频文件名"] == v and r["动作是否规范"]}) > 1)
    print(f"\n同一视频内同时含规范与不规范的视频: {mixed} 个")
    if mixed == 0:
        print("  ⚠️ 整段标注的必然结果: 每个视频要么全规范、要么全不规范。")
        print("     于是'视频内配对'检验做不了 —— 统计上无法区分"
              "'这个动作不规范'\n     和'这个视频的机位/选手不一样'。"
              "这批标注适合训**技术识别**,\n     用来训**规范性**则需要"
              "同一视频里既有好拍也有坏拍的逐拍标注。")

    if args.dry_run:
        print("\n(--dry-run,未写文件)")
        return

    shutil.copy2(args.sheet, args.sheet.replace(".csv", "_填表前备份.csv"))
    out = args.sheet
    try:
        f = open(out, "w", newline="", encoding="utf-8-sig")
    except PermissionError:
        out = args.sheet.replace(".csv", "_已填.csv")
        f = open(out, "w", newline="", encoding="utf-8-sig")
        print("\n⚠️ 打分表.csv 被占用(还在 Excel/WPS 里开着?),改写到 " +
              os.path.basename(out))
    with f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n已写入: {out}")
    print(f"填表前备份: {args.sheet.replace('.csv', '_填表前备份.csv')}")


if __name__ == "__main__":
    main()
