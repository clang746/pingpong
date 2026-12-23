#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把"改文件夹名"式的标注填进**标注批次**表(标注批次\\标注表.csv)。

与 fill_sheet_from_folders.py 的区别:目标表不同、列名不同(那张是旧的
"打分表",这张把姿态与非姿态拆成了两列),而且这批出现了新说法「无意义」。
两张表的 schema 差得远,合成一个脚本反而更难读,所以分开;
旧表那张流程已经跑完,以后不会再动。

标注来源:`标注批次\\关键帧 (3).zip`
    顶层 19 个文件夹 = 本批新标(113 张图,与表里 113 行拍号一一对应)
    嵌套 `关键帧/关键帧/` 30 个 = 上一轮打分表的标注,已处理过,本脚本忽略

新出现的说法「无意义」= 这一拍不是真的挥拍(捡球/走动/误检)。
    按既有约定填 动作类型="-"、身体动作是否规范留空、备注注明。
    这是关于**挥拍检测**的负样本,不是关于动作质量的。

用法:
    python fill_batch_from_folders.py --dry-run
    python fill_batch_from_folders.py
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

ZIP = P.under("标注批次", "关键帧 (3).zip")
SHEET = P.under("标注批次", "标注表.csv")
FILL_COLS = ["身体动作是否规范", "主要姿态缺陷", "次要姿态缺陷",
             "非姿态问题", "备注"]
PROVENANCE = "文件夹名标注"
JUNK = "无意义"

# ---------------------------------------------------------------------------
# 逐文件夹解读。整段统一的直接写 (技术, 规范, 缺陷);
# 带"第一张/后三张"这类逐图例外的,写成 {图序: (技术,规范,缺陷)},图序从 1 起。
# 中文序数表述歧义太多,写正则去猜错了不会报警,所以逐条写死并全部打印出来核对。
# ---------------------------------------------------------------------------
UNIFORM = {
    "17-b33d0e586a02_e7d89f":              ("正手拉球", "规范", ""),
    "6C0500.MP4-54e17e95ee97_28e155":      ("反手攻球", "规范", ""),
    # ⚠️ 该视频原文件名是"反手扣杀",用户标了"反手攻球" —— 以用户标注为准并提示
    "9C0503.MP4-07f81768ae1c_df3d75":      ("反手攻球", "规范", ""),
    # ⚠️ 该视频在旧打分表里被整段标为"反手推挡"(32拍),本批逐拍标出 7 拍是正手攻球。
    #    逐拍标注比整段更精细,按日期靠后规则以本批为准,但需提示用户。
    "ball_trajectory__back__001_ae077c":   ("正手攻球", "规范", ""),
    "ball_trajectory__back__006_e17c4a":   (JUNK, "", ""),
    "lessons__008_3af27d":                 (JUNK, "", ""),
    "lessons__015_5b026d":                 (JUNK, "", ""),
    "lessons__017_5380a3":                 (JUNK, "", ""),
    "lessons__021_ca3f71":                 (JUNK, "", ""),
    "lessons__023_35fdd2":                 ("反手推挡", "规范", ""),
    # 本批**唯一**的"不规范"标注
    "lessons__026_601dc2":                 ("正手攻球", "不规范", "重心太高"),
    "school_team__closeup__002_f8ac23":    ("正手推挡", "规范", ""),
    "students__002_74fdd3":                (JUNK, "", ""),
    "students__009_aa5f3f":                (JUNK, "", ""),
    "students__010_95227e":                (JUNK, "", ""),
    "students__011_d51e49":                (JUNK, "", ""),
    "students__012_360902":                ("反手推挡", "规范", ""),
}

EXCEPTIONS = {
    # "第一张正手平击发球,第二张正手攻球，yes"(共2张)
    "C0448.MP43-01dba8ac7415_085b48": {
        1: ("正手平击发球", "规范", ""),
        2: ("正手攻球", "规范", ""),
    },
    # "正手攻球yes，后三张无意义"(共7张 → 前4张正手攻球,后3张无意义)
    "ball_trajectory__side__003_101b05": {
        1: ("正手攻球", "规范", ""), 2: ("正手攻球", "规范", ""),
        3: ("正手攻球", "规范", ""), 4: ("正手攻球", "规范", ""),
        5: (JUNK, "", ""), 6: (JUNK, "", ""), 7: (JUNK, "", ""),
    },
}

# 用户写法 → 分类表里的正式名。不确定的一律提示,不静默改。
TECH_ALIAS = {"正手平击发球": "平击发球"}
DEFECT_ALIAS = {"重心太高": "重心过高(不屈膝)"}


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


def scan_zip(path):
    """→ {文件夹名: [(图序, 拍号)]}(只取顶层,忽略嵌套的旧标注)。"""
    out = collections.defaultdict(list)
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            p = [x for x in n.split("/") if x]
            if (len(p) == 3 and p[0] == "关键帧" and p[1] != "关键帧"
                    and n.lower().endswith(".jpg")):
                m = re.match(r"stroke_(\d+)", p[2])
                if m:
                    out[p[1]].append((p[2], m.group(1)))
    return {k: [idx for _f, idx in sorted(v)] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description="把文件夹名标注填进标注批次表")
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--sheet", default=SHEET)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_any(args.sheet)
    if not rows:
        sys.exit(f"[错误] 读不到标注表: {args.sheet}")
    # 这张批次表当初只问规范性,没有"动作类型"列。
    # 用户这次连技术一起标了,不补这一列就等于把技术标注扔掉。
    if "动作类型" not in rows[0]:
        for r in rows:
            r["动作类型"] = ""
        print("[补列] 标注表原本没有『动作类型』列,已新增 —— "
              "否则你标的技术会被丢弃")
    folders = scan_zip(args.zip)

    print("=" * 78)
    print("用关键帧文件夹名填标注批次表")
    print("=" * 78)
    print(f"标注表 {len(rows)} 行 / 压缩包顶层 {len(folders)} 个文件夹 "
          f"/ 共 {sum(len(v) for v in folders.values())} 张图")

    videos = {r["视频文件名"].strip() for r in rows}
    labels, notes, unknown = {}, [], []
    print("\n" + "-" * 78)
    print("逐文件夹解读(请核对)")
    print("-" * 78)
    for folder in sorted(folders):
        strokes = folders[folder]
        vid = max((v for v in videos if folder.startswith(v)),
                  key=len, default=None)
        if not vid:
            unknown.append(folder)
            continue
        if vid in EXCEPTIONS:
            per = EXCEPTIONS[vid]
            print(f"{vid}  共{len(strokes)}张  [逐图例外]")
            for i, sn in enumerate(strokes, 1):
                if i not in per:
                    continue
                tech, ok, df = per[i]
                labels[(vid, sn)] = (tech, ok, df)
                print(f"    第{i}张(拍号{sn})  {tech}  {ok or '—'}"
                      + (f"  缺陷={df}" if df else ""))
        elif vid in UNIFORM:
            tech, ok, df = UNIFORM[vid]
            for sn in strokes:
                labels[(vid, sn)] = (tech, ok, df)
            print(f"{vid}  共{len(strokes)}张  [整段统一]  {tech}  {ok or '—'}"
                  + (f"  缺陷={df}" if df else ""))
        else:
            unknown.append(folder)

    if unknown:
        print("\n⚠️ 没能解读的文件夹(需要补进解读表):")
        for f in unknown:
            print("   ", f)

    # ---- 写回 -------------------------------------------------------------
    n_fill = n_keep = 0
    for r in rows:
        key = (r["视频文件名"].strip(), r["拍号"].strip())
        lab = labels.get(key)
        if not lab:
            continue
        if any((r.get(c) or "").strip() for c in FILL_COLS[:2]):
            n_keep += 1
            continue
        tech, ok, df = lab
        if tech == JUNK:
            # 非有效挥拍:按既有约定 动作类型="-",规范性留空
            r["动作类型"] = "-"
            r["身体动作是否规范"] = ""
            r["备注"] = f"{PROVENANCE};无意义(非有效挥拍,挥拍检测误检)"
        else:
            r["动作类型"] = TECH_ALIAS.get(tech, tech)
            r["身体动作是否规范"] = ok
            r["主要姿态缺陷"] = DEFECT_ALIAS.get(df, df)
            note = [PROVENANCE]
            if tech in TECH_ALIAS:
                note.append(f"原写法「{tech}」")
            if df and df in DEFECT_ALIAS:
                note.append(f"原写法「{df}」")
            r["备注"] = ";".join(note)
        n_fill += 1

    cnt_ok = collections.Counter(r["身体动作是否规范"] for r in rows
                                 if r["身体动作是否规范"].strip())
    n_junk = sum(1 for r in rows if "无意义" in (r.get("备注") or ""))
    n_blank = sum(1 for r in rows if not r["身体动作是否规范"].strip()
                  and "无意义" not in (r.get("备注") or ""))

    print("\n" + "=" * 78)
    print("填表结果")
    print("=" * 78)
    print(f"新填 {n_fill} 行" + (f",保留原有 {n_keep} 行" if n_keep else ""))
    print(f"身体动作是否规范: {dict(cnt_ok)}")
    print(f"标为『无意义』(非有效挥拍): {n_junk} 行")
    print(f"仍为空白: {n_blank} 行")

    print("\n【需要你确认的三处】")
    print("  1. `9C0503` 原文件名写的是「反手扣杀」,你标的是「反手攻球」——"
          "以你的标注为准,对吗?")
    print("  2. `ball_trajectory__back__001` 在旧打分表里被整段标为「反手推挡」"
          "(32拍),\n     本批你逐拍标出其中 7 拍是「正手攻球」。"
          "逐拍比整段精细,已按本批为准。")
    print("  3. 「正手平击发球」→ 分类表里叫「平击发球」;"
          "「重心太高」→ 词表里叫「重心过高(不屈膝)」。\n"
          "     已按此对应,原写法记在备注里。")

    print("\n【本批最有价值的一条】")
    print(f"  `lessons__026_601dc2` 是本批**唯一**标了「不规范」的视频"
          "(7拍,缺陷=重心过高)。")
    print("  规范性负样本一直是最缺的,这 7 拍很珍贵。")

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
        print("\n⚠️ 标注表.csv 被占用(还在 Excel/WPS 里开着?),改写到 " +
              os.path.basename(out))
    with f:
        cols = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\n已写入: {out}")


if __name__ == "__main__":
    main()
