#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把已有素材与标注迁进平台数据库。

不迁的话平台就是个空壳:110 段已分析视频、571 条人工标注全都搁浅在 CSV 里,
新模型训不到它们,标注台也看不见它们。

迁移策略(重要):
    **分析结果留在原地不搬动**(几十 GB),数据库只记 work_dir 指过去。
    视频文件同理,stored_path 指向 dataset 里的硬链接。

    只迁"可用"的:
      - 去重后的代表(重复副本不迁,否则同一段素材在库里出现两次)
      - 不在 excluded_videos 名单里的(移动机位等素材层面不可用的)

    每段视频都写上 **session_key(拍摄场次)** —— 这是本项目所有失败实验的根因,
    数据库从第一天起就要能回答"这个技术来自几个不同场次"。

用法:
    python backend/migrate_existing.py --dry-run
    python backend/migrate_existing.py
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D

from paths import DATA_ROOT as _DATA_ROOT
RA = os.path.join(_DATA_ROOT, "reference_analysis")
SOURCE_ONLY = {"wang_all", "students", "lessons", "matches"}


def session_of(name):
    """视频名 → 拍摄场次。同机位同场地同一批拍的算一个场次。"""
    n = str(name)
    if "__" in n:
        return "__".join(n.split("__")[:2])
    return "wang_demo"      # 参考库里按技术归类的王老师示范,同一批录的


def collect_videos():
    """→ [(视频名, 分析目录, 源视频路径)],已去重、已排除不可用素材。"""
    import make_scoring_package as msp
    from video_dedup import is_canonical
    from excluded_videos import is_excluded
    out, seen = [], set()
    for sub in sorted(os.listdir(RA)):
        d = os.path.join(RA, sub)
        if not os.path.isdir(d):
            continue
        for vd in sorted(glob.glob(os.path.join(d, "*"))):
            if not os.path.isdir(vd):
                continue
            name = os.path.basename(vd)
            if name in seen or not is_canonical(name) or is_excluded(name):
                continue
            if not glob.glob(os.path.join(vd, "*_angles.csv")):
                continue
            src = msp.resolve_source(sub, name)
            if not src:
                continue
            seen.add(name)
            out.append((name, vd, msp.ascii_video(src, name)))
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="迁移已有素材与标注进平台")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    con = D.init()
    vids = collect_videos()
    print("=" * 72)
    print("迁移已有素材与标注 → 平台数据库")
    print("=" * 72)
    print(f"可迁视频 {len(vids)} 段(已去重、已排除移动机位等不可用素材)")

    sess = {}
    for name, _vd, _src in vids:
        sess.setdefault(session_of(name), []).append(name)
    print(f"涉及拍摄场次 {len(sess)} 个:")
    for k, v in sorted(sess.items(), key=lambda kv: -len(kv[1])):
        print(f"    {k:<34}{len(v)} 段")

    # ---- 标注 ----
    from test_path_features import user_labels
    ul = user_labels()
    n_lab = sum(len(v) for v in ul.values())
    print(f"\n可迁标注 {n_lab} 条,涉及 {len(ul)} 段视频")

    if args.dry_run:
        print("\n(--dry-run,未写库)")
        return

    name2id = {}
    n_new = n_dup = 0
    for name, vd, src in vids:
        row, is_new = D.add_video(
            con, name, src, uploader_id=None,
            session_key=session_of(name), view_hint=None,
            meta={})
        name2id[name] = row["id"]
        if is_new:
            n_new += 1
            D.set_work_dir(con, row["id"], vd)
            D.set_status(con, row["id"], "processed")
            D.add_check(con, row["id"], "历史素材", True,
                        "迁移自 reference_analysis,已通过既有的去重与排除检查")
        else:
            n_dup += 1
    print(f"\n视频:新增 {n_new} 段,已存在跳过 {n_dup} 段")

    # 标注:按"视频名+时刻"去重,重复迁移不会翻倍
    n_l = n_skip = 0
    for name, per_t in ul.items():
        vid = name2id.get(name)
        if vid is None:
            n_skip += len(per_t)
            continue
        exist = {round(r["t_sec"], 2) for r in D.labels_of(con, vid)}
        for t, slug in per_t.items():
            if round(float(t), 2) in exist:
                continue
            D.add_label(con, vid, float(t), labeler_id=None,
                        technique=_cn(slug), quality=None, defect=None,
                        nonpose=None, note="迁移自历史标注")
            n_l += 1
    print(f"标注:新增 {n_l} 条,跳过 {n_skip} 条(对应视频未迁入)")

    print("\n" + "-" * 72)
    print("迁移后的技术覆盖(条数 / 累计分钟 —— 门槛看 db.TARGET_MINUTES):")
    for r in D.coverage(con):
        flag = "" if r["minutes"] >= D.TARGET_MINUTES else "   <= 素材不到 %d 分钟" % D.TARGET_MINUTES
        print(f"  {r['tech']:<14}{r['n']:>5} 条 / {r['minutes']:.1f} 分钟{flag}")


def _cn(slug):
    from technique_taxonomy import SLUG2CN
    return SLUG2CN.get(slug, slug)


if __name__ == "__main__":
    main()
