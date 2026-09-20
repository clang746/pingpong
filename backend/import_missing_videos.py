#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把当年被"重复判定"挡在库外的视频和它们的标注补进平台库。

## 为什么有这个脚本

2026-08-31 的 `migrate_existing.py` 用 `video_dedup.is_canonical()` 过滤,
判成"副本"的一律不迁。2026-09-20 拿身份旁证核对那批判定:**9 组断言里
2 组被指纹证伪、7 组判不了、0 组证实**(见 `analysis/video_dedup.py` 文件头)。

后果是 8 段视频整段没进库,连带 **134 条标注**从此不在任何训练里 ——
而训练现在只认库,这些标注就等于消失了。用户 2026-09-20 定:**导进库**。

## 这个脚本怎么做

- 只补**库里还没有的**:按内容指纹和视频名两头比对,已有的一律不动。
- 源文件还在盘上的,身份就是真指纹(大小 + 前 8MB md5,和库里一个口径);
  源文件已经没了的,记 `无源文件:<角度表md5>` —— **老实标明这不是文件指纹**,
  将来同一段视频真被上传时会是另一行,到时候按 work_dir 人工合并。
- 标注按 (视频, 时刻) 去重;同一拍上两个技术时按**逐拍优先于整段**
  (用户 2026-09-20 定的铁律 9),并把每一次取舍打印出来 ——
  当年那次迁移正是在这里"先到先得"又不留痕,把对的标注顶掉了。
- 每条标注写出处旁表(`label_provenance`),和库里其余标注同一套口径。

## 用法

    python backend/import_missing_videos.py                # 只看不改
    PINGPONG_DB=<副本> python backend/import_missing_videos.py --apply   # 先在副本上验
    python backend/import_missing_videos.py --apply        # 再上真库(会先备份)
"""
import argparse
import collections
import csv
import glob
import hashlib
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

import db as D  # noqa: E402
import paths as P  # noqa: E402
import video_identity as VI  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RA = P.REFERENCE_ANALYSIS
DS = P.DATASET


def stem(name):
    return re.sub(r"_[0-9a-f]{6}$", "", os.path.splitext(name or "")[0])


def session_of(name):
    """视频名 → 拍摄场次(与 migrate_existing 同一套,别各写一遍)。"""
    n = str(name)
    return "__".join(n.split("__")[:2]) if "__" in n else "wang_demo"


def read_any(p):
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            with io.open(p, encoding=enc) as f:
                return list(csv.DictReader(f))
        except (UnicodeDecodeError, LookupError, OSError):
            continue
    return []


def parse_sec(r):
    s = r.get("时间点秒")
    try:
        if s not in (None, ""):
            return float(s)
    except ValueError:
        pass
    m = re.match(r"(\d+):(\d+)", str(r.get("时间点(分:秒)", "")).strip())
    if m:
        return float(int(m.group(1)) * 60 + int(m.group(2)))
    return None


def identity(vd, sub, name):
    """这段视频的身份 → (content_hash, 源文件路径或None, 怎么来的)。"""
    src, how = VI.resolve_source(DS, sub, stem(name) + ".mp4", name)
    if src and how == VI.BY_PATH:
        st = os.stat(src)
        return "%d-%s" % (st.st_size, VI.head_md5(src)), src, "源文件指纹"
    ac = sorted(glob.glob(os.path.join(glob.escape(vd), "*_angles.csv")))
    h = hashlib.md5(open(ac[0], "rb").read()).hexdigest() if ac else ""
    return "无源文件:%s" % h, (src if src else None), (
        "源文件按名字兜底找到,不当身份用;改记角度表哈希" if src
        else "源文件已不在盘上;记角度表哈希")


def csv_labels(names):
    """四张表里这些视频的标注 → {(子集, 视频名): [(秒, 技术, 出处, 源表)]}。

    **键必须带子集。** 同名不同片在这个项目里是实打实发生过的:只按名字取,
    同一批标注会同时挂到两段不同的视频上(这个脚本第一版就是这么错的,
    8 段/134 条变成了 15 段/220 条)。子集的来源和 `retrain_with_labels`
    一套口径:打分表读"所属子集"列,标注表查抽样台账,队列表用它自己的子集。
    """
    import retrain_with_labels as RL
    from technique_taxonomy import CN2SLUG
    ledger = RL._ledger()
    srcs = [("打分表.csv", os.path.join(P.SCORING, "打分表.csv"), None),
            ("标注表.csv", os.path.join(P.LABEL_BATCH, "标注表.csv"), None),
            ("matches/_label_queue.csv",
             os.path.join(RA, "matches", "_label_queue.csv"), "matches"),
            ("students/_label_queue.csv",
             os.path.join(RA, "students", "_label_queue.csv"), "students")]
    out = collections.defaultdict(list)
    nosub = collections.Counter()
    for sname, path, sub in srcs:
        for r in read_any(path):
            v = (r.get("视频文件名") or "").strip()
            if v not in names:
                continue
            cn = (r.get("动作类型") or "").strip()
            if cn not in CN2SLUG:
                continue
            sec = parse_sec(r)
            if sec is None:
                continue
            s2, why = RL._subset_for(r, sub, ledger)
            if not s2:
                nosub[why] += 1          # 查不到子集就不猜,跳过并报
                continue
            note = (r.get("备注") or "")
            kind = D.PROV_WHOLE if "文件夹名" in note else D.PROV_PER_STROKE
            out[(s2, v)].append((sec, cn, kind, sname))
    for why, n in nosub.most_common():
        print("  [跳过] %d 条标注查不到子集,不猜: %s" % (n, why))
    return out, RL


def pick(labels, tol):
    """同一拍上的多条标注,选一条 → [(秒, 技术, 出处, 源表, 被谁让位)]。

    规则是用户定的铁律 9:**逐拍优先于整段**;同档之间后读的表说了算。
    每一次取舍都返回出来,由调用方打印 —— 当年那次迁移在这里悄悄跳过,
    把打分表里对的标注顶掉了 9 条。
    """
    out = []
    for sec, cn, kind, src in sorted(labels, key=lambda x: x[0]):
        for i, (s2, cn2, kind2, src2, dropped) in enumerate(out):
            if abs(s2 - sec) <= tol:
                if kind2 == D.PROV_WHOLE and kind == D.PROV_PER_STROKE:
                    out[i] = (s2, cn, kind, src, dropped + [(cn2, kind2, src2)])
                else:
                    out[i] = (s2, cn2, kind2, src2, dropped + [(cn, kind, src)])
                break
        else:
            out.append((sec, cn, kind, src, []))
    return out


def candidates(con, only_sub=None, by_name=True):
    """该补哪些分析目录 → [(子集, 目录名, 目录路径)]。

    `by_name=True` 时,名字在库里出现过就跳过 —— 补第一批(2026-09-20 那 8 段)
    时是对的:那批要补的就是"库里完全没有这个名字"的。
    但 **forehand_drive 那批恰恰相反**:它们的名字在库里有,对应的却是
    bpb 那段**另一个内容**的视频(同名不同片)。所以那批要 `by_name=False`,
    只靠内容指纹和 work_dir 去重 —— 判重本来就该按内容,不该按名字。
    """
    from excluded_videos import is_excluded
    have_name = {stem(r["orig_name"]) for r in con.execute("SELECT orig_name FROM videos")}
    have_wd = {(r["work_dir"] or "").rstrip("\\/").lower()
               for r in con.execute("SELECT work_dir FROM videos")}
    out = []
    for sub in sorted(os.listdir(RA)):
        if only_sub and sub != only_sub:
            continue
        d = os.path.join(RA, sub)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            vd = os.path.join(d, name)
            if (not os.path.isdir(vd) or name.startswith("_")
                    or not glob.glob(os.path.join(glob.escape(vd), "*_angles.csv"))):
                continue
            if is_excluded(name):
                continue
            if by_name and stem(name) in have_name:
                continue
            if vd.rstrip("\\/").lower() in have_wd:
                continue
            out.append((sub, name, vd))
    return out


def main():
    ap = argparse.ArgumentParser(description="把漏在库外的视频和标注补进平台库")
    ap.add_argument("--apply", action="store_true", help="真写库(默认只看)")
    ap.add_argument("--tol", type=float, default=D.DUP_TOL,
                    help="同一拍的时间容差,默认跟库里去重同一个值")
    ap.add_argument("--subset", help="只看这一个子集(如 forehand_drive)")
    ap.add_argument("--even-without-labels", action="store_true",
                    dest="nolabel",
                    help="自己还没有标注的目录也导。**只在明确知道自己在导什么"
                         "时用** —— 默认只补'标注会丢'的那些")
    ap.add_argument("--by-content-only", action="store_true", dest="bycontent",
                    help="只按内容指纹和 work_dir 判重,不按名字。"
                         "同名不同片的那批(forehand_drive)必须加这个")
    ap.add_argument("--only-with-source", action="store_true", dest="withsrc",
                    help="只导**源文件还在盘上**的(身份是真指纹)。"
                         "源文件没了的逐条列出来,不猜不补")
    ap.add_argument("--videos-only", action="store_true", dest="vonly",
                    help="只导视频,不带标注。标注该怎么挂是另一件事"
                         "(比如重名撞车要留下'被谁取代'的痕迹),别在这儿顺手写")
    args = ap.parse_args()

    print("库: %s" % D.DB_PATH)
    con = D.init()
    cands = candidates(con, args.subset, by_name=not args.bycontent)
    if not cands:
        print("没有需要补的视频。")
        return
    names = {n for _s, n, _d in cands}
    labels, RL = csv_labels(names)

    plan, skipped = [], []
    for sub, name, vd in cands:
        mine = labels.get((sub, name), [])
        if not mine and not args.nolabel:
            # 这一份目录下没有属于它的标注。可能是同名的另一份(标注属于对面那份),
            # 也可能本来就没人标过 —— 两种都不在"把丢掉的标注补回来"这件事里,
            # 不顺手导进来(要不要导是另一个待定问题)。
            skipped.append((sub, name, "没有属于它的标注"))
            continue
        ch, src, how = identity(vd, sub, name)
        if args.withsrc and ch.startswith("无源文件:"):
            skipped.append((sub, name, "源文件不在盘上,这次不导"))
            continue
        chosen = [] if args.vonly else pick(mine, args.tol)
        plan.append((sub, name, vd, ch, src, how, chosen))
    print("\n该补的视频 %d 段(%s判重;%s):"
          % (len(plan),
             "按内容指纹" if args.bycontent else "按名字和内容",
             "自己没有标注的也导" if args.nolabel else "只导有标注会丢的"))
    for sub, name, vd, ch, src, how, chosen in plan:
        print("  %-42s 子集=%-20s 标注 %d 条" % (name, sub, len(chosen)))
        print("       身份: %s(%s)" % (ch[:46], how))
        n_same = 0
        for sec, cn, kind, src2, dropped in chosen:
            real = [x for x in dropped if x[0] != cn]
            n_same += len(dropped) - len(real)
            if real:
                print("       同一拍两个技术: %.2fs 取「%s」(%s,%s);让位: %s"
                      % (sec, cn, kind, src2,
                         "、".join("%s(%s,%s)" % x for x in real)))
        if n_same:
            print("       (表里有 %d 条完全一样的重复行,合成一条)" % n_same)
    n_lab = sum(len(x[6]) for x in plan)
    print("\n合计: 视频 %d 段,标注 %d 条" % (len(plan), n_lab))
    if skipped:
        print("\n这次不导的目录 %d 个:" % len(skipped))
        for sub, name, why in skipped:
            print("    %-44s %s" % ("%s/%s" % (sub, name), why))

    if not args.apply:
        print("\n(只看不改。加 --apply 才写库;上真库前先用库副本跑一遍)")
        return

    D.backup("补导漏在库外的视频前")
    n_v = n_l = 0
    for sub, name, vd, ch, src, how, chosen in plan:
        # 身份在 identity() 里已经定好了(有源文件就是真指纹,没有就是角度表哈希),
        # 直接传给 add_video —— 让它去哈希一个不存在的文件只会炸在半路上。
        row, is_new = D.add_video(con, name, src or vd, uploader_id=None,
                                  session_key=session_of(name), view_hint=None,
                                  meta={}, content_hash=ch)
        if not is_new:
            print("  [已存在] %s(身份撞上库里已有的一行 #%s,跳过)"
                  % (name, row["id"]))
            continue
        n_v += 1
        D.set_work_dir(con, row["id"], vd)
        D.set_status(con, row["id"], "processed")
        D.add_check(con, row["id"], "历史素材补导", True,
                    "2026-09-20 补导:当年被重复判定挡在库外,"
                    "该判定已被身份指纹证伪/判不了(见 video_dedup.py)")
        for sec, cn, kind, src2, dropped in chosen:
            lid, replaced = D.add_label_replacing(
                con, row["id"], float(sec), labeler_id=None, technique=cn,
                note="补导自 %s(2026-09-20)" % src2)
            with con:
                con.execute(
                    "INSERT INTO label_provenance(label_id, kind, src_file,"
                    " src_row, src_note, at) VALUES(?,?,?,?,?,datetime('now'))"
                    " ON CONFLICT(label_id) DO UPDATE SET kind=excluded.kind,"
                    " src_file=excluded.src_file, src_note=excluded.src_note",
                    (lid, kind, src2, None, "补导"))
            n_l += 1
    print("\n写入完成: 视频 %d 段,标注 %d 条" % (n_v, n_l))
    print("下一步必须跑: python backend/label_guard.py <改动前的备份文件>")


if __name__ == "__main__":
    main()
