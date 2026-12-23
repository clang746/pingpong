#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标注出处旁表 + 四张 CSV 与平台库的一对一核账(任务 11,2026-09-20)。

## 为什么要有

2026-08-31 迁移时,标注的**出处被抹平了**:打分表 489 行里 488 行的备注是
"文件夹名整段标注(未逐拍复核)"(用户 08-29 按文件夹名给整段视频铺的技术,
见 analysis/fill_sheet_from_folders.py),迁进库后统一变成"迁移自历史标注"。
库里从此分不出哪条是**整段铺的**、哪条是**逐拍看过的** —— 整段标注会被当成
逐拍标注喂给模型。整段确实会错:#6 整段是反手推挡,标注表逐拍把其中 7 拍
标成了正手攻球。

迁移还会**吞标注**:时间只精确到秒,同一秒里的两拍(#77 第 1 秒:拍001 平击发球
+ 拍002 正手攻球)被并成一条,库里只剩一条。

## 这个脚本做两件事

1. **回填出处**(--apply):每条标注记下来自哪张表的哪一行、是整段还是逐拍。
   写进 label_provenance 旁表,**不碰 labels 的行**(标注内容是冻住的)。
   平台上新标的由 db.py 在写入时自己记,这里只补历史的。
2. **一对一核账**(默认只看):四张 CSV 里每一行有技术的标注,在库里对应哪条;
   对不上的逐条说明怎么丢的,拍号能换算成精确时间的把时间算出来。

    python backend/label_provenance.py            # 只核账,不写库
    python backend/label_provenance.py --apply    # 顺便回填出处(先备份)
"""
import argparse
import glob
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import db as D


def sources():
    """四张 CSV(标注结果.csv 现在是空的,仍留着占位)。
    **顺序就是迁移时的读取顺序** —— 同一个(视频,秒)后读的盖掉先读的,
    库里留下的是最后那张表的技术。"""
    import retrain_with_labels as RL
    import test_path_features as TP
    return [("打分表.csv", RL.SCORING_SHEET, "关键帧#"),
            ("标注结果.csv", TP.LABEL_TOOL_CSV, None),
            ("标注表.csv", RL.BATCH_SHEET, "拍号"),
            ("matches/_label_queue.csv", os.path.join(RL.RA, "matches", "_label_queue.csv"), "关键帧#"),
            ("students/_label_queue.csv", os.path.join(RL.RA, "students", "_label_queue.csv"), "关键帧#")]


def csv_rows():
    """四张表逐行读出来。→ [dict(src, src_i, row, video, sec, stroke, cn, note, kind, skip)]

    skip 非空 = 迁移当时就不会收它(和 test_path_features.user_labels 同一套判断)。
    kind:备注里带"文件夹名"的是整段铺的,其余是逐拍看过的。
    """
    import retrain_with_labels as RL
    from technique_taxonomy import CN2SLUG, NOT_A_STROKE
    from excluded_videos import is_excluded
    # 同一个技术在各表里写法不一(正手拉球/正手弧圈、反手攻球/反手快攻),
    # 一律换成分类表里的代号再比,否则会把同一条判成"丢了"
    out = []
    for si, (name, path, stroke_col) in enumerate(sources()):
        for i, r in enumerate(RL.read_any(path), 1):
            cn = (r.get("动作类型") or "").strip()
            v = (r.get("视频文件名") or "").strip()
            note = (r.get("备注") or "").strip()
            sec = r.get("时间点秒")
            try:
                sec = float(sec) if sec not in (None, "") else None
            except ValueError:
                sec = None
            if sec is None:
                sec = RL.parse_sec(r.get("时间点(分:秒)", ""))
            skip = ""
            if not cn or cn == "-":
                skip = "没填技术"
            elif cn in NOT_A_STROKE:
                skip = "技术是'不算一拍'(%s)" % cn
            elif cn not in CN2SLUG:
                skip = "技术不在分类表(%s)" % cn
            elif is_excluded(v):
                skip = "视频在排除名单"
            elif sec is None:
                skip = "读不出时间"
            out.append(dict(src=name, src_i=si, row=i, video=v, sec=sec, cn=cn, note=note,
                            slug=CN2SLUG.get(cn),
                            stroke=(r.get(stroke_col) or "").strip() if stroke_col else "",
                            kind=(D.PROV_WHOLE if "文件夹名" in note else D.PROV_PER_STROKE),
                            skip=skip))
    return out


_TIMES = {}


def stroke_times(video):
    """这段视频检出的拍的时刻 —— 和当初生成打分表/队列时同一套(extract_strokes)。"""
    import retrain_with_labels as RL
    from stroke_features import extract_strokes
    if video not in _TIMES:
        _TIMES[video] = None
        for sub in sorted(os.listdir(RL.RA)):
            vd = os.path.join(RL.RA, sub, video)
            ac = glob.glob(os.path.join(glob.escape(vd), "*_angles.csv"))
            if not ac:
                continue
            bc = os.path.join(vd, video + "_ball.csv")
            try:
                _TIMES[video] = list(extract_strokes(ac[0], bc if os.path.exists(bc) else None)[1])
            except Exception:
                _TIMES[video] = None
            break
    return _TIMES[video]


_LEDGER = {}


def ledger_time(video, stroke):
    """标注表的拍号 → 精确秒。build_label_batch 当初把它写进了 _取样台账.csv。"""
    import paths as P
    if not _LEDGER:
        import retrain_with_labels as RL
        p = os.path.join(P.LABEL_BATCH, "_取样台账.csv")
        for r in RL.read_any(p):
            try:
                _LEDGER[((r.get("视频文件名") or "").strip(),
                         (r.get("拍号") or "").strip())] = float(r.get("时间点秒"))
            except (TypeError, ValueError):
                pass
    return _LEDGER.get((video, stroke))


def exact_time(r):
    """这一行的精确时刻(原表只精确到秒时,用拍号换算)。→ (秒 或 None, 怎么来的)"""
    if not r["stroke"]:
        return None, ""
    if r["src"] == "标注表.csv":
        t = ledger_time(r["video"], r["stroke"])
        if t is not None:
            return t, "拍号查 _取样台账.csv"
    ts = stroke_times(r["video"])
    try:
        k = int(r["stroke"]) - 1
    except ValueError:
        return None, ""
    if ts and 0 <= k < len(ts):
        t = float(ts[k])
        # **换算出来要和表里那一秒对得上**。实测有的视频对得上(差 0.6 秒),
        # 有的差好几秒(表是 08-29 生成的,之后检拍口径变过)—— 对不上就别报这个数
        if r["sec"] is not None and abs(t - r["sec"]) > 1.5:
            return None, "拍号换算出 %.2fs,和表里的 %.0fs 差 %.1fs,不可信" % (t, r["sec"], abs(t - r["sec"]))
        return t, "拍号 → 检出的第 %d 拍" % (k + 1)
    return None, ""


def slug_of(cn):
    """库里存的中文 → 分类表代号。两边都换成代号再比。"""
    from technique_taxonomy import CN2SLUG
    return CN2SLUG.get((cn or "").strip())


def video_map(con):
    """CSV 里的视频名 → 库里的视频行(名字就是分析目录名)。"""
    vids = con.execute("SELECT id, orig_name, work_dir FROM videos").fetchall()
    by_base = {os.path.basename(r["work_dir"] or ""): r for r in vids if r["work_dir"]}
    by_stem = {os.path.splitext(r["orig_name"] or "")[0]: r for r in vids}

    def of(name):
        if name in by_base:
            return by_base[name]
        if name in by_stem:
            return by_stem[name]
        for stem, r in by_stem.items():
            if stem and name.startswith(stem + "_"):
                return r
        return None
    return of


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true", help="回填出处旁表(先备份)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    con = D.connect()
    of = video_map(con)
    rows = csv_rows()
    for r in rows:
        v = of(r["video"])
        r["vid"] = v["id"] if v else None
        if not r["skip"] and r["vid"] is None:
            r["skip"] = "视频没迁进库"

    # 库里的标注,按 (视频, 秒) 归堆
    labels = con.execute(
        "SELECT id, video_id, t_sec, technique, labeler_id, COALESCE(source,'manual') src,"
        " deleted_at, created_at FROM labels ORDER BY id").fetchall()
    bykey = defaultdict(list)
    for l in labels:
        bykey[(l["video_id"], round(l["t_sec"], 2))].append(l)

    print("库:", D.DB_PATH)
    print("四张表共 %d 行;库里标注 %d 条(生效 %d)"
          % (len(rows), len(labels), sum(1 for l in labels if not l["deleted_at"])))

    # ---------------- 核账 ----------------
    matched, lost, skipped = [], [], []
    for r in rows:
        if r["skip"]:
            skipped.append(r)
            continue
        here = bykey.get((r["vid"], round(r["sec"], 2)), [])
        same = [l for l in here if slug_of(l["technique"]) == r["slug"]]
        if same:
            r["label_id"] = same[-1]["id"]
            r["deleted"] = bool(same[-1]["deleted_at"])
            matched.append(r)
        else:
            t, how = exact_time(r)
            r["exact"], r["how"] = t, how
            if here:
                keep = here[-1]
                r["why"] = ("同一时刻被并成一条,库里留的是「%s」(标注 #%d)"
                            % (keep["technique"], keep["id"]))
            else:
                r["why"] = "库里这个时刻没有任何标注(迁移后被硬删,或当时没迁进来)"
            lost.append(r)

    print("\n【核账】CSV 行 %d = 对上 %d + 丢失 %d + 该跳过 %d"
          % (len(rows), len(matched), len(lost), len(skipped)))
    print("  对上的里面,库里已软删的 %d 条(测试数据清理/以新为准替换等)"
          % sum(1 for r in matched if r["deleted"]))
    print("  该跳过的原因:", dict(Counter(r["skip"] for r in skipped).most_common()))
    print("\n【丢失清单】%d 条" % len(lost))
    for r in sorted(lost, key=lambda x: (x["video"], x["sec"])):
        ex = (("  精确时刻 %.2fs(%s)" % (r["exact"], r["how"])) if r.get("exact") is not None
              else ("  " + r["how"] if r.get("how") else ""))
        print("  %-34s %6.1fs %-8s %-10s 第%3d行  %s%s"
              % (r["video"][:34], r["sec"], r["cn"], r["src"][:10], r["row"], r["why"], ex))

    # 库里有、CSV 里没有的
    csvkeys = {(r["vid"], round(r["sec"], 2)) for r in rows if not r["skip"]}
    onlydb = [l for l in labels if (l["video_id"], round(l["t_sec"], 2)) not in csvkeys]
    print("\n【库里有、CSV 里没有的】%d 条(应该都是平台上标的)" % len(onlydb))
    print("  按来源:", dict(Counter(("平台批量" if l["src"] == "batch" else
                                   ("平台逐拍" if l["labeler_id"] else "迁移但源表里没有"))
                                  for l in onlydb).most_common()))
    mig = [x for x in onlydb if x["labeler_id"] is None]
    print("  其中迁移进来的 %d 条 —— 这些是同一秒里被别的行占了位、或源表里根本没有的" % len(mig))
    for l in mig[:10]:
        print("   ** 迁移标注却在源表里找不到:#%d 视频%d %.2fs %s"
              % (l["id"], l["video_id"], l["t_sec"], l["technique"]))

    # ---------------- 出处 ----------------
    prov, unresolved = {}, []
    for l in labels:
        if l["labeler_id"] is not None:
            prov[l["id"]] = (D.PROV_PLATFORM_BATCH if l["src"] == "batch" else D.PROV_PLATFORM,
                             None, None, None)
            continue
        cands = [r for r in rows if not r["skip"] and r["vid"] == l["video_id"]
                 and round(r["sec"], 2) == round(l["t_sec"], 2)]
        same = [r for r in cands if r["slug"] == slug_of(l["technique"])]
        pick = (same or cands)
        if not pick:
            # 四张源表里找不到、又不是平台上标的。2026-09-20 查到 4 条这样的
            # (#152,09-03 22:52 写入,每隔 1.5 秒一条,无备注无标注人)——
            # 出处照实写"来源不明",不猜
            unresolved.append(l)
            prov[l["id"]] = (D.PROV_UNKNOWN, None, None,
                             "四张源表里没有;写入于 %s,labeler 为空" % l["created_at"])
            continue
        pick = sorted(pick, key=lambda r: (r["src_i"], r["row"]))[-1]
        prov[l["id"]] = (pick["kind"], pick["src"], pick["row"], pick["note"] or None)
    live = {l["id"] for l in labels if not l["deleted_at"]}
    c_all = Counter(v[0] for v in prov.values())
    c_live = Counter(v[0] for k, v in prov.items() if k in live)
    print("\n【出处】覆盖 %d 条(生效的 %d 条);其中源表里查不到、记为「来源不明」的 %d 条"
          % (len(prov), sum(c_live.values()), len(unresolved)))
    for k in (D.PROV_WHOLE, D.PROV_PER_STROKE, D.PROV_PLATFORM, D.PROV_PLATFORM_BATCH,
              D.PROV_UNKNOWN):
        print("   %-6s 全部 %4d 条 | 生效 %4d 条" % (k, c_all.get(k, 0), c_live.get(k, 0)))
    for l in unresolved[:10]:
        print("   来源不明:#%d 视频%d %.2fs %s(写于 %s)" % (l["id"], l["video_id"], l["t_sec"], l["technique"], l["created_at"]))

    # ---------------- 同一时刻多技术 ----------------
    multi = defaultdict(list)
    for r in rows:
        if not r["skip"]:
            multi[(r["vid"], round(r["sec"], 2))].append(r)
    multi = {k: v for k, v in multi.items() if len({x["cn"] for x in v}) > 1}
    print("\n【同一时刻两种技术的 %d 处:库里留了哪条、合不合「逐拍优先于整段」】" % len(multi))
    bad = 0
    for k, v in sorted(multi.items()):
        keep = bykey.get(k, [])
        keep_cn = keep[-1]["technique"] if keep else "(库里没有)"
        kinds = {x["cn"]: (x["kind"], x["src"], x["row"]) for x in v}
        per = [cn for cn, (kd, _, _) in kinds.items() if kd == D.PROV_PER_STROKE]
        ok = (keep_cn in per) if per else True
        bad += 0 if ok else 1
        print("  视频#%-4s %6.1fs 留「%s」%s" % (k[0], k[1], keep_cn, "" if ok else "  ← 不合规则"))
        for cn, (kd, src, row) in kinds.items():
            print("      %-10s %-4s %s 第%d行" % (cn, kd, src, row))
    print("  合规则 %d 处,不合 %d 处" % (len(multi) - bad, bad))

    if not a.apply:
        print("\n(只核账,没写库。加 --apply 回填出处旁表)")
        return 0
    bk = D.backup("回填标注出处前")
    print("\n已备份:", bk)
    t = D.now()
    with con:
        for lid, (kind, src, row, note) in prov.items():
            con.execute(
                "INSERT INTO label_provenance(label_id, kind, src_file, src_row, src_note, at)"
                " VALUES(?,?,?,?,?,?) ON CONFLICT(label_id) DO UPDATE SET"
                " kind=excluded.kind, src_file=excluded.src_file, src_row=excluded.src_row,"
                " src_note=excluded.src_note, at=excluded.at",
                (lid, kind, src, row, note, t))
    n = con.execute("SELECT COUNT(*) FROM label_provenance").fetchone()[0]
    n_live = con.execute("SELECT COUNT(*) FROM label_provenance p JOIN labels l ON l.id=p.label_id"
                         " WHERE l.deleted_at IS NULL").fetchone()[0]
    n_all_live = con.execute("SELECT COUNT(*) FROM labels WHERE deleted_at IS NULL").fetchone()[0]
    print("出处旁表:%d 条(覆盖生效标注 %d/%d)" % (n, n_live, n_all_live))
    return 0


if __name__ == "__main__":
    sys.exit(main())
