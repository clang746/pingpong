#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把"重名撞车挂错视频"的标注挂回正确的视频,并补回当年被它们顶掉的那几条。

## 这修的是什么

2026-08-31 迁移时,`标注批次\\标注表.csv` 里属于 **forehand_drive** 那批的
标注,按**文件名**挂到了 backhand_push_block 那段同名视频上(同名不同片,
见 `analysis/video_identity.py`)。后果有两层:

  一、10 条标注挂在了**另一段视频**上 —— 模型拿它当真值,配的是别人的骨架;
  二、更隐蔽的一层:那次迁移用 `add_labels_batch`,同一拍 0.25s 内已有标注就
     **跳过**而不是替换。于是这些串片标注**顶掉了本该在那几拍上的正确标注**
     —— 打分表里 9 条"反手推挡"压根没进库,而且没有任何记录。

所以只"挪走"不够:挪走之后那几拍会从"错标注"变成"空白",
必须把被顶掉的那几条按打分表补回来。

## 怎么改(三条都不许省)

- **新增行**挂到正确的视频、正确的时刻(用抽样台账里那一拍的精确秒,
  不是库里那个按分:秒取整的错时刻)。
- **旧行软删**,`superseded_by` 指向新行,删除原因写清为什么。
  **不改写旧行的内容** —— 库里的触发器也不允许(db._GUARDS)。
- **被顶掉的按打分表补回**,备注里写明它当年是被哪条顶掉的。

改完把 `platform\\训练排除名单.csv` 里对应的行删掉,它们就正常进训练了。

## 用法

    python backend/fix_crosslinked_labels.py            # 只看不改
    python backend/fix_crosslinked_labels.py --apply    # 真改(先备份)
"""
import argparse
import collections
import csv
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

import db as D  # noqa: E402
import paths as P  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

EXCLUDE_FILE = P.under("platform", "训练排除名单.csv")


def read_any(p):
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            with io.open(p, encoding=enc) as f:
                return list(csv.DictReader(f))
        except (UnicodeDecodeError, LookupError, OSError):
            continue
    return []


def stem(n):
    return re.sub(r"_[0-9a-f]{6}$", "", os.path.splitext(n or "")[0])


def ledger():
    """抽样台账 → {(视频, 拍号): (子集, 精确秒)}。台账记的秒才是真时刻。"""
    out = {}
    for r in read_any(os.path.join(P.LABEL_BATCH, "_取样台账.csv")):
        v = (r.get("视频文件名") or "").strip()
        s = (r.get("子集") or "").strip()
        no = (r.get("拍号") or "").strip().lstrip("0")
        try:
            t = float(r.get("时间点秒"))
        except (TypeError, ValueError):
            continue
        if v and s and no:
            out[(v, no)] = (s, t)
    return out


def scoring_rows():
    """打分表 → {(所属子集, 视频): [(秒, 技术, 备注)]}。"""
    from technique_taxonomy import CN2SLUG
    out = collections.defaultdict(list)
    for r in read_any(os.path.join(P.SCORING, "打分表.csv")):
        cn = (r.get("动作类型") or "").strip()
        v = (r.get("视频文件名") or "").strip()
        sub = (r.get("所属子集") or "").strip()
        m = re.match(r"(\d+):(\d+)", (r.get("时间点(分:秒)") or "").strip())
        if not (cn in CN2SLUG and v and sub and m):
            continue
        out[(sub, v)].append((float(int(m.group(1)) * 60 + int(m.group(2))),
                              cn, (r.get("备注") or "").strip()))
    return out


def _sheet_for(sheet, sub, name):
    """打分表里这段视频的行。名字同样按主名比(库里带 .mp4,表里带哈希后缀)。"""
    for (s2, v2), rows in sheet.items():
        if s2 == sub and stem(v2) == stem(name):
            return rows
    return []


def fd_video_id(con, name):
    """forehand_drive 那份同名视频在库里的 id。

    **按主名比,不按整串**:库里这段可能叫 `ball_trajectory__side__003.mp4`
    (上传时的原名),分析目录那份叫 `ball_trajectory__side__003_101b05`
    (带安全名哈希)—— 去掉扩展名和 6 位哈希后缀才对得上。
    认的是 `work_dir` 在哪个子集下,不是名字本身。
    """
    for r in con.execute("SELECT id, orig_name FROM videos WHERE work_dir LIKE ?",
                         ("%%%sforehand_drive%%" % os.sep,)):
        if stem(r["orig_name"]) == stem(name):
            return r["id"]
    return None


def plan(con):
    """→ ([要挪的], [要补回的], [挪不了的])"""
    led = ledger()
    sheet = scoring_rows()
    moves, restores, stuck = [], [], []
    for row in read_any(EXCLUDE_FILE):
        try:
            lid = int(str(row.get("标注id")).strip())
        except (TypeError, ValueError):
            continue
        old = con.execute(
            "SELECT l.*, v.orig_name, v.id vid FROM labels l"
            " JOIN videos v ON v.id=l.video_id WHERE l.id=?", (lid,)).fetchone()
        if not old:
            stuck.append((lid, "库里找不到这条标注"))
            continue
        if old["deleted_at"]:
            stuck.append((lid, "这条已经被删过了,不再动"))
            continue
        # 台账里那一拍的真实子集和精确秒
        m = re.search(r"拍(\d+)\(台账 ([\d.]+)s\)属 (\S+?);", row.get("依据") or "")
        if not m:
            stuck.append((lid, "排除名单里的依据看不懂,不猜"))
            continue
        no, t_true, sub = m.group(1), float(m.group(2)), m.group(3)
        name = old["orig_name"]
        target = fd_video_id(con, name) if sub == "forehand_drive" else None
        if not target:
            stuck.append((lid, "%s 那段 %s 还没进库,这条先留在排除名单里"
                          % (sub, name)))
            continue
        moves.append({"lid": lid, "from_vid": old["vid"], "to_vid": target,
                      "name": name, "old_t": old["t_sec"], "new_t": t_true,
                      "tech": old["technique"], "拍号": no})
        # 当年被它顶掉的那条(打分表里同一段视频、同一秒的)
        for sec, cn, note in _sheet_for(sheet, "backhand_push_block", name):
            if abs(sec - old["t_sec"]) <= D.DUP_TOL:
                restores.append({"vid": old["vid"], "name": name, "sec": sec,
                                 "tech": cn, "note": note, "被顶掉于": lid})
    return moves, restores, stuck


def main():
    ap = argparse.ArgumentParser(description="把串片的标注挂回正确的视频")
    ap.add_argument("--apply", action="store_true", help="真改(默认只看)")
    a = ap.parse_args()
    con = D.init()
    moves, restores, stuck = plan(con)

    print("=" * 72)
    print("要挪的 %d 条(挂到正确的视频和正确的时刻):" % len(moves))
    for m in moves:
        print("   标注#%-4s %s" % (m["lid"], m["name"]))
        print("       视频 #%s %.2fs  ->  视频 #%s %.2fs   (%s,台账拍%s)"
              % (m["from_vid"], m["old_t"], m["to_vid"], m["new_t"],
                 m["tech"], m["拍号"]))
    print("\n要补回的 %d 条(当年被串片标注顶掉、压根没进库的):" % len(restores))
    for r in restores:
        print("   视频 #%-3s %.2fs %-8s  (打分表:%s)"
              % (r["vid"], r["sec"], r["tech"], (r["note"] or "")[:28]))
    if stuck:
        print("\n这次动不了的 %d 条:" % len(stuck))
        for lid, why in stuck:
            print("   标注#%-4s %s" % (lid, why))

    if not a.apply:
        print("\n(只看不改。加 --apply 才写库)")
        return 0

    D.backup("把串片标注挂回正确视频前")
    n_new = n_old = n_res = 0
    with con:
        for m in moves:
            cur = con.execute(
                "INSERT INTO labels(video_id,t_sec,technique,note,created_at)"
                " VALUES(?,?,?,?,?)",
                (m["to_vid"], round(m["new_t"], 2), m["tech"],
                 "重名撞车修正:原挂在视频#%d 的 %.2fs,按抽样台账(拍%s)"
                 "挂到这段的 %.2fs" % (m["from_vid"], m["old_t"], m["拍号"],
                                       m["new_t"]), D.now()))
            new_id = cur.lastrowid
            con.execute(
                "INSERT INTO label_provenance(label_id, kind, src_file,"
                " src_note, at) VALUES(?,?,?,?,datetime('now'))"
                " ON CONFLICT(label_id) DO UPDATE SET kind=excluded.kind",
                (new_id, D.PROV_WHOLE, "标注表.csv", "重名撞车修正"))
            con.execute(
                "UPDATE labels SET deleted_at=?, superseded_by=?,"
                " deleted_reason=? WHERE id=?",
                (D.now(), new_id,
                 "重名撞车:实为另一段同名视频的标注,已挂到 #%d 的 %.2fs"
                 % (m["to_vid"], m["new_t"]), m["lid"]))
            n_new += 1
            n_old += 1
        for r in restores:
            cur = con.execute(
                "INSERT INTO labels(video_id,t_sec,technique,note,created_at)"
                " VALUES(?,?,?,?,?)",
                (r["vid"], round(r["sec"], 2), r["tech"],
                 "重名撞车修正:当年迁移时被串片标注(#%d)顶掉,按打分表补回"
                 % r["被顶掉于"], D.now()))
            con.execute(
                "INSERT INTO label_provenance(label_id, kind, src_file,"
                " src_note, at) VALUES(?,?,?,?,datetime('now'))"
                " ON CONFLICT(label_id) DO UPDATE SET kind=excluded.kind",
                (cur.lastrowid, D.PROV_WHOLE, "打分表.csv", "被顶掉后补回"))
            n_res += 1
    print("\n挪了 %d 条(旧行软删并注明被谁取代),补回 %d 条。" % (n_new, n_res))

    # 排除名单里对应的行删掉 —— 它们已经挂对了,该正常进训练
    rows = read_any(EXCLUDE_FILE)
    done = {m["lid"] for m in moves}
    left = [r for r in rows
            if str(r.get("标注id")).strip().isdigit()
            and int(str(r.get("标注id")).strip()) not in done]
    if rows:
        with io.open(EXCLUDE_FILE, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(left)
        print("排除名单:%d 条 -> %d 条(挂对了的已移出)" % (len(rows), len(left)))
    print("\n下一步必须跑: python backend/label_guard.py <刚才那份备份>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
