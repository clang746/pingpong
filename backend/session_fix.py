#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""事后改视频的**拍摄场次**:并进同一场次,或拆出去。标注一条都不动。

## 为什么需要

"场次"决定模型评估是真是假:同一次拍摄的十段算**一个**场次,十次才是十个。
上传时会自动归(按上传者 + 文件里的拍摄日期,见 server._batch_session),
但两种情况必须能人工纠:

  - 读不到拍摄日期,当时按"这一次上传"归成了 `<用户>-待定-xxxx`;
  - 归错了:一次上传里混了两次拍摄的素材,或同一次拍摄分了两次传。

## 只改归属,不碰标注

这个脚本只写 `videos.session_key`。**一条标注都不会动** ——
库里的触发器也不允许(见 db._GUARDS);改完跑一次 `label_guard.py` 能自证。

## 用法

    python backend/session_fix.py list                     # 现在有哪些场次
    python backend/session_fix.py list --待定               # 只看待定的
    python backend/session_fix.py merge 12 15 18 --into 我-20260920
    python backend/session_fix.py merge --from 我-待定-ab12 --into 我-20260920
    python backend/session_fix.py split 15 18 --to 我-20260921
    加 --apply 才真写;不加只看。
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

import db as D  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def sessions(con):
    """每个场次:几段视频、几条生效标注、归并后算几个"独立来源"。"""
    rows = con.execute(
        "SELECT COALESCE(v.session_key,'(空)') s, COUNT(DISTINCT v.id) nv,"
        " COUNT(l.id) nl FROM videos v"
        " LEFT JOIN labels l ON l.video_id=v.id AND l.deleted_at IS NULL"
        " GROUP BY s ORDER BY nv DESC").fetchall()
    return [dict(r) for r in rows]


def show(con, only_pending=False):
    rows = sessions(con)
    print("%-34s %6s %8s" % ("场次", "视频数", "标注数"))
    for r in rows:
        if only_pending and "待定" not in r["s"]:
            continue
        mark = "  ← 待定,建议确认后改名" if "待定" in r["s"] else ""
        print("%-34s %6d %8d%s" % (r["s"][:34], r["nv"], r["nl"], mark))
    print("\n合计 %d 个场次;按「同源视频的多机位裁剪算一个」归并后 %d 个"
          % (len(rows), len({D.session_group(r["s"]) for r in rows})))
    return 0


def _videos(con, ids=None, from_sess=None):
    if ids:
        qs = ",".join("?" * len(ids))
        return con.execute("SELECT * FROM videos WHERE id IN (%s)" % qs,
                           [int(x) for x in ids]).fetchall()
    return con.execute("SELECT * FROM videos WHERE session_key=?",
                       (from_sess,)).fetchall()


def move(con, rows, target, apply_it):
    """把这些视频的场次改成 target。→ 改了几段"""
    if not rows:
        print("没有符合条件的视频。")
        return 0
    print("要改的 %d 段:" % len(rows))
    for v in rows:
        n = con.execute("SELECT COUNT(*) c FROM labels WHERE video_id=?"
                        " AND deleted_at IS NULL", (v["id"],)).fetchone()["c"]
        print("   #%-4s %-42s %s -> %s   (这段有 %d 条标注,不动)"
              % (v["id"], (v["orig_name"] or "")[:42],
                 v["session_key"] or "(空)", target, n))
    if not apply_it:
        print("\n(只看不改。加 --apply 才写库)")
        return 0
    D.backup("改视频场次前")
    with con:
        for v in rows:
            con.execute("UPDATE videos SET session_key=? WHERE id=?",
                        (target, v["id"]))
    print("\n已改 %d 段。**标注一条没动** —— 跑一次自证:" % len(rows))
    print("   python backend/label_guard.py <刚才那份备份>")
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description="事后改视频的拍摄场次")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("list", help="看现在有哪些场次")
    p1.add_argument("--待定", action="store_true", dest="pending",
                    help="只看待定的")
    p2 = sub.add_parser("merge", help="并进同一个场次")
    p2.add_argument("ids", nargs="*", help="视频 id")
    p2.add_argument("--from", dest="from_sess", help="整个场次一起并过去")
    p2.add_argument("--into", required=True, help="并到这个场次名")
    p2.add_argument("--apply", action="store_true")
    p3 = sub.add_parser("split", help="拆到另一个场次")
    p3.add_argument("ids", nargs="+", help="视频 id")
    p3.add_argument("--to", required=True, help="拆到这个场次名")
    p3.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    con = D.init()
    if a.cmd == "list":
        return show(con, a.pending)
    if a.cmd == "merge":
        if not a.ids and not a.from_sess:
            print("要么给视频 id,要么给 --from <场次>。")
            return 1
        rows = _videos(con, a.ids, a.from_sess)
        return 0 if move(con, rows, a.into, a.apply) >= 0 else 1
    rows = _videos(con, a.ids)
    return 0 if move(con, rows, a.to, a.apply) >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
