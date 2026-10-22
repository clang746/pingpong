#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组员标注成果保护的自检。**改完平台(db.py / server.py / 标注台 / 任何写库的脚本)
之后跑一遍**,有 ✗ 就先别收工。

用户 2026-09-19 定的规矩(组员已经在真库上标注):
  1. 平台怎么优化,都不能删掉组员的成果、不能让标好的东西变成空白
  2. 重复标注以新的为准
  3. 按过「标完了」的视频永久记为标好,平台和标准怎么变都不回未标注列表

查五件事:
  1. 库里的保护规则(触发器)都在,而且**真的会拒绝** —— 在一个事务里
     试着硬删标注、改写标注、绕过记录改「标完了」,试完一律回滚,库不会变
  2. 和最近一份备份逐条比:备份里的每条标注现在都还在、内容没变;
     变成"已删"的逐条列出是谁删的、被哪条替换的 —— 消失必须有人为的解释
  3. 「标完了」的状态和记录表最后一笔对得上
  4. 同一拍没有两条同时生效的标注
  5. 最近一份备份是多久以前的

    python backend/label_guard.py              # 查真库,和最近一份备份比
    python backend/label_guard.py 备份文件      # 和指定的备份比(比如改动前那份)
    PINGPONG_DB=副本路径 python backend/label_guard.py
退出码:有 ✗ 为 1。
"""
import os
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import db as D

BAD, WARN, OK = "✗", "⚠", "✓"
CONTENT = ("video_id", "t_sec", "technique", "quality", "defect", "nonpose",
           "note", "labeler_id", "created_at",
           "track_id", "track_npz", "track_box")


def _raw(path, ro=False):
    """不走 D.connect:那个会自动把缺的规则装上,自检就看不出"原本缺了"。"""
    if ro:
        con = sqlite3.connect("file:%s?mode=ro" % path.replace("\\", "/"), uri=True)
    else:
        con = sqlite3.connect(path, timeout=30, isolation_level=None)
    con.row_factory = sqlite3.Row
    return con


def check_guards(con, say):
    have = {r["name"] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger'")}
    miss = sorted(set(D._GUARDS) - have)
    if miss:
        say(BAD, "库里缺保护规则:%s(下一次 D.connect 会自动补上)" % ",".join(miss))
    else:
        say(OK, "保护规则 %d 条都在" % len(D._GUARDS))
    # 真试一下。整个事务最后回滚,不管成没成功都不留痕迹。
    lab = con.execute("SELECT id, video_id FROM labels ORDER BY id LIMIT 1").fetchone()
    vid = con.execute("SELECT id FROM videos WHERE COALESCE(label_status,'')<>'done'"
                      " LIMIT 1").fetchone()
    lcols = [r["name"] for r in con.execute("PRAGMA table_info(labels)")]
    probes = []
    if lab:
        probes += [("硬删一条标注", "DELETE FROM labels WHERE id=%d" % lab["id"]),
                   ("改写一条标注的技术",
                    "UPDATE labels SET technique=COALESCE(technique,'')||'x'"
                    " WHERE id=%d" % lab["id"]),
                   ("删掉有标注的视频", "DELETE FROM videos WHERE id=%d" % lab["video_id"])]
        if "track_id" in lcols:
            probes.append(("改写一条标注记的是哪个人",
                           "UPDATE labels SET track_id=COALESCE(track_id,-1)+1"
                           " WHERE id=%d" % lab["id"]))
        else:
            say(WARN, "labels 还没加'标的是谁'这一列,跳过'改人'这条试探")
    if vid:
        probes.append(("不留记录直接把视频改成标完了",
                       "UPDATE videos SET label_status='done' WHERE id=%d" % vid["id"]))
    tabs = {r["name"] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if ("label_done_log" in tabs and
            con.execute("SELECT 1 FROM label_done_log LIMIT 1").fetchone()):
        probes.append(("删「标完了」记录", "DELETE FROM label_done_log"))
    for what, sql in probes:
        con.execute("BEGIN")
        try:
            con.execute(sql)
            say(BAD, "库**没有拒绝**:%s" % what)
        except sqlite3.DatabaseError as e:
            say(OK, "库拒绝了:%s(%s)" % (what, str(e)[:40]))
        finally:
            con.execute("ROLLBACK")


def check_vs_backup(con, say, users, base=None):
    d = D.BACKUP_DIR
    files = sorted((os.path.getmtime(os.path.join(d, f)), f)
                   for f in os.listdir(d) if f.endswith(".db")) if os.path.isdir(d) else []
    if not files:
        say(BAD, "没有任何备份(%s)" % d)
        return
    age = (time.time() - files[-1][0]) / 60
    say(OK if age < 60 else WARN, "最近一份备份 %s,%.0f 分钟前" % (files[-1][1], age))
    path = base or os.path.join(d, files[-1][1])
    if base:
        print("      对比基准:%s" % base)
    bk = _raw(path, ro=True)
    old = {r["id"]: r for r in bk.execute("SELECT * FROM labels")}
    now = {r["id"]: r for r in con.execute("SELECT * FROM labels")}
    gone = [i for i in old if i not in now]
    changed = [i for i in old if i in now and
               any(old[i][c] != now[i][c] for c in CONTENT
                   if c in old[i].keys() and c in now[i].keys())]
    if gone:
        say(BAD, "备份里有、现在库里**没了**的标注 %d 条(被硬删):%s" % (len(gone), gone[:20]))
    if changed:
        say(BAD, "内容**被改写**的标注 %d 条:%s" % (len(changed), changed[:20]))
    newly_del = [i for i in old if i in now and old[i]["deleted_at"] is None
                 and now[i]["deleted_at"] is not None]
    if not gone and not changed:
        say(OK, "备份里的 %d 条标注都还在,内容一条没变" % len(old))
    if newly_del:
        say(WARN, "备份之后变成已删的 %d 条(都在回收站,能恢复):" % len(newly_del))
        for i in newly_del[:30]:
            r = now[i]
            if "superseded_by" in r.keys() and r["superseded_by"]:
                why = "被 #%d 替换(以新为准)" % r["superseded_by"]
            elif "deleted_reason" in r.keys() and r["deleted_reason"]:
                why = "按决定清理:" + r["deleted_reason"]
            else:
                why = "%s 手动删的" % users.get(r["deleted_by"], "(没记人)")
            print("      #%d 视频%d %.2fs %s —— %s,%s"
                  % (i, r["video_id"], r["t_sec"], r["technique"] or "", why, r["deleted_at"]))
    n_old = sum(1 for r in old.values() if r["deleted_at"] is None)
    n_now = sum(1 for r in now.values() if r["deleted_at"] is None)
    print("      生效标注:备份时 %d 条,现在 %d 条" % (n_old, n_now))


def check_logs(con, say, base):
    """只增不删的记录表:备份里的每一行现在都还在、内容一样。
    (「标完了」、工作人员选人、上传者"这是我" —— 任务 6 起选人也留历史)"""
    d = D.BACKUP_DIR
    if not base:
        files = sorted((os.path.getmtime(os.path.join(d, f)), f)
                       for f in os.listdir(d) if f.endswith(".db")) if os.path.isdir(d) else []
        if not files:
            return
        base = os.path.join(d, files[-1][1])
    bk = _raw(base, ro=True)
    btabs = {r["name"] for r in bk.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    for tab, cn in (("label_done_log", "「标完了」记录"), ("subject_log", "工作人员选人记录"),
                    ("self_pick_log", "「这是我」记录")):
        if tab not in btabs:
            print("      %s:备份里还没有这张表(之后新建的),跳过" % cn)
            continue
        old = {r["id"]: tuple(r) for r in bk.execute("SELECT * FROM %s" % tab)}
        now = {r["id"]: tuple(r) for r in con.execute("SELECT * FROM %s" % tab)}
        lost = [i for i in old if i not in now or now[i] != old[i]]
        if lost:
            say(BAD, "%s 有 %d 行被删或被改:%s" % (cn, len(lost), lost[:20]))
        else:
            say(OK, "%s:备份里的 %d 行都在,现在 %d 行" % (cn, len(old), len(now)))


def check_done(con, say):
    tabs = {r["name"] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "label_done_log" not in tabs:
        say(BAD, "没有「标完了」记录表")
        return
    last = {r["video_id"]: r["action"] for r in con.execute(
        "SELECT video_id, action FROM label_done_log l WHERE id ="
        " (SELECT MAX(id) FROM label_done_log WHERE video_id=l.video_id)")}
    st = {r["id"]: r["label_status"] or "" for r in con.execute(
        "SELECT id, label_status FROM videos")}
    bad = [v for v, a in last.items() if (a == "done") != (st.get(v) == "done")]
    legacy = [v for v, s in st.items() if s == "done" and v not in last]
    if bad:
        say(BAD, "「标完了」状态和记录对不上的视频:%s" % bad)
    else:
        say(OK, "「标完了」记录 %d 段视频,状态都对得上" % len(last))
    if legacy:
        say(WARN, "有记录表之前就标完的视频(没有记录可查是谁点的):%s" % legacy)


def check_dups(con, say):
    rows = con.execute("SELECT id, video_id, t_sec FROM labels WHERE deleted_at IS NULL"
                       " ORDER BY video_id, t_sec").fetchall()
    dup = [(a["video_id"], a["id"], b["id"]) for a, b in zip(rows, rows[1:])
           if a["video_id"] == b["video_id"] and b["t_sec"] - a["t_sec"] < D.DUP_TOL]
    if dup:
        say(WARN, "同一拍有两条生效的标注 %d 对:%s(python backend/dedupe_labels.py 看)"
            % (len(dup), dup[:10]))
    else:
        say(OK, "同一拍没有两条生效的标注")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    n_bad = [0]

    def say(mark, msg):
        if mark == BAD:
            n_bad[0] += 1
        print("  %s %s" % (mark, msg))

    print("库:", D.DB_PATH)
    con = _raw(D.DB_PATH)
    users = {r["id"]: r["username"] for r in con.execute("SELECT id, username FROM users")}
    print("\n1. 保护规则");            check_guards(con, say)
    print("\n2. 和备份比")
    check_vs_backup(con, say, users, sys.argv[1] if len(sys.argv) > 1 else None)
    print("\n3. 「标完了」记录");      check_done(con, say)
    print("\n3.5 只增不删的记录表");   check_logs(con, say, sys.argv[1] if len(sys.argv) > 1 else None)
    print("\n4. 重复标注");            check_dups(con, say)
    print()
    print("有 %d 项 ✗,先别收工。" % n_bad[0] if n_bad[0] else "全部通过。")
    return 1 if n_bad[0] else 0


if __name__ == "__main__":
    sys.exit(main())
