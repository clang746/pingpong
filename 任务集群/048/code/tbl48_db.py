# -*- coding: utf-8 -*-
"""任务-048：球台边缘批量标注 —— 独立数据库（绝不碰平台 pingpong.db / labels 表）。

用户要求：「不要动【标注总表】，你另外搞一个储存组员标注球台边缘结果的数据库，
他那边标完我这里会在一个和其他数据互不干扰的地方自动储存」。

本模块单独一个 sqlite 文件：<PINGPONG_DATA>/_wb_048/edge_labels.db（测试用 EDGE48_DB 指到副本）
表：
  edge_line   帧级拖边结果（无标签线段；一次保存一行，页面按 frame_id 合并显示）
  edge_waste  帧级废帧标记（与拖边互斥）
  edge_grip   视频级 1号/2号 握法（横拍/直拍，人号=persons 下标+1）
  edge_done   视频级「标完了」进度（只增不删，参照平台 label_done_log 惯例）

## 11-14 负责人上线前核对时改的（组员成果保护，和平台 db._GUARDS 同一个规矩）

- **全部软删**：撤销、清空、改握法、标废帧，都是把旧行记上 deleted_at / deleted_by，再加新行，
  原来的 INSERT OR REPLACE（会把旧的废帧记录物理删掉）去掉了。
- **库里装规则**（`_GUARDS`）：任何表都不许硬删；已存的线段/握法/废帧内容不许改写（只许软删）；
  「标完了」只增不改。撞上了说明做法违反规矩，改做法，别拆规则。
- 握法原来有个 UNIQUE(video_id, person_no, deleted_at) 索引：同一秒里连点两次握法，
  两条软删记录的 deleted_at 一样 → 违反唯一约束 → 保存失败。改成普通索引。
- 撤销 / 清空真的落库（原来只是从屏幕上抹掉，刷新后错线又回来，还会参与推算球台）。
- 自动备份：每次写入后，距上一份超过 30 分钟就用 sqlite 在线备份一份到 _wb_048/backups/。
"""
import datetime
import glob
import json
import os
import sqlite3
import time
from paths import DATA_ROOT

OUT = os.path.join(os.environ.get("PINGPONG_DATA", DATA_ROOT), "_wb_048")
DB = os.environ.get("EDGE48_DB") or os.path.join(OUT, "edge_labels.db")
BACKUP_DIR = os.path.join(os.path.dirname(DB), "backups")
BACKUP_EVERY = 30 * 60
BACKUP_KEEP = 200

SCHEMA = """
CREATE TABLE IF NOT EXISTS edge_line (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  frame_id    TEXT NOT NULL,
  video_id    INTEGER NOT NULL,
  lines       TEXT NOT NULL,           -- JSON: [[[x1,y1],[x2,y2]], ...]
  by_user     INTEGER,
  by_name     TEXT,
  at          TEXT NOT NULL,
  deleted_at  TEXT,
  deleted_by  TEXT
);
CREATE INDEX IF NOT EXISTS idx_edge_line_frame ON edge_line(frame_id, deleted_at);

CREATE TABLE IF NOT EXISTS edge_waste (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  frame_id    TEXT NOT NULL,
  video_id    INTEGER NOT NULL,
  reason      TEXT,
  by_user     INTEGER,
  by_name     TEXT,
  at          TEXT NOT NULL,
  deleted_at  TEXT,
  deleted_by  TEXT
);
CREATE INDEX IF NOT EXISTS idx_edge_waste_frame ON edge_waste(frame_id, deleted_at);

CREATE TABLE IF NOT EXISTS edge_grip (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id    INTEGER NOT NULL,
  person_no   INTEGER NOT NULL,        -- 1号/2号 = persons 列表下标+1
  grip        TEXT NOT NULL,           -- 横拍 / 直拍 / 看不清
  by_user     INTEGER,
  by_name     TEXT,
  at          TEXT NOT NULL,
  deleted_at  TEXT,
  deleted_by  TEXT
);
CREATE INDEX IF NOT EXISTS idx_edge_grip2 ON edge_grip(video_id, person_no, deleted_at);

CREATE TABLE IF NOT EXISTS edge_done (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id    INTEGER NOT NULL,
  by_user     INTEGER,
  by_name     TEXT,
  at          TEXT NOT NULL,
  deleted_at  TEXT
);
"""

# 组员成果保护：库自己拒绝（和平台 db._GUARDS 同一个规矩）
_GUARDS = """
CREATE TRIGGER IF NOT EXISTS g48_line_nodel BEFORE DELETE ON edge_line
BEGIN SELECT RAISE(ABORT, '拖边记录不许硬删：用软删（deleted_at）'); END;
CREATE TRIGGER IF NOT EXISTS g48_line_noedit BEFORE UPDATE OF frame_id, video_id, lines, by_user, by_name, at ON edge_line
BEGIN SELECT RAISE(ABORT, '已存的拖边不许改写：要改就软删旧的、存一条新的'); END;
CREATE TRIGGER IF NOT EXISTS g48_line_undel BEFORE UPDATE OF deleted_at ON edge_line WHEN OLD.deleted_at IS NOT NULL
BEGIN SELECT RAISE(ABORT, '已软删的拖边记录不许再改'); END;
CREATE TRIGGER IF NOT EXISTS g48_waste_nodel BEFORE DELETE ON edge_waste
BEGIN SELECT RAISE(ABORT, '废帧记录不许硬删：用软删（deleted_at）'); END;
CREATE TRIGGER IF NOT EXISTS g48_waste_noedit BEFORE UPDATE OF frame_id, video_id, reason, by_user, by_name, at ON edge_waste
BEGIN SELECT RAISE(ABORT, '已存的废帧记录不许改写：软删旧的、存一条新的'); END;
CREATE TRIGGER IF NOT EXISTS g48_grip_nodel BEFORE DELETE ON edge_grip
BEGIN SELECT RAISE(ABORT, '握法记录不许硬删：用软删（deleted_at）'); END;
CREATE TRIGGER IF NOT EXISTS g48_grip_noedit BEFORE UPDATE OF video_id, person_no, grip, by_user, by_name, at ON edge_grip
BEGIN SELECT RAISE(ABORT, '已存的握法不许改写：软删旧的、存一条新的'); END;
CREATE TRIGGER IF NOT EXISTS g48_done_nodel BEFORE DELETE ON edge_done
BEGIN SELECT RAISE(ABORT, '「标完了」记录只增不删'); END;
CREATE TRIGGER IF NOT EXISTS g48_done_noedit BEFORE UPDATE ON edge_done
BEGIN SELECT RAISE(ABORT, '「标完了」记录只增不改'); END;
"""


def _migrate(c):
    """老版本库（11-13 那一版）升级：去掉会让同一秒连点失败的唯一约束、补 deleted_by 列。只加不删数据。"""
    sql = {r[0]: r[1] or "" for r in c.execute("SELECT name, sql FROM sqlite_master")}
    if "UNIQUE" in sql.get("edge_waste", "").upper():
        # 老表 frame_id UNIQUE（配 INSERT OR REPLACE 会物理删旧行）：整表照搬到新表，一行不丢
        c.executescript("""
        BEGIN;
        CREATE TABLE edge_waste_v2 (
          id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id TEXT NOT NULL, video_id INTEGER NOT NULL,
          reason TEXT, by_user INTEGER, by_name TEXT, at TEXT NOT NULL, deleted_at TEXT, deleted_by TEXT);
        INSERT INTO edge_waste_v2(id, frame_id, video_id, reason, by_user, by_name, at, deleted_at)
          SELECT id, frame_id, video_id, reason, by_user, by_name, at, deleted_at FROM edge_waste;
        DROP TABLE edge_waste;
        ALTER TABLE edge_waste_v2 RENAME TO edge_waste;
        COMMIT;
        """)
    if "idx_edge_grip" in sql:
        c.execute("DROP INDEX idx_edge_grip")
    for t in ("edge_line", "edge_waste", "edge_grip"):
        cols = [r[1] for r in c.execute("PRAGMA table_info(%s)" % t)]
        if cols and "deleted_by" not in cols:
            c.execute("ALTER TABLE %s ADD COLUMN deleted_by TEXT" % t)
    c.commit()


def con():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    c = sqlite3.connect(DB, timeout=15)
    c.row_factory = sqlite3.Row
    # 先建表 → 老库升级（补列、去唯一约束）→ 再建索引（新索引用到 deleted_by 之前列已补齐）→ 装规则
    c.executescript(_schema_tables_only())
    _migrate(c)
    c.executescript(_indexes_only())
    c.executescript(_GUARDS)
    return c


def _schema_tables_only():
    return "\n".join(s + ";" for s in SCHEMA.split(";") if "CREATE TABLE" in s)


def _indexes_only():
    return "\n".join(s + ";" for s in SCHEMA.split(";") if "CREATE INDEX" in s)


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _who(user):
    return "%s(%s)" % (user.get("username"), user.get("id"))


def maybe_backup():
    """写入之后调：距上一份超过 30 分钟就在线备份一份（不阻塞写入的连接，失败只打印不报错）。"""
    try:
        os.makedirs(BACKUP_DIR, exist_ok=True)
        old = sorted(glob.glob(os.path.join(BACKUP_DIR, "edge_labels_*.db")))
        if old and time.time() - os.path.getmtime(old[-1]) < BACKUP_EVERY:
            return
        dst = os.path.join(BACKUP_DIR, "edge_labels_%s.db" % time.strftime("%Y%m%d_%H%M%S"))
        src = sqlite3.connect(DB, timeout=15)
        out = sqlite3.connect(dst)
        src.backup(out)
        out.close()
        src.close()
        for p in old[:max(0, len(old) + 1 - BACKUP_KEEP)]:   # 只清最老的备份文件，不碰库
            os.remove(p)
    except Exception as e:
        print("[edge48] 备份失败（不影响保存）：%s: %s" % (type(e).__name__, e), flush=True)


def frame_lines(c, frame_id):
    out = []
    for r in c.execute("SELECT lines FROM edge_line WHERE frame_id=? AND deleted_at IS NULL ORDER BY id",
                       (frame_id,)):
        out.extend(json.loads(r["lines"]))
    return out


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) < 1e6


def save_line(frame_id, video_id, lines, user):
    """拖边结果：一次保存一行（通常一条线），页面展示时按 frame_id 合并全部线段。"""
    if not frame_id:
        return 400, dict(ok=False, error="缺帧号")
    if not isinstance(lines, list) or not lines:
        return 400, dict(ok=False, error="lines 需要 ≥1 条线段")
    for s in lines:
        if not (isinstance(s, list) and len(s) == 2 and
                all(isinstance(p, (list, tuple)) and len(p) == 2 and all(_num(x) for x in p) for p in s)):
            return 400, dict(ok=False, error="线段格式应为 [[x1,y1],[x2,y2]]（数字）")
    c = con()
    with c:
        c.execute("INSERT INTO edge_line(frame_id,video_id,lines,by_user,by_name,at)"
                  " VALUES(?,?,?,?,?,?)",
                  (frame_id, video_id, json.dumps(lines, ensure_ascii=False),
                   user.get("id"), user.get("username"), now()))
        # 标了线就撤销该帧的废帧（软删）
        c.execute("UPDATE edge_waste SET deleted_at=?, deleted_by=? WHERE frame_id=? "
                  "AND deleted_at IS NULL", (now(), _who(user), frame_id))
    fl = frame_lines(c, frame_id)
    w = who_of(c)
    c.close()
    maybe_backup()
    return 200, dict(ok=True, n_saves=len(fl), lines=fl, who=w)


def undo_line(frame_id, user):
    """撤销这一帧最后存的那一条（软删，记是谁撤的）。→ 撤完后这一帧的全部线段"""
    c = con()
    with c:
        r = c.execute("SELECT id FROM edge_line WHERE frame_id=? AND deleted_at IS NULL "
                      "ORDER BY id DESC LIMIT 1", (frame_id,)).fetchone()
        if r:
            c.execute("UPDATE edge_line SET deleted_at=?, deleted_by=? WHERE id=?",
                      (now(), _who(user), r["id"]))
    fl = frame_lines(c, frame_id)
    w = who_of(c)
    c.close()
    maybe_backup()
    return 200, dict(ok=True, undone=bool(r), lines=fl, who=w)


def clear_lines(frame_id, user):
    """清空这一帧的全部拖线（软删）。"""
    c = con()
    with c:
        n = c.execute("UPDATE edge_line SET deleted_at=?, deleted_by=? WHERE frame_id=? AND deleted_at IS NULL",
                      (now(), _who(user), frame_id)).rowcount
    w = who_of(c)
    c.close()
    maybe_backup()
    return 200, dict(ok=True, cleared=n, lines=[], who=w)


def save_waste(frame_id, video_id, reason, user):
    if not frame_id:
        return 400, dict(ok=False, error="缺帧号")
    c = con()
    with c:
        t = now()
        c.execute("UPDATE edge_waste SET deleted_at=?, deleted_by=? WHERE frame_id=? AND deleted_at IS NULL",
                  (t, _who(user), frame_id))
        c.execute("INSERT INTO edge_waste(frame_id,video_id,reason,by_user,by_name,at) VALUES(?,?,?,?,?,?)",
                  (frame_id, video_id, reason or "", user.get("id"), user.get("username"), t))
        # 废帧则撤销该帧拖边（软删；页面上点之前会先问一句）
        c.execute("UPDATE edge_line SET deleted_at=?, deleted_by=? WHERE frame_id=? "
                  "AND deleted_at IS NULL", (t, _who(user), frame_id))
    w = who_of(c)
    c.close()
    maybe_backup()
    return 200, dict(ok=True, who=w)


def clear_waste(frame_id, user):
    """取消废帧（软删），该帧可重新拖线。"""
    c = con()
    with c:
        c.execute("UPDATE edge_waste SET deleted_at=?, deleted_by=? WHERE frame_id=? "
                  "AND deleted_at IS NULL", (now(), _who(user), frame_id))
    w = who_of(c)
    c.close()
    maybe_backup()
    return 200, dict(ok=True, who=w)


def save_grip(video_id, person_no, grip, user):
    # 11-18 用户：视频里有几个人（1–n 号）就能标几个人的握法（原来只认 1/2）。上限 30 只防乱填。
    if not (isinstance(person_no, int) and 1 <= person_no <= 30) or grip not in ("横拍", "直拍", "看不清"):
        return 400, dict(ok=False, error="人号 1–30，握法 横拍/直拍/看不清")
    c = con()
    with c:
        t = now()
        c.execute("UPDATE edge_grip SET deleted_at=?, deleted_by=? WHERE video_id=? "
                  "AND person_no=? AND deleted_at IS NULL", (t, _who(user), video_id, person_no))
        c.execute("INSERT INTO edge_grip(video_id,person_no,grip,by_user,by_name,at)"
                  " VALUES(?,?,?,?,?,?)",
                  (video_id, person_no, grip, user.get("id"), user.get("username"), t))
    w = who_of(c)
    c.close()
    maybe_backup()
    return 200, dict(ok=True, who=w)


def save_done(video_id, user):
    c = con()
    with c:
        c.execute("INSERT INTO edge_done(video_id,by_user,by_name,at)"
                  " VALUES(?,?,?,?)",
                  (video_id, user.get("id"), user.get("username"), now()))
    w = who_of(c)
    c.close()
    maybe_backup()
    return 200, dict(ok=True, who=w)


def who_of(c):
    """逐条标注的标注员与时间（用户 11-15：每一条标注都要显示是谁标的）。

    只统计现存（未软删）的记录；被撤销/清空的旧记录仍在库里可追溯，
    但不算「标注」所以不显示。lines 的顺序**必须**和 load_all 的 lines 一致：
    同一条 SQL、同样 ORDER BY id、每条线段 append 一次，前端按下标一一对应。
    """
    def nm(r):
        return r["by_name"] or (("用户%s" % r["by_user"])
                                if r["by_user"] is not None else "未记录")

    out = {"lines": {}, "waste": {}, "grips": {}, "done": {}}
    for r in c.execute("SELECT frame_id,lines,by_user,by_name,at FROM edge_line "
                       "WHERE deleted_at IS NULL ORDER BY id"):
        arr = out["lines"].setdefault(r["frame_id"], [])
        for _ in json.loads(r["lines"]):
            arr.append({"name": nm(r), "at": r["at"]})
    for r in c.execute("SELECT frame_id,by_user,by_name,at FROM edge_waste "
                       "WHERE deleted_at IS NULL ORDER BY id"):
        out["waste"][r["frame_id"]] = {"name": nm(r), "at": r["at"]}
    for r in c.execute("SELECT video_id,person_no,by_user,by_name,at FROM edge_grip "
                       "WHERE deleted_at IS NULL ORDER BY id"):
        out["grips"]["%d_%d" % (r["video_id"], r["person_no"])] = {
            "name": nm(r), "at": r["at"]}
    for r in c.execute("SELECT video_id,by_user,by_name,at FROM edge_done "
                       "WHERE deleted_at IS NULL ORDER BY id"):
        out["done"][str(r["video_id"])] = {"name": nm(r), "at": r["at"]}
    return out


def load_all():
    """页面打开时拉回：全部已标数据 + 逐条标注员 + 汇总进度。"""
    c = con()
    lines = {}
    for r in c.execute("SELECT frame_id,lines FROM edge_line "
                       "WHERE deleted_at IS NULL ORDER BY id"):
        lines.setdefault(r["frame_id"], []).extend(json.loads(r["lines"]))
    waste = {r["frame_id"]: r["reason"] for r in
             c.execute("SELECT frame_id,reason FROM edge_waste "
                       "WHERE deleted_at IS NULL ORDER BY id")}
    grips = {}
    for r in c.execute("SELECT video_id,person_no,grip FROM edge_grip "
                       "WHERE deleted_at IS NULL ORDER BY id"):
        grips["%d_%d" % (r["video_id"], r["person_no"])] = r["grip"]
    done = sorted({r["video_id"] for r in
                   c.execute("SELECT video_id FROM edge_done WHERE deleted_at IS NULL")})
    who = who_of(c)
    c.close()
    return dict(lines=lines, waste=waste, grips=grips, done=done, who=who)


if __name__ == "__main__":
    c = con()
    print("独立库:", DB)
    for t in ("edge_line", "edge_waste", "edge_grip", "edge_done"):
        print(" ", t, c.execute("SELECT COUNT(*) c FROM " + t).fetchone()["c"])
    c.close()
