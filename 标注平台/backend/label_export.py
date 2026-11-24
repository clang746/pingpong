#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把全部标注导出成一个 Excel(.xlsx)—— 标好的东西在本地有一份**人能直接打开看的**。

## 为什么要有

用户 2026-10-21:"确保不能让用户白标……标好的数据应该是实际储存在本地的。
应该是一个 excel 文件吧?" —— 选的是「加,自动导出」。

库本身就在本地(pingpong.db),每 30 分钟也有一份备份。但那是 SQLite 文件,
双击打不开,用户看不见"到底标了什么、标了多少",心里没底。
所以每次备份时顺手导一份 Excel:

  - 资源管理器里双击就能看,能筛选、能数行数;
  - 万一平台坏到起不来,标注内容在这份表里也还在(每天还另留一份)。

**它是导出,不是第二个数据源。** 在 Excel 里改不会改平台里的标注,
下一次导出会把改动覆盖掉 —— 这句话写在「说明」页上。

## 几条硬约束

- **只读打开库**(sqlite3 的 `mode=ro`),一个读事务里读完立刻关。
  这个函数挂在服务的备份循环里:不能写库,也不能长时间占着库让组员存不上标注。
- **一条都不能少**:回收站里的、被新标注替换掉的也导出,「状态」列写明。
  只导生效的,会让人以为被替换的那些凭空没了。
- 「按标注人统计」的生效条数**直接调 db.label_count**,不自己另写一遍 SQL ——
  和标注台上「我累计已标 N 条」差一条,组员就会以为平台少记了他的。
- **先写临时文件再 os.replace**:写一半断电或崩溃,原来那份还是完整的,
  不会留下一个打不开的半截文件。
  进程被硬杀(taskkill /F、断电)时临时文件来不及删 —— 对抗测试里杀 3 次
  就剩 3 个 `~写入中_*.tmp`,以后也没人收拾。所以每次写之前顺手清掉
  同目录里 10 分钟以前的(更新的可能是另一个进程正在写的,不碰)。
- **用户可能正开着 Excel 看这个文件。** Windows 会锁住它,os.replace 报
  PermissionError。这时不报错退出,改写到「标注总表(Excel 正开着时写的新版).xlsx」,
  返回值里说明。等哪次主文件又能写了,顺手删掉那份备用的 ——
  否则两份内容对不上,看的人会糊涂。每日那份不受影响,照写。

## 写到哪

    <库所在目录>/标注总表.xlsx                     主文件,资源管理器里最好找
    <BACKUP_DIR>/标注表/标注总表_YYYYMMDD.xlsx    每天一份,当天的覆盖

## 用法

    python backend/label_export.py      # 手动导一次,打印写了哪些文件、各表多少行

服务里不用管:server._start_backups 每次备份之后自动调一次(启动时 + 每 30 分钟)。
"""
import io
import os
import sqlite3
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MAIN_NAME = "标注总表.xlsx"
BUSY_SUFFIX = "(Excel 正开着时写的新版)"
DAILY_DIR = "标注表"
TMP_PREFIX = "~写入中_"
STALE_TMP_SECS = 600            # 比这更老的临时文件 = 上次写到一半被杀留下的
NOTE = "这份表是数据库的只读导出,每 30 分钟更新一次;在这里改不会改平台里的标注。"
NO_USER = "脚本/迁移"          # labeler_id 为空:迁移进来的历史标注、脚本补的

LABEL_HEAD = ("标注编号", "视频编号", "视频名", "第几秒", "标的是谁", "技术", "动作规范",
              "缺陷", "非姿态问题", "备注", "标注人", "标注时间", "来源", "批次", "状态",
              "删除时间", "删除人", "删除理由")
USER_HEAD = ("标注人", "生效条数", "在回收站条数", "最近一次标注时间")
DONE_HEAD = ("视频编号", "视频名", "动作", "谁", "什么时候", "备注")
SOURCE = {"manual": "逐拍(manual)", "batch": "批量(batch)"}
ACTION = {"done": "标完了", "undone": "撤回「标完了」"}


# ------------------------------------------------------------------ 读库 -----

def _open_ro(db_path):
    """只读连接。用 URI 的 mode=ro:库文件不存在时直接报错,不会悄悄建一个空库。

    Path.as_uri() 会把中文、空格转成 %XX —— 路径里有中文时手拼 "file:" 会打不开。
    timeout 给 10 秒:写锁一般几毫秒就放,等不到说明库有别的问题,宁可这次不导。
    """
    uri = Path(os.path.abspath(db_path)).as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    return con


def _who(users, uid, empty=NO_USER):
    if uid is None:
        return empty
    return users.get(uid) or "用户#%s(用户表里没有)" % uid


def _state(r):
    """一条标注现在是什么状态。被替换的也在回收站里,但要单独说清是被谁替换的。"""
    if r.get("deleted_at") is None:
        return "生效"
    if r.get("superseded_by"):
        return "已被第 %d 条替换" % r["superseded_by"]
    return "在回收站"


def _track_name(r):
    """标的是谁:NULL 写"没记人(算系统原来跟的人)",K 写"轨迹 K"。"""
    if r.get("track_id") is None:
        return "没记人(算系统原来跟的人)"
    return "轨迹 %d" % r["track_id"]


def _read(db_path):
    """一个读事务里把要导的全读出来,读完就关。→ dict(全是普通 Python 对象)"""
    import db as D
    con = _open_ro(db_path)
    try:
        # 同一个读事务:几张表是同一时刻的快照,不会出现"统计页和明细页差几条"
        con.execute("BEGIN")
        tabs = {r["name"] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        users, roles = {}, {}
        for r in con.execute("SELECT id, username, role FROM users"):
            users[r["id"]], roles[r["id"]] = r["username"], r["role"]
        videos = {r["id"]: r["orig_name"]
                  for r in con.execute("SELECT id, orig_name FROM videos")}
        labels = [dict(r) for r in con.execute("SELECT * FROM labels ORDER BY id")]
        done = ([dict(r) for r in con.execute(
                    "SELECT * FROM label_done_log ORDER BY id")]
                if "label_done_log" in tabs else [])
        # 生效条数**直接用 db.label_count**(标注台「我累计已标 N 条」就是它),
        # 不在这里另写一遍 —— 两边口径哪天有人改了一边,数字就对不上了。
        ids = {r["labeler_id"] for r in labels if r.get("labeler_id") is not None}
        ids |= {u for u, role in roles.items() if role in ("annotator", "admin")}
        live = {u: D.label_count(con, u) for u in ids}
        con.execute("COMMIT")
    finally:
        con.close()
    return dict(users=users, videos=videos, labels=labels, done=done, live=live)


def _rows(data):
    """→ (全部标注的行, 按标注人统计的行, 标完了记录的行, 各状态条数)"""
    users, videos = data["users"], data["videos"]
    lab_rows, n_state = [], {"生效": 0, "被替换": 0, "在回收站": 0}
    for r in data["labels"]:
        st = _state(r)
        n_state["生效" if st == "生效" else
                "被替换" if st.startswith("已被") else "在回收站"] += 1
        gone = r.get("deleted_at") is not None
        lab_rows.append((
            r["id"], r["video_id"],
            videos.get(r["video_id"], "(视频已不在库里)"),
            r["t_sec"], _track_name(r),
            r.get("technique"), r.get("quality"), r.get("defect"),
            r.get("nonpose"), r.get("note"),
            _who(users, r.get("labeler_id")),
            r.get("created_at"),
            SOURCE.get(r.get("source"), r.get("source")),
            r.get("batch_id"), st,
            r.get("deleted_at"),
            _who(users, r.get("deleted_by"), empty="脚本") if gone else None,
            r.get("deleted_reason")))

    # 按标注人:生效条数来自 db.label_count;回收站和最近时间从明细里数
    trash, last = {}, {}
    for r in data["labels"]:
        k = r.get("labeler_id")
        if r.get("deleted_at") is not None:
            trash[k] = trash.get(k, 0) + 1
        if r.get("created_at") and r["created_at"] > last.get(k, ""):
            last[k] = r["created_at"]
    stat = [(_who(users, u), data["live"][u], trash.get(u, 0), last.get(u) or None)
            for u in data["live"]]
    if any(r.get("labeler_id") is None for r in data["labels"]):
        # 没有标注人的那些(迁移进来的、脚本补的)。label_count 按 id 查,
        # 查不了"空",这里用同一个条件(没进回收站)自己数。
        n = sum(1 for r in data["labels"]
                if r.get("labeler_id") is None and r.get("deleted_at") is None)
        stat.append((NO_USER, n, trash.get(None, 0), last.get(None) or None))
    stat.sort(key=lambda x: (-x[1], -x[2], x[0]))

    done_rows = [(r["video_id"], videos.get(r["video_id"], "(视频已不在库里)"),
                  ACTION.get(r["action"], r["action"]),
                  _who(users, r.get("user_id")), r.get("at"), r.get("note") or None)
                 for r in data["done"]]
    return lab_rows, stat, done_rows, n_state


# ------------------------------------------------------------------ 建表 -----

def _width(v):
    """显示宽度:中文算 2 个字符,列宽才不会把中文挤成"####"。"""
    if v is None:
        return 0
    s = ("%.2f" % v) if isinstance(v, float) else str(v)
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _fill(ws, head, rows, num_fmt=None):
    """写一张表:表头加粗冻结、开自动筛选、按内容定列宽。num_fmt = {列号(1 起): 格式}。"""
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    num_fmt = num_fmt or {}
    bold, grey = Font(bold=True), PatternFill("solid", fgColor="DDDDDD")
    widths = [_width(h) for h in head]
    for j, h in enumerate(head, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font, c.fill = bold, grey
    for i, row in enumerate(rows, 2):
        for j, v in enumerate(row, 1):
            if isinstance(v, str):
                # 备注里偶尔有控制字符,openpyxl 会直接拒绝整份表
                v = ILLEGAL_CHARACTERS_RE.sub("", v)
            c = ws.cell(row=i, column=j, value=v)
            if isinstance(v, str) and v.startswith("="):
                c.data_type = "s"    # 「=」开头的备注要当文字,不能被 Excel 当公式算
            if j in num_fmt:
                c.number_format = num_fmt[j]
            widths[j - 1] = max(widths[j - 1], _width(v))
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = min(max(w + 2, 6), 50)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = "A1:%s%d" % (get_column_letter(len(head)), max(len(rows) + 1, 1))


def _build(db_path, stamp, lab_rows, stat, done_rows, n_state, main_path, daily_path):
    """→ xlsx 文件的字节。整份在内存里建好,写盘只有一步。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "全部标注"
    _fill(ws, LABEL_HEAD, lab_rows, {LABEL_HEAD.index("第几秒") + 1: "0.00"})
    _fill(wb.create_sheet("按标注人统计"), USER_HEAD, stat)
    _fill(wb.create_sheet("标完了记录"), DONE_HEAD, done_rows)
    ws = wb.create_sheet("说明")
    info = [
        ("说明", NOTE),
        ("导出时间", stamp),
        ("库文件", db_path),
        ("主文件", main_path),
        ("每日一份", daily_path),
        ("", ""),
        ("「全部标注」行数", len(lab_rows)),
        ("    其中 生效", n_state["生效"]),
        ("    其中 已被新标注替换", n_state["被替换"]),
        ("    其中 在回收站", n_state["在回收站"]),
        ("「按标注人统计」行数", len(stat)),
        ("「标完了记录」行数", len(done_rows)),
        ("", ""),
        ("口径", "「生效条数」和标注台上「我累计已标 N 条」是同一个数:"
                 "这个人标的、没进回收站的。被新标注替换的、删进回收站的"
                 "都在「全部标注」里,「状态」列写明。"),
        ("口径", "按过「标完了」才算标好(只存了标注没点按钮的不算),"
                 "每一次点和撤回都在「标完了记录」里。"),
    ]
    for i, (k, v) in enumerate(info, 1):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True)
        ws.cell(row=i, column=2, value=v)
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 100
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------ 写盘 -----

class Busy(Exception):
    """目标文件被别的程序占着(多半是 Excel 正开着它)。"""


def _replace(src, dst):
    """os.replace,被占用时重试两次。

    杀毒软件扫新文件也会短暂锁住它 —— 那种半秒就放开,不该当成"Excel 开着"。
    三次都不行才认定被占用。

    目标是个**文件夹**时 Windows 也报 PermissionError —— 那不是"被占用",
    走备用名只会每次都写一份备用的、提示还说"多半是 Excel"。当普通错误抛。
    """
    if os.path.isdir(dst):
        raise IsADirectoryError("%s 是个文件夹,不是文件" % dst)
    for k in range(3):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == 2:
                raise Busy(dst)
            time.sleep(0.3)


def _sweep_tmp(d):
    """清掉 d 里上次写到一半被硬杀留下的临时文件(见文件头)。清不掉就算了。"""
    try:
        names = os.listdir(d)
    except OSError:
        return
    old = time.time() - STALE_TMP_SECS
    for n in names:
        if not (n.startswith(TMP_PREFIX) and n.endswith(".tmp")):
            continue
        p = os.path.join(d, n)
        try:
            if os.path.getmtime(p) < old:
                os.remove(p)
        except OSError:
            pass


def _write_atomic(path, data):
    """先写同目录的临时文件、落盘,再一步换过去。中途出任何事,原文件都不动。"""
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    _sweep_tmp(d)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=TMP_PREFIX, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _busy_name(path):
    stem, ext = os.path.splitext(path)
    return stem + BUSY_SUFFIX + ext


def _write_or_busy(path, data):
    """→ (实际写到的路径 / None, 是否被占用)。只有"被占用"走备用名,别的错照常抛。"""
    alt = _busy_name(path)
    try:
        _write_atomic(path, data)
    except Busy:
        pass
    else:
        if os.path.exists(alt):
            # 主文件写上了,之前 Excel 开着时写的那份已经过时
            try:
                os.remove(alt)
            except OSError:
                pass        # 备用那份也正开着,下次再删
        return path, False
    try:
        _write_atomic(alt, data)
        return alt, True
    except Busy:
        return None, True   # 主文件和备用那份都开着:这次不写,每日那份还在


def export(db_path=None, out_dir=None, backup_dir=None):
    """导出全部标注。→ dict:写了哪些文件、各表多少行、有没有被占用。

    默认:库 = db.DB_PATH,主文件放库所在目录,每日一份放 db.BACKUP_DIR/标注表/。
    主文件和每日那份**都**写不成才抛异常;只坏一个的话写进返回值的「提示」。
    """
    import db as D
    db_path = os.path.abspath(db_path or D.DB_PATH)
    out_dir = os.path.abspath(out_dir or os.path.dirname(db_path))
    backup_dir = os.path.abspath(backup_dir or D.BACKUP_DIR)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    main_path = os.path.join(out_dir, MAIN_NAME)
    daily_path = os.path.join(backup_dir, DAILY_DIR,
                              "标注总表_%s.xlsx" % time.strftime("%Y%m%d"))

    lab_rows, stat, done_rows, n_state = _rows(_read(db_path))
    data = _build(db_path, stamp, lab_rows, stat, done_rows, n_state,
                  main_path, daily_path)

    got, busy, tips, errs = {}, {}, [], []
    for kind, path in (("主文件", main_path), ("每日", daily_path)):
        try:
            got[kind], busy[kind] = _write_or_busy(path, data)
        except OSError as e:
            got[kind], busy[kind] = None, False
            errs.append("%s写不进去(%s):%s" % (kind, path, e))
        if busy[kind]:
            tips.append("%s正被打开(多半是 Excel),%s" % (
                path, "这次写到了 " + got[kind] if got[kind]
                else "备用名那份也开着,这次没写"))
    if not got["主文件"] and not got["每日"] and errs:
        raise OSError(";".join(errs))
    return {
        "主文件": got["主文件"],
        "主文件被占用": busy["主文件"],
        "每日": got["每日"],
        "每日被占用": busy["每日"],
        "写了": [p for p in (got["主文件"], got["每日"]) if p],
        "行数": {"全部标注": len(lab_rows), "生效": n_state["生效"],
                 "被替换": n_state["被替换"], "在回收站": n_state["在回收站"],
                 "按标注人统计": len(stat), "标完了记录": len(done_rows)},
        "库": db_path,
        "导出时间": stamp,
        "提示": ";".join(tips + errs),
    }


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        r = export()
    except Exception as e:
        print("导出失败:%s: %s" % (type(e).__name__, e))
        return 1
    n = r["行数"]
    print("库:      %s" % r["库"])
    print("导出时间:%s" % r["导出时间"])
    print("  全部标注      %d 行(生效 %d / 已被替换 %d / 在回收站 %d)"
          % (n["全部标注"], n["生效"], n["被替换"], n["在回收站"]))
    print("  按标注人统计  %d 行" % n["按标注人统计"])
    print("  标完了记录    %d 行" % n["标完了记录"])
    print("写了:")
    for p in r["写了"]:
        print("  " + p)
    if r["提示"]:
        print("注意:" + r["提示"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
