# -*- coding: utf-8 -*-
"""组员标注周报 —— 每周日生成上一周的标注截取，**只读库，不改标注总表**。

老师要看的是"组员这一周干了啥"，所以这份表和 `标注总表.xlsx` 的定位不同：

- 只算**标注员账号**（users.role='annotator'）在平台上的标注；
  脚本/迁移（labeler_id 为空）、管理员/上传者的标注**不计入**。
- 按**标注创建时间**统计：这一周标过、后来删掉/被替换的也算这一周的活，
  另外单独列出"其中还在生效"多少条。
- 明细只截取这一周，不搬全表；每周一个文件，另有一份累计表按周追加。

用法：
    python backend/weekly_report.py                  # 最近一个完整周（周一到周日）
    python backend/weekly_report.py --end 2026-11-01 # 指定周日
    python backend/weekly_report.py --start 2026-10-26 --end 2026-11-01

输出：
    <DATA_ROOT>/platform/组员周报/组员周报_<起止>.xlsx
    <DATA_ROOT>/platform/组员周报/组员周报_累计.xlsx

为什么单独一个文件：`标注总表.xlsx` 是给全平台对账用的，含回收站、脚本、
管理员操作；老师只需要看组员这一周的动作，混在一起反而看不清。这里**不写**
总表，也不改库，只新生成自己的文件。
"""
import argparse
import datetime as dt
import os
import sqlite3
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA_ROOT as _DATA_ROOT
DB = os.environ.get("PINGPONG_DB") or os.path.join(_DATA_ROOT, "platform", "pingpong.db")
OUT_DIR = (os.environ.get("PINGPONG_WEEKLY_DIR")
           or os.path.join(_DATA_ROOT, "platform", "组员周报"))

FONT = "微软雅黑"
TITLE_FILL = PatternFill("solid", fgColor="D9E2F3")
HEAD_FILL = PatternFill("solid", fgColor="EDF2FA")
NOTE_FILL = PatternFill("solid", fgColor="FFF7E6")
THIN = Side(style="thin", color="D0D0D0")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def _open_ro(db_path):
    """只读连接；路径有中文时手拼 file: 会打不开，用 as_uri。"""
    uri = Path(os.path.abspath(db_path)).as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    return con


def _default_end(today=None):
    """最近一个周日（今天是周日就是今天）。"""
    today = today or dt.date.today()
    return today - dt.timedelta(days=(today.weekday() + 1) % 7)


def _period(start, end):
    """→ (start 00:00:00, end 次日 00:00:00, 标题里的时间段)"""
    s = dt.datetime.combine(start, dt.time.min)
    e = dt.datetime.combine(end + dt.timedelta(days=1), dt.time.min)
    label = "%s 00:00 ~ %s 23:59" % (start.isoformat(), end.isoformat())
    return s.strftime("%Y-%m-%d %H:%M:%S"), e.strftime("%Y-%m-%d %H:%M:%S"), label


def _state(r):
    if r["deleted_at"] is None:
        return "生效"
    if r["superseded_by"]:
        return "已被第 %d 条替换" % r["superseded_by"]
    return "在回收站"


def _read(start_s, end_s):
    con = _open_ro(DB)
    try:
        con.execute("BEGIN")
        users = [dict(r) for r in con.execute(
            "SELECT id, username, created_at, pw_hash, token_hash"
            "  FROM users WHERE role='annotator' ORDER BY username")]
        labels = [dict(r) for r in con.execute("""
            SELECT l.id, l.video_id, v.orig_name, l.t_sec, l.technique,
                   l.quality, l.defect, l.nonpose, l.note, l.created_at,
                   l.deleted_at, l.superseded_by, l.deleted_reason,
                   l.labeler_id, u.username
              FROM labels l
              JOIN users u ON u.id = l.labeler_id
              LEFT JOIN videos v ON v.id = l.video_id
             WHERE u.role = 'annotator'
               AND l.created_at >= ? AND l.created_at < ?
             ORDER BY u.username, l.created_at, l.id""", (start_s, end_s))]
        logins = {r["user_id"]: r["n"] for r in con.execute("""
            SELECT s.user_id, COUNT(*) n
              FROM sessions s JOIN users u ON u.id = s.user_id
             WHERE u.role = 'annotator'
               AND s.created_at >= ? AND s.created_at < ?
             GROUP BY s.user_id""", (start_s, end_s))}
        done = [dict(r) for r in con.execute("""
            SELECT d.at, d.action, d.video_id, d.note, d.user_id,
                   u.username, v.orig_name
              FROM label_done_log d
              JOIN users u ON u.id = d.user_id
              LEFT JOIN videos v ON v.id = d.video_id
             WHERE u.role = 'annotator'
               AND d.at >= ? AND d.at < ?
             ORDER BY d.at""", (start_s, end_s))]
        con.execute("COMMIT")
    finally:
        con.close()
    return users, labels, logins, done


def _summary(users, labels, logins, done, end_s):
    """只列这一周有动作的账号；没动作的账号只在"仍然启用、且这周之前就存在"时列 0。"""
    rows = []
    for u in users:
        mine = [x for x in labels if x["labeler_id"] == u["id"]]
        alive = [x for x in mine if x["deleted_at"] is None]
        n_done = sum(1 for d in done if d["user_id"] == u["id"])
        n_login = logins.get(u["id"], 0)
        active = bool(u["pw_hash"] or u["token_hash"])
        existed = (u["created_at"] or "") < end_s
        if not (mine or n_login or n_done or (active and existed)):
            continue
        rows.append({
            "账号": u["username"],
            "本周新增": len(mine),
            "其中生效": len(alive),
            "其中已删/被替换": len(mine) - len(alive),
            "涉及视频": len({x["video_id"] for x in mine}),
            "技术种数": len({(x["technique"] or "").strip()
                             for x in mine if (x["technique"] or "").strip()}),
            "本周登录": n_login,
            "本周标完了": n_done,
            "最近一次标注": max((x["created_at"] for x in mine), default=""),
        })
    rows.sort(key=lambda r: (-r["本周新增"], -r["本周登录"], r["账号"]))
    return rows


def _title(ws, text, ncols):
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
    c = ws.cell(row=1, column=1, value=text)
    c.font = Font(name=FONT, size=15, bold=True)
    c.fill = TITLE_FILL
    c.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[1].height = 28


def _note(ws, text, row, ncols, fill=None):
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=ncols)
    c = ws.cell(row=row, column=1, value=text)
    c.font = Font(name=FONT, size=10, color="595959")
    c.alignment = Alignment(wrap_text=True, vertical="center")
    if fill:
        c.fill = fill
    return row


def _head(ws, row, headers):
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=j, value=h)
        c.font = Font(name=FONT, size=10, bold=True)
        c.fill = HEAD_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BORDER
    ws.row_dimensions[row].height = 30
    ws.freeze_panes = ws.cell(row=row + 1, column=1)


def _body(ws, row, values, aligns=None):
    for j, v in enumerate(values, 1):
        c = ws.cell(row=row, column=j, value=v)
        c.font = Font(name=FONT, size=10)
        c.border = BORDER
        c.alignment = Alignment(
            horizontal=(aligns[j - 1] if aligns and j - 1 < len(aligns) else "left"),
            vertical="center", wrap_text=True)
    return row + 1


def _widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _save(wb, path):
    """Excel 正开着时另存一个带时间的新版，不覆盖、不报错。"""
    try:
        wb.save(path)
        return path
    except PermissionError:
        alt = str(path).replace(".xlsx", "_新版_%s.xlsx"
                               % dt.datetime.now().strftime("%H%M%S"))
        wb.save(alt)
        print("  [提示] 文件正被 Excel 打开，另存为:", alt)
        return alt


def build_weekly(start, end, start_s, end_s, label, out_dir):
    users, labels, logins, done = _read(start_s, end_s)
    summary = _summary(users, labels, logins, done, end_s)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    wb = Workbook()

    # ---- 本周汇总 ----
    ws = wb.active
    ws.title = "本周汇总"
    _title(ws, "组员标注周报（%s）" % label, 9)
    _note(ws, "统计口径：只算标注员账号在平台上的标注；脚本/迁移、管理员/上传者的标注不计入。"
              "「本周新增」按标注创建时间算，后来删掉/被替换的也算这一周的活。", 2, 9)
    _note(ws, "生成时间：%s ｜ 数据库：%s ｜ 本表只读，不改标注总表。" % (stamp, DB), 3, 9)
    if sum(s["本周新增"] for s in summary) == 0:
        _note(ws, "本周组员没有新增标注（下面只列登录 / 标完了情况）。", 4, 9,
              fill=NOTE_FILL)
    heads = ["账号", "本周新增", "其中生效", "其中已删/被替换", "涉及视频",
             "技术种数", "本周登录", "本周标完了", "最近一次标注"]
    _head(ws, 5, heads)
    r = 6
    if summary:
        for s in summary:
            r = _body(ws, r, [s[h] for h in heads],
                      ["left"] + ["center"] * 7 + ["left"])
    else:
        ws.merge_cells(start_row=6, start_column=1, end_row=6, end_column=9)
        c = ws.cell(row=6, column=1, value="本周没有标注员账号，或没有可统计的标注。")
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(horizontal="center", vertical="center")
        r = 7
    _note(ws, "说明：登录次数来自平台的登录会话；「标完了」只统计组员账号。", r + 1, 9,
          fill=NOTE_FILL)
    _widths(ws, [18, 11, 11, 16, 11, 10, 10, 11, 20])
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1

    # ---- 本周明细 ----
    ws2 = wb.create_sheet("本周明细")
    _title(ws2, "组员标注明细（%s）" % label, 14)
    _note(ws2, "这一周组员在平台上标的每一条；「状态」是现在的情况（生效 / 在回收站 / 已被替换）。",
          2, 14)
    heads2 = ["标注编号", "视频编号", "视频名", "第几秒", "技术", "动作规范", "缺陷",
              "非姿态问题", "备注", "标注人", "标注时间", "状态", "删除时间", "删除理由"]
    _head(ws2, 4, heads2)
    r = 5
    for x in labels:
        vals = [x["id"], x["video_id"], x["orig_name"] or "(视频已不在库里)",
                round(float(x["t_sec"]), 2), x["technique"], x["quality"],
                x["defect"], x["nonpose"], x["note"], x["username"],
                x["created_at"], _state(x), x["deleted_at"], x["deleted_reason"]]
        r = _body(ws2, r, vals, ["center", "center", "left", "center", "left",
                                 "left", "left", "left", "left", "left", "left",
                                 "center", "left", "left"])
    if not labels:
        ws2.merge_cells(start_row=5, start_column=1, end_row=5, end_column=14)
        c = ws2.cell(row=5, column=1, value="本周没有组员标注明细。")
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(horizontal="center", vertical="center")
        r = 6
    else:
        ws2.auto_filter.ref = "A4:N%d" % (r - 1)
    _widths(ws2, [9, 9, 34, 9, 14, 10, 10, 12, 26, 12, 19, 16, 19, 30])
    ws2.page_setup.orientation = "landscape"
    ws2.page_setup.fitToWidth = 1

    # ---- 本周标完了 ----
    ws3 = wb.create_sheet("标完了")
    _title(ws3, "组员「标完了」记录（%s）" % label, 6)
    _head(ws3, 3, ["时间", "账号", "动作", "视频编号", "视频名", "备注"])
    r = 4
    for d in done:
        r = _body(ws3, r, [d["at"], d["username"],
                           "标完了" if d["action"] == "done" else "撤回「标完了」",
                           d["video_id"], d["orig_name"] or "(视频已不在库里)",
                           d["note"]],
                  ["left", "left", "center", "center", "left", "left"])
    if not done:
        ws3.merge_cells(start_row=4, start_column=1, end_row=4, end_column=6)
        c = ws3.cell(row=4, column=1, value="本周没有组员点「标完了」。")
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(horizontal="center", vertical="center")
    _widths(ws3, [19, 14, 16, 10, 34, 34])

    # ---- 说明 ----
    ws4 = wb.create_sheet("说明")
    _title(ws4, "这份周报怎么来的", 2)
    lines = [
        ("统计周期", label),
        ("统计对象", "users.role='annotator' 的组员账号；脚本/迁移、管理员/上传者不计入。"),
        ("新增口径", "按标注创建时间（labels.created_at）落在这一周；后来删掉/被替换的也算。"),
        ("生效口径", "现在 deleted_at 为空、且没有被替换的标注。"),
        ("数据来源", DB + "（只读打开，不写库）"),
        ("总表", "不改 标注总表.xlsx；周报是单独的新文件。"),
        ("累计", "每周一个文件；另有一份 组员周报_累计.xlsx，按周追加一行汇总。"),
        ("重跑", "同一周期重跑会覆盖同名周报，累计表里同一周期也会替换，不会重复。"),
        ("生成程序", r"E:\乒乓球动作识别\backend\weekly_report.py"),
    ]
    _head(ws4, 3, ["项目", "说明"])
    r = 4
    for k, v in lines:
        r = _body(ws4, r, [k, v], ["left", "left"])
    _widths(ws4, [14, 100])

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("组员周报_%s_%s.xlsx" % (start.isoformat(), end.isoformat()))
    saved = _save(wb, path)
    return saved, summary, labels, done


def update_cumulative(period_label, summary, out_dir):
    path = out_dir / "组员周报_累计.xlsx"
    if path.exists():
        try:
            wb = load_workbook(path)
        except Exception:
            wb = Workbook()
    else:
        wb = Workbook()
    ws = wb["累计"] if "累计" in wb.sheetnames else wb.create_sheet("累计", 0)
    if "Sheet" in wb.sheetnames and wb["Sheet"].max_row == 1:
        del wb["Sheet"]

    heads = ["周期", "账号", "本周新增", "其中生效", "其中已删/被替换",
             "涉及视频", "技术种数", "本周登录", "本周标完了", "最近一次标注"]
    old = []
    if ws.max_row >= 5:                 # 第 2 行是说明、第 4 行是表头，数据从第 5 行起
        for row in ws.iter_rows(min_row=5, values_only=True):
            if row and row[0] and str(row[0]) != period_label:
                old.append(list(row[:len(heads)]))
    old.extend([[period_label] + [s[h] for h in heads[1:]] for s in summary])

    def _n(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    old.sort(key=lambda x: (str(x[0]), -_n(x[2]), str(x[1])))

    ws.delete_rows(1, ws.max_row)
    _title(ws, "组员标注周报累计（每行一周，周期见第一列）", len(heads))
    _note(ws, "只累计组员账号的汇总；明细看每周单独的周报文件。", 2, len(heads))
    _head(ws, 4, heads)
    r = 5
    for row in old:
        r = _body(ws, r, row, ["left", "left"] + ["center"] * 7 + ["left"])
    _widths(ws, [30, 18, 11, 11, 16, 11, 10, 10, 11, 20])
    ws.freeze_panes = "A5"
    return _save(wb, path)


def main():
    ap = argparse.ArgumentParser(description="生成组员标注周报（只读，不改总表）")
    ap.add_argument("--end", help="周期结束日（周日），YYYY-MM-DD；默认最近一个周日")
    ap.add_argument("--start", help="周期开始日，YYYY-MM-DD；默认 end 往前 6 天（周一）")
    a = ap.parse_args()

    end = dt.date.fromisoformat(a.end) if a.end else _default_end()
    start = dt.date.fromisoformat(a.start) if a.start else end - dt.timedelta(days=6)
    if start > end:
        print("开始日期不能晚于结束日期")
        return 2
    start_s, end_s, label = _period(start, end)

    print("统计周期:", label)
    print("数据库:", DB)
    saved, summary, labels, done = build_weekly(
        start, end, start_s, end_s, label, Path(OUT_DIR))
    print("周报:", saved)
    print("组员 %d 人，标注 %d 条，标完了 %d 条"
          % (len(summary), len(labels), len(done)))
    for s in summary:
        print("  %-10s 新增 %-3d 生效 %-3d 删除 %-3d 登录 %d"
              % (s["账号"], s["本周新增"], s["其中生效"],
                 s["其中已删/被替换"], s["本周登录"]))
    cum = update_cumulative(label, summary, Path(OUT_DIR))
    print("累计表:", cum)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
