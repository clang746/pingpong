# -*- coding: utf-8 -*-
"""体检:哪些视频其实打不开、上面还挂着多少标注。

    python analysis/check_video_files.py              # 只读查真库
    python analysis/check_video_files.py --db <路径>   # 查别的库(副本)
    python analysis/check_video_files.py --csv out.csv # 顺手导一份

**只读**:用 `file:...?mode=ro` 连,不 import backend/db.py(那会给库装触发器)。

为什么要单独一个脚本:2026-10-30 排查发现两类"看着能标、其实打不开"的视频 ——
`stored_path` 指向目录(223–230,8 段,上面压着 131 条标注)、`duration` 为空
的补导空壳(261–271,11 段)。这两类在页面上都显示成正常条目,只有真去点
才会发现是黑屏。以后每次大改数据之后跑一次,比等人报"点不开"快。

判定口径和页面一致(见 backend/server.py 的 playable / ready):
    能标   = stored_path 是文件 且 duration 有值
    打不开 = stored_path 不是文件(丢了 / 指向目录)
    没处理完 = 文件在,但 duration 为空
"""
import argparse
import csv
import os
import sqlite3
import sys
from paths import DATA_ROOT

DEFAULT_DB = os.environ.get("PINGPONG_DB") or DATA_ROOT + "/platform\pingpong.db"


def ro(path):
    """只读连接。路径里的反斜杠要换成正斜杠,否则 sqlite 的 URI 认不出来。"""
    return sqlite3.connect("file:%s?mode=ro" % path.replace("\\", "/"), uri=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    if not os.path.exists(a.db):
        print("库不存在:%s" % a.db)
        return 1

    con = ro(a.db)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT v.id, v.orig_name, v.stored_path, v.duration, v.status,"
        " (SELECT COUNT(*) FROM labels l WHERE l.video_id=v.id"
        "   AND l.deleted_at IS NULL) n_live,"
        " (SELECT MAX(l.created_at) FROM labels l WHERE l.video_id=v.id"
        "   AND l.deleted_at IS NULL) last_at"
        " FROM videos v WHERE v.status='processed' ORDER BY v.id").fetchall()

    bad = []
    n_ok = 0
    for r in rows:
        p = r["stored_path"]
        if not p or not os.path.isfile(p):
            kind = "指向目录" if (p and os.path.isdir(p)) else "源文件不存在"
            bad.append((r, kind))
        elif not (r["duration"] or 0):
            bad.append((r, "没处理完（duration 为空）"))
        else:
            n_ok += 1

    print("库:%s" % a.db)
    print("已处理视频 %d 段:能标 %d，打不开 %d 段" % (len(rows), n_ok, len(bad)))
    print()

    if not bad:
        print("没有打不开的视频。")
        return 0

    print("%-5s %-44s %-22s %6s %s" % ("编号", "文件名", "问题", "标注", "最后一条标注"))
    print("-" * 108)
    for r, kind in bad:
        print("%-5s %-44s %-22s %5s %s" % (
            r["id"], (r["orig_name"] or "")[:44], kind,
            r["n_live"], r["last_at"] or "-"))
    print("-" * 108)
    tot = sum(r["n_live"] for r, _ in bad)
    print("合计:%d 段打不开，上面挂着 %d 条生效标注" % (len(bad), tot))

    by_kind = {}
    for r, kind in bad:
        by_kind.setdefault(kind, [0, 0])
        by_kind[kind][0] += 1
        by_kind[kind][1] += r["n_live"]
    print()
    for kind, (n, nl) in sorted(by_kind.items(), key=lambda x: -x[1][1]):
        print("  %-22s %3d 段，%3d 条标注" % (kind, n, nl))

    if a.csv:
        with open(a.csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["编号", "文件名", "问题", "stored_path", "时长",
                        "生效标注数", "最后一条标注"])
            for r, kind in bad:
                w.writerow([r["id"], r["orig_name"], kind, r["stored_path"],
                            r["duration"], r["n_live"], r["last_at"]])
        print("\n已导出:%s" % a.csv)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
