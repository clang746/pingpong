# -*- coding: utf-8 -*-
"""任务-055 · 把 /edge 页的握法标注导成**带日期的只读快照**（只读 DB，不写库）。

用户 11-18：握法考卷 = /edge 上的组员标注 + grip_truth.json（用户确认的 6 个视频）。
快照写到 <DATA_ROOT>//_labels_snapshot/edge_grip_<日期>.csv，写完置只读，并打印 md5。
"""
import csv
import datetime
import hashlib
import os
import sqlite3
from paths import DATA_ROOT

DB = DATA_ROOT + "/_wb_048/edge_labels.db"
OUTDIR = DATA_ROOT + "/_labels_snapshot"


def main():
    day = datetime.date.today().strftime("%Y%m%d")
    out = os.path.join(OUTDIR, "edge_grip_%s.csv" % day)
    c = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    rows = list(c.execute(
        "select video_id,person_no,grip,by_user,by_name,at from edge_grip "
        "where deleted_at is null order by video_id,person_no,at"))
    os.makedirs(OUTDIR, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "person_no", "grip", "by_user", "by_name", "at"])
        w.writerows(rows)
    os.chmod(out, 0o444)
    md5 = hashlib.md5(open(out, "rb").read()).hexdigest()
    print("写 %s：%d 条（只读）md5 %s" % (out, len(rows), md5))
    from collections import Counter
    print("  握法分布：", dict(Counter(r[2] for r in rows)))
    print("  视频数：", len({r[0] for r in rows}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
