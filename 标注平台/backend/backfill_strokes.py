#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给已经分析过的视频补上「自动检出多少拍」。

`n_strokes` 是后加的列,存量视频都是空的。worker 从现在起会自己填,
这个脚本把历史数据补齐。只读 angles.csv,不重跑姿态分析,很快。

    python backend/backfill_strokes.py
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D
from stroke_features import read_angle_csv, infer_fps, find_contacts


def main():
    con = D.init()
    rows = con.execute(
        "SELECT id, orig_name, work_dir FROM videos"
        " WHERE status='processed' AND (n_strokes IS NULL OR n_strokes=0)"
    ).fetchall()
    print("待补 %d 个" % len(rows), flush=True)
    ok = bad = 0
    for r in rows:
        wd = r["work_dir"]
        if not wd or not os.path.isdir(wd):
            bad += 1
            continue
        ac = glob.glob(os.path.join(wd, "*_angles.csv"))
        if not ac:
            bad += 1
            continue
        try:
            cols = read_angle_csv(ac[0])
            n = len(find_contacts(cols["wrist_speed_px_s"], infer_fps(cols)))
        except Exception as e:
            print("   %s 读不了:%s" % (r["orig_name"][:34], str(e)[:44]), flush=True)
            bad += 1
            continue
        D.set_n_strokes(con, r["id"], n)
        ok += 1
    print("补上 %d 个,跳过 %d 个" % (ok, bad), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
