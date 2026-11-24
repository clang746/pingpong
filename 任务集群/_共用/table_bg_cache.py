# -*- coding: utf-8 -*-
"""球台标定页的背景帧,提前一次性算好。

标定页(/table)每打开一个场次,服务器要读 25 帧取中位数合成背景帧,
第一次要等好几秒;标几十个场次就是一直在等。这里把它们**提前算好**,
放进服务器本来就用的缓存位置,页面打开时直接读文件。

**和服务器 /api/table/bg/{vid} 必须完全一致**,不然页面上点的角就对不上:
  - 同一个合成函数 table_detect.background
  - 同一个参考视频:每个场次 status='processed' 里 id 最小的那个
  - 同一个位置:库所在目录下的 table_bg/<视频id>.jpg

只读库;已经有的不重算(加 --force 才重算)。纯 CPU,不用拿显卡锁。
先算有组员标注的场次,再算其余的。

用法:
  python analysis/table_bg_cache.py            # 有标注的 + 其余全部
  python analysis/table_bg_cache.py --labeled  # 只算有标注的
"""
import argparse
import os
import sqlite3
import sys
import time

import cv2
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table_detect as TD  # noqa: E402

DB = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform\pingpong.db")
CACHE = os.path.join(os.path.dirname(DB), "table_bg")


def ref_videos(con):
    """→ [(场次, 参考视频id, 文件路径, 标注数)],有标注的排前面"""
    rows = con.execute(
        "SELECT session_key sk, MIN(id) vid FROM videos"
        " WHERE status='processed' AND session_key IS NOT NULL"
        " GROUP BY session_key").fetchall()
    nlab = dict(con.execute(
        "SELECT v.session_key, COUNT(*) FROM labels l JOIN videos v"
        " ON v.id=l.video_id WHERE l.deleted_at IS NULL"
        " GROUP BY v.session_key").fetchall())
    out = []
    for sk, vid in rows:
        p = con.execute("SELECT stored_path FROM videos WHERE id=?",
                        (vid,)).fetchone()[0]
        out.append((sk, vid, p, nlab.get(sk, 0)))
    out.sort(key=lambda r: (-r[3], r[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", action="store_true", help="只算有组员标注的场次")
    ap.add_argument("--force", action="store_true", help="已有的也重算")
    a = ap.parse_args()

    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    todo = ref_videos(con)
    con.close()
    if a.labeled:
        todo = [r for r in todo if r[3] > 0]
    os.makedirs(CACHE, exist_ok=True)

    done = have = bad = 0
    t0 = time.time()
    for k, (sk, vid, path, n) in enumerate(todo, 1):
        fp = os.path.join(CACHE, "%d.jpg" % vid)
        if os.path.exists(fp) and not a.force:
            have += 1
            continue
        # 和服务器一样:路径必须是文件(有的指向分析目录,见 server.api_videos)
        if not path or not os.path.isfile(path):
            print("  [%d/%d] %s:视频文件不在,跳过" % (k, len(todo), sk))
            bad += 1
            continue
        try:
            bg = TD.background(path)
        except Exception as e:                  # 一个坏视频不能让整批停下
            bg = None
            print("  [%d/%d] %s:读视频出错 %s" % (k, len(todo), sk, e))
        if bg is None:
            bad += 1
            continue
        # 先写临时文件再换名:服务器可能正好在读这个文件,不能让它读到半张图
        tmp = os.path.join(CACHE, "%d.tmp.jpg" % vid)
        cv2.imwrite(tmp, bg)
        os.replace(tmp, fp)
        done += 1
        print("  [%d/%d] %s(%d 条标注)→ %d.jpg" % (k, len(todo), sk, n, vid),
              flush=True)
    print("算好 %d 个,原来就有 %d 个,做不了 %d 个,用时 %.0f 秒"
          % (done, have, bad, time.time() - t0))


if __name__ == "__main__":
    main()
