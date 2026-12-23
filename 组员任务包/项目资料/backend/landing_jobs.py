#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""算落点并存进平台数据库。

## 只算**人工确认过球台**的场次

落点全靠球台的单应变换。落点组扫了 100 个视频,自动检测报「找到」69 个,
从里面抽 6 个逐帧核对 **6 个全是错的**,其中两个的置信分数还是满分 ——
那三个分数和对错无关,不能拿来当门槛。

所以这里的规矩很硬:

    只处理 table_calib.src = 'human' 的场次;
    调完 analyze 之后**再确认一次**它用的确实是人工标定,
    不是的话直接跳过并记原因。

第二道确认不是多余的:`ball_landing.table_for()` 找不到人工角点时会
**静默回退到自动检测**,那正是我们要挡的东西。回退发生在库里,
这边看不见,所以要在返回值上核对。

## 球台角点为什么要来回搬一次

平台按**场次**存角点(session_key 就是同一机位,标一次管一整批),
而 `ball_landing` 按**视频文件名**从 table_corners.json 读。
所以算之前把这个场次的角点写进那个 json 的对应文件名下。
**只搬 human 的**,自动的一律不搬 —— 搬过去就分不出来源了。

用法:
    python backend/landing_jobs.py                # 所有已标定场次里还没算的
    python backend/landing_jobs.py --all          # 连算过的也重算
    python backend/landing_jobs.py --session KEY  # 只算一个场次
    python backend/landing_jobs.py --dry          # 只看会算哪些,不写库
"""

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

import db as D  # noqa: E402

MAX_FRAMES = 60000      # 够覆盖十几分钟;analyze 内部分块读,不会一次吃满内存


def _sync_corners(video_path, calib):
    """把这个场次的人工角点写进 ball_landing 的 json(按文件名索引)。

    **只在 src=='human' 时调用。** 那个 json 没有来源字段,自动检测的角点
    一旦写进去,后面谁也分不出它是人点的还是机器猜的。
    """
    import ball_landing as BL
    BL.save_corners(video_path, calib["corners"], bool(calib["flip"]))


def compute_one(con, v, dry=False):
    """算一个视频的落点并存库。→ (落点数, "") 或 (None, 不算的原因)

    **批量任务和 worker 共用这一个函数。** 两边各写一遍的话,
    "只认人工标定"这道闸早晚会在其中一边被漏掉 —— 而漏掉的后果不是报错,
    是悄悄把自动检测的球台当成人工确认过的用(抽查 6 个全错的那种)。

    `v` 是 videos 表的一行(要有 id / stored_path / session_key)。
    """
    import ball_landing as BL

    path = v["stored_path"]
    if not path or not os.path.exists(path):
        return None, "文件不在"
    calib = D.get_calib(con, v["session_key"])
    if not calib or calib["src"] != "human":
        return None, "这个场次还没人工标定球台"
    _sync_corners(path, calib)
    try:
        res = BL.analyze(path, max_frames=MAX_FRAMES)
    except Exception as e:
        return None, "出错:" + str(e)[:60]
    # **第二道确认。** table_for 找不到人工角点会静默回退到自动检测,
    # 那正是要挡的东西 —— 回退发生在库里,只能在返回值上核对。
    if res.get("table_src") != "人工标定":
        return None, "跳过:球台来源是「%s」而不是人工标定" % res.get("table_src")
    if not res.get("ok"):
        # 算不出就**不写行**。写零行会让"没测出来"和"落在原点"分不开。
        return None, "没落点:" + (res.get("why") or "")[:52]
    n = len(res["landings"])
    if not dry:
        D.save_landings(con, v["id"], res["landings"])
    return n, ""


def run(session=None, redo=False, dry=False, verbose=True):
    try:
        import heartbeat
        hb = heartbeat.Beat("landing")
    except Exception:
        hb = None

    con = D.connect()
    import ball_landing as BL

    q = ("SELECT v.* FROM videos v JOIN table_calib c"
         " ON c.session_key = v.session_key"
         " WHERE v.status='processed' AND c.src='human'")
    p = []
    if session:
        q += " AND v.session_key=?"
        p.append(session)
    vids = con.execute(q + " ORDER BY v.session_key, v.id", p).fetchall()

    todo = []
    for v in vids:
        if not redo:
            n = con.execute("SELECT COUNT(*) c FROM landings WHERE video_id=?",
                            (v["id"],)).fetchone()["c"]
            if n:
                continue
        todo.append(v)

    if verbose:
        print("已人工标定的场次里,待算 %d 个视频%s"
              % (len(todo), "(--dry,不写库)" if dry else ""))
    if hb:
        hb.set(阶段="开始", 进度="0/%d" % len(todo))

    ok = skip = 0
    for i, v in enumerate(todo):
        name = (v["orig_name"] or "")[:34]
        if hb:
            hb.set(阶段="算落点", 进度="%d/%d" % (i + 1, len(todo)), 当前=name)
        t0 = time.time()
        got, why = compute_one(con, v, dry=dry)
        if got is None:
            skip += 1
            if verbose:
                print("  #%-4s %-34s %s" % (v["id"], name, why))
            continue
        ok += 1
        if verbose:
            print("  #%-4s %-34s %d 个落点  (%.0fs)"
                  % (v["id"], name, got, time.time() - t0))
    if verbose:
        print("\n算出 %d 个视频,跳过 %d 个" % (ok, skip))
    if hb:
        hb.done("算出 %d 个 / 跳过 %d 个" % (ok, skip))
    return ok, skip


def main():
    ap = argparse.ArgumentParser(description="算落点(只算人工标定过球台的场次)")
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true", help="连算过的也重算")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    run(session=a.session, redo=a.all, dry=a.dry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
