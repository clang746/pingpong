#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把**已经下载在盘上、但还没筛选**的候选跑完剪辑并入库。

## 为什么需要它

`auto_harvest` 的循环是"搜索 → 下载 → 筛选 → 入库",它只处理**新搜到的**。
但盘上会攒下一批下载好却没筛的原片,来源有两种:

  - 下载完成、`condense` 那一步崩了(本项目遇到过:同时跑三个 GPU 任务导致
    内存耗尽,`cv2` 连 2.7MB 都分配不出来)
  - yt-dlp 分开下视频流和音频流,**合并那步**失败,留下纯视频流残片。
    这些残片其实完全可用 —— 姿态分析从头到尾不用音轨。

重新下载一遍要几个 G 的流量和时间,而文件就在盘上。这个脚本把它们捡回来。

## 用法

    python backend/process_pending.py            # 跑全部待处理
    python backend/process_pending.py --limit 5  # 先试几个
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import auto_harvest as AH
import db as D
import gpu_lock
import heartbeat
import import_trial as IT


def main():
    ap = argparse.ArgumentParser(description="处理已下载但未筛选的候选")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全部")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-ram-gb", type=float, default=2.5)
    ap.add_argument("--watch", action="store_true",
                    help="队列清空后不退出,隔一阵再看有没有新素材(无人值守用)")
    ap.add_argument("--interval", type=int, default=300, help="--watch 的间隔秒数")
    a = ap.parse_args()

    import shot_split as S
    con = D.init()
    ct = IT.tdb()
    out_dir = os.path.join(IT.TRIAL_ROOT, "condensed")
    os.makedirs(out_dir, exist_ok=True)

    hb = heartbeat.Beat("process_pending")
    n_keep = n_drop = n_clip = 0
    while True:
        rows = [r for r in ct.execute(
            "SELECT local_path, title FROM candidates"
            " WHERE reason IS NULL AND local_path IS NOT NULL")
            if os.path.exists(r["local_path"])]
        if a.limit:
            rows = rows[:a.limit]
        print("待处理 %d 个已下载的原片" % len(rows), flush=True)
        hb.set(阶段="开始一轮", 进度="0/%d" % len(rows))
        if not rows:
            if not a.watch:
                break
            hb.set(阶段="队列空,等新素材")
            print("队列空,%d 秒后再看。" % a.interval, flush=True)
            time.sleep(a.interval)
            continue
        k, d_, c = _run_round(rows, a, S, con, ct, out_dir, hb)
        # **必须累加返回值。** 之前 _run_round 里的计数是局部的,
        # 外层那份永远是 0 —— 最后会打印"留用 0 片"这种假汇总。
        n_keep += k; n_drop += d_; n_clip += c
        if not a.watch:
            break
        hb.set(阶段="一轮结束,等新素材")
        time.sleep(a.interval)
    hb.done("留用 %d 片 / 废弃 %d 片 / 产出 %d 段" % (n_keep, n_drop, n_clip))
    print()
    print("完成:留用 %d 片 / 废弃 %d 片 / 产出 %d 个片段"
          % (n_keep, n_drop, n_clip), flush=True)
    return 0


def _run_round(rows, a, S, con, ct, out_dir, hb):
    """跑一轮队列。抽出来是为了让 --watch 能反复调用。"""
    n_keep = n_drop = n_clip = 0
    for i, r in enumerate(rows, 1):
        src = r["local_path"]
        # **内存闸已让位给 GPU 锁。**
        # 原来在这里等内存,但顺序错了:内存闸挡的是"现在内存不够",
        # 而拿不到锁的时候本来就该等 —— 结果变成"等内存等到超时退出",
        # 根本走不到锁那一步。现在改成:锁在 condense 那里拿(自然串行),
        # 拿到锁时别的重活已经放手,内存本来就是空的。
        # wait_for_ram 保留在 auto_harvest 里当第二道保险。
        title = (r["title"] or os.path.basename(src))[:56]
        hb.set(阶段="处理中", 进度="%d/%d" % (i, len(rows)), 当前=title)
        print("[%d/%d] %s" % (i, len(rows), title), flush=True)
        stem = os.path.splitext(os.path.basename(src))[0]
        # **崩了 ≠ 判废,这两件事必须分开。**
        # 第一版把异常也当成"废弃":写死 reason 再 `os.remove(src)` 删原片。
        # 那么一次内存不足就会把刚扶正回来的 1.9G 素材全部删掉,而且因为
        # reason 已写,永远不会再被处理。**临时故障不能造成永久删除。**
        crashed = False
        try:
            # strict=True:这是网上爬的素材,可以宁可错杀
            #(素材免费可再爬;用户上传走 worker.auto_condense 的宽松模式)
            # 持 GPU 锁 —— 详见 backend/gpu_lock.py。
            # 内存闸(wait_for_ram)只挡住"现在内存不够",挡不住
            # "另一个任务马上要占内存";锁才是根本办法。
            with gpu_lock.hold("process_pending"):
                outs, err = S.condense(src, os.path.join(out_dir, "ok_" + stem),
                                       device=a.device, verbose=False,
                                       strict=True)
        except Exception as e:
            outs, err, crashed = [], "出错:" + str(e)[:90], True
        if crashed:
            n_drop += 1
            print("    处理出错(原片保留,候选仍在队列,下次重跑):%s" % err, flush=True)
            continue                 # 不写 reason、不删文件
        if outs:
            n_keep += 1
            n_clip += len(outs)
            secs = sum(st["有效总时长"] for _, st in outs)
            print("    留用 %d 个机位 / %.0fs,入库" % (len(outs), secs), flush=True)
            AH._accept(con, ct, outs)
        else:
            n_drop += 1
            print("    废弃:%s" % err, flush=True)
            try:
                os.remove(src)      # 这是**判定**出来的废弃,原片留着只占地方
            except OSError:
                pass
        ct.execute("UPDATE candidates SET reason=? WHERE local_path=?",
                   (("留用%d机位" % len(outs)) if outs else str(err)[:150], src))
        ct.commit()
    return n_keep, n_drop, n_clip


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
