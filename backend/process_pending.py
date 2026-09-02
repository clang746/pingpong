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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import auto_harvest as AH
import db as D
import import_trial as IT


def main():
    ap = argparse.ArgumentParser(description="处理已下载但未筛选的候选")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全部")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-ram-gb", type=float, default=2.5)
    a = ap.parse_args()

    import shot_split as S
    con = D.init()
    ct = IT.tdb()
    out_dir = os.path.join(IT.TRIAL_ROOT, "condensed")
    os.makedirs(out_dir, exist_ok=True)

    rows = [r for r in ct.execute(
        "SELECT local_path, title FROM candidates"
        " WHERE reason IS NULL AND local_path IS NOT NULL")
        if os.path.exists(r["local_path"])]
    if a.limit:
        rows = rows[:a.limit]
    print("待处理 %d 个已下载的原片" % len(rows), flush=True)

    n_keep = n_drop = n_clip = 0
    for i, r in enumerate(rows, 1):
        src = r["local_path"]
        # 内存不够就等 worker 让出来,别再撞 OOM。
        # **等超时要 break 不能 continue** —— continue 会让 39 个候选各等一小时,
        # 合计 39 小时空转。候选没被打 reason,下次重跑还在队列里,不丢东西。
        if not AH.wait_for_ram(a.min_free_ram_gb):
            print("内存长时间不够,先退出。等 worker 清完积压再重跑本脚本。",
                  flush=True)
            break
        print("[%d/%d] %s" % (i, len(rows), (r["title"] or os.path.basename(src))[:56]),
              flush=True)
        stem = os.path.splitext(os.path.basename(src))[0]
        # **崩了 ≠ 判废,这两件事必须分开。**
        # 第一版把异常也当成"废弃":写死 reason 再 `os.remove(src)` 删原片。
        # 那么一次内存不足就会把刚扶正回来的 1.9G 素材全部删掉,而且因为
        # reason 已写,永远不会再被处理。**临时故障不能造成永久删除。**
        crashed = False
        try:
            outs, err = S.condense(src, os.path.join(out_dir, "ok_" + stem),
                                   device=a.device, verbose=False)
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
    print()
    print("完成:留用 %d 片 / 废弃 %d 片 / 产出 %d 个片段"
          % (n_keep, n_drop, n_clip), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
