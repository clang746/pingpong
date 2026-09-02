#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剪辑判据的累积回归集:每次改判据,都在**全部历史样本**上重跑。

## 为什么要这个

判据是一轮一轮调出来的,每轮都可能修好一个、弄坏另一个。今天就发生过:

  - 腕速门槛提到 1.20,讲解片全清 —— 但砍掉了真对打(召回 262s -> 30s)
  - 球飞判据接进来,召回涨了 —— 但画中画教学片从废弃变成留 125s
  - 停用人高规则,召回涨 70% —— 判定没变差

**只看新样本会一直来回摆。** 所以每轮把新抽的样本连同人工判定一起
存进 `clips.json`,以后每次改判据都跑全集。

## 用法

    python analysis/clip_regression.py                 # 跑全集
    python analysis/clip_regression.py --add 路径 好    # 加一个样本
    python analysis/clip_regression.py --list          # 看有哪些样本

## 判定口径

人工判定只有两档:

    好 = 里面有真正的对打/多球,值得进标注队列
    坏 = 讲解、空挥、动画、合成画面等,进了队列就是浪费标注人力

判据的目标:**好的必须留下(召回优先,用户要求"不能减掉真对打"),
坏的尽量废弃**。所以报表里好素材误杀算重错,坏素材漏网算轻错。
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

STORE = os.path.join(HERE, "clip_regression.json")


def load():
    if not os.path.exists(STORE):
        return []
    with open(STORE, encoding="utf-8") as f:
        return json.load(f)


def save(items):
    with open(STORE, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)


def cmd_add(path, verdict, note=""):
    items = load()
    path = os.path.abspath(path)
    for it in items:
        if os.path.abspath(it["path"]) == path:
            it["verdict"] = verdict
            it["note"] = note or it.get("note", "")
            save(items)
            print("已更新:%s -> %s" % (os.path.basename(path), verdict))
            return 0
    items.append({"path": path, "verdict": verdict, "note": note,
                  "added": time.strftime("%Y-%m-%d")})
    save(items)
    print("已加入:%s (%s) 共 %d 个样本"
          % (os.path.basename(path), verdict, len(items)))
    return 0


def cmd_list():
    items = load()
    print("回归集共 %d 个样本" % len(items))
    for it in items:
        ok = "在" if os.path.exists(it["path"]) else "**文件不在**"
        print("  %-4s %-34s %-4s %s"
              % (it["verdict"], os.path.basename(it["path"])[:34], ok,
                 it.get("note", "")[:30]))
    return 0


def cmd_run(device, strict, only):
    import shot_split as S
    items = load()
    if only:
        items = [it for it in items if only in it["path"]]
    if not items:
        print("回归集是空的。先用 --add 加样本。")
        return 1
    print("判据: 腕速>=%.2f 板/秒>=%.2f 球飞肯定>=%.1f(链长>=%d) "
          "两人>=%.0f%% 动画零梯度>=%.0f%%"
          % (S.SWING_SPEED_MIN, S.SWING_PEAKS_PER_S, S.BALL_FLIGHT_CONFIRM,
             S._FLIGHT_MIN_LEN, 100 * S.TWO_PERSON_MIN_RATE,
             100 * S.ANIM_ZERO_GRAD_MAX))
    print("strict=%s,%d 个样本" % (strict, len(items)))
    print()
    out_dir = os.path.join(os.path.dirname(STORE), "_regress_out")
    os.makedirs(out_dir, exist_ok=True)
    n_ok = n_kill = n_leak = n_crash = 0
    rows = []
    for it in items:
        p = it["path"]
        name = os.path.basename(p)[:30]
        if not os.path.exists(p):
            print("%-32s 文件不在,跳过" % name)
            continue
        t = time.time()
        crashed = False
        try:
            outs, err = S.condense(
                p, os.path.join(out_dir, "r_" + os.path.splitext(name)[0]),
                device=device, verbose=False, strict=strict)
        except Exception as e:
            outs, err, crashed = [], str(e)[:60], True
        secs = sum(st["有效总时长"] for _, st in outs) if outs else 0.0
        el = time.time() - t
        if crashed:
            # **崩溃不是判废。** 不然内存不足会让回归全绿。
            mark, n_crash = "崩溃", n_crash + 1
        elif it["verdict"] == "好":
            if outs:
                mark, n_ok = "对", n_ok + 1
            else:
                mark, n_kill = "**误杀好素材**", n_kill + 1
        else:
            if outs:
                mark, n_leak = "漏网", n_leak + 1
            else:
                mark, n_ok = "对", n_ok + 1
        rows.append((name, it["verdict"], secs, mark, el))
        print("%-32s %-4s 留 %6.0fs  %-14s (%3.0fs)"
              % (name, it["verdict"], secs, mark, el))
    print()
    print("=" * 62)
    good = [r for r in rows if r[1] == "好"]
    print("判对 %d | **误杀好素材 %d**(重错) | 漏网坏素材 %d(轻错) | 崩溃 %d"
          % (n_ok, n_kill, n_leak, n_crash))
    if good:
        print("好素材留下的总时长 %.0fs(越大越好,用户要求不能减掉真对打)"
              % sum(r[2] for r in good))
    return 0 if n_kill == 0 and n_crash == 0 else 1


def main():
    ap = argparse.ArgumentParser(description="剪辑判据累积回归集")
    ap.add_argument("--add", nargs=2, metavar=("路径", "好/坏"))
    ap.add_argument("--note", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lenient", action="store_true",
                    help="按用户上传的宽松模式跑(strict=False)")
    ap.add_argument("--only", default="", help="只跑路径里含这个串的样本")
    a = ap.parse_args()
    if a.add:
        return cmd_add(a.add[0], a.add[1], a.note)
    if a.list:
        return cmd_list()
    return cmd_run(a.device, not a.lenient, a.only)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
