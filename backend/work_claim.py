#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多会话协作:开工前登记你要改哪些文件,别人就不会撞上来。

## 为什么需要

用户会同时开多个 Claude 会话/fork 干活。今天已经出过两次事:

  1. 一个 fork 在 label_ui.html 里引入了**致命语法错误**(confirm 字符串
     跨行没闭合),导致标注台**整页脚本不执行** —— 界面看着正常,什么都点不动。
  2. 一个 fork 的 `git add -A` 把另一个会话**正在写、还没提交**的文件
     一起提交了,提交信息里完全没提这些文件。

**光写"大家注意别撞车"的文档不够** —— 今天这两次都不是故意的,是不知道。
所以要有个能查的登记表。

## 用法(开工前必做)

    python backend/work_claim.py list                 # 先看别人在改什么
    python backend/work_claim.py claim analysis/ backend/ --who 判据组 \\
        --why "调剪辑判据和回归"
    ...干活...
    python backend/work_claim.py release --who 判据组

登记的是**路径前缀**,所以 `analysis/` 会盖住 analysis 下所有文件。

## 撞车了怎么办

`claim` 发现冲突会**列出对方是谁、在干什么、多久没动静**,然后让你自己决定:
  - 对方还活着 -> 换个文件干,或者等
  - 对方进程已经没了 -> 加 --force 接管

**不会硬性阻止** —— 硬拦会让人绕过去。目标是让冲突**看得见**。
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

try:
    import paths
    STORE = os.path.join(paths.DATA_ROOT, "work_claims.json")
except Exception:
    STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "_work_claims.json")

# **不用 PID 判活。** 登记是命令行干的,命令跑完进程就没了 ——
# 拿 PID 判断的话每条登记都立刻显示"已退出",完全没用。
# 跨会话协作本来也追踪不到对方 Claude 会话的存活。
# 改成:按时间过期 + 干完显式 release。默认 6 小时,够一次连续工作。
STALE_S = 6 * 3600.0


# (原来这里有个 _alive():按 PID 判活。对命令行登记没意义,已删。)

def _load():
    try:
        with open(STORE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save(items):
    try:
        os.makedirs(os.path.dirname(STORE), exist_ok=True)
        tmp = STORE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=1)
        os.replace(tmp, STORE)      # 原子,别人不会读到半个文件
    except OSError:
        pass


def _norm(p):
    return p.replace("\\", "/").strip().lstrip("./")


def _overlap(a, b):
    """两个路径前缀有没有重叠。"""
    a, b = _norm(a), _norm(b)
    return a.startswith(b) or b.startswith(a)


def _state(c):
    age = (time.time() - c.get("_ts", 0)) / 3600.0
    if age < 1:
        return "%.0f 分钟前登记" % (age * 60)
    if age * 3600 > STALE_S:
        return "**%.1f 小时前登记,可能忘了 release**" % age
    return "%.1f 小时前登记" % age


def cmd_list():
    items = _load()
    live = [c for c in items if time.time() - c.get("_ts", 0) < STALE_S]
    if not live:
        print("现在没人登记在改任何文件。")
        return 0
    print("当前登记(%d 条):" % len(live))
    for c in live:
        print("  [%s] %s" % (c.get("who", "?"), _state(c)))
        print("      在改: %s" % "、".join(c.get("paths", [])))
        if c.get("why"):
            print("      为了: %s" % c["why"])
        print("      登记于 %s  pid %s" % (c.get("at", "?"), c.get("pid")))
    return 0


def cmd_claim(paths_, who, why, force):
    items = [c for c in _load() if time.time() - c.get("_ts", 0) < STALE_S]
    items = [c for c in items if c.get("who") != who]      # 自己的旧登记换掉
    hits = []
    for c in items:
        for p in paths_:
            if any(_overlap(p, q) for q in c.get("paths", [])):
                hits.append((c, p))
                break
    if hits and not force:
        print("**撞车了。** 这些路径别人已经登记:")
        for c, p in hits:
            print("   %s  被 [%s] 占着(%s)" % (p, c.get("who"), _state(c)))
            if c.get("why"):
                print("      对方在做: %s" % c["why"])
        print()
        print("怎么办:")
        print("   刚登记不久   -> 换个文件干,或者去问问对方")
        print("   很久没动静了 -> 加 --force 接管(对方多半忘了 release)")
        return 1
    items.append({"who": who, "paths": [_norm(p) for p in paths_],
                  "why": why, "pid": os.getpid(),
                  "at": time.strftime("%Y-%m-%d %H:%M:%S"), "_ts": time.time()})
    _save(items)
    print("已登记 [%s]:%s" % (who, "、".join(paths_)))
    if why:
        print("  为了: %s" % why)
    return 0


def cmd_release(who):
    items = _load()
    n = len(items)
    items = [c for c in items if c.get("who") != who]
    _save(items)
    print("已撤销 [%s] 的登记(%d 条)" % (who, n - len(items)))
    return 0


def main():
    ap = argparse.ArgumentParser(description="多会话协作:登记你在改哪些文件")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", help="看别人在改什么")
    c = sub.add_parser("claim", help="登记你要改的路径")
    c.add_argument("paths", nargs="+")
    c.add_argument("--who", required=True, help="你是谁(比如 判据组/前端组)")
    c.add_argument("--why", default="", help="在做什么")
    c.add_argument("--force", action="store_true", help="对方已退出时强行接管")
    r = sub.add_parser("release", help="干完了,撤销登记")
    r.add_argument("--who", required=True)
    a = ap.parse_args()
    if a.cmd == "claim":
        return cmd_claim(a.paths, a.who, a.why, a.force)
    if a.cmd == "release":
        return cmd_release(a.who)
    return cmd_list()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
