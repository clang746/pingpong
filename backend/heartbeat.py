# -*- coding: utf-8 -*-
"""长跑任务的心跳:让外面能看出"活着还是卡住了"。

## 为什么需要

`auto_harvest` / `process_pending` 会跑几小时甚至几天。光看进程在不在
分不出三种情况:

    正常在跑        <- 心跳时间在更新
    卡死了          <- 进程在,但心跳几十分钟没动
    崩了/被杀       <- 进程没了,心跳停在崩溃那一刻

只看 `tasklist` 里有没有进程,前两种分不开 —— 而"卡住"是最需要人介入的。

## 用法

    import heartbeat
    hb = heartbeat.Beat("process_pending")
    hb.set(阶段="处理中", 进度="3/39", 当前="xxx.mp4")
    ...
    hb.done("完成:留用 12 片")

写的是 `DATA_ROOT/heartbeat/<名字>.json`,原子替换,读的一方永远看到完整内容。
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

try:
    import paths
    ROOT = os.path.join(paths.DATA_ROOT, "heartbeat")
except Exception:
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_heartbeat")

STALE_S = 900.0        # 超过这么久没更新,算"可能卡住了"


class Beat(object):
    def __init__(self, name):
        self.name = name
        self.path = os.path.join(ROOT, name + ".json")
        self.started = time.time()
        self.data = {"名字": name, "pid": os.getpid(),
                     "启动": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.set(阶段="启动")

    def set(self, **kw):
        self.data.update(kw)
        self.data["心跳"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.data["_ts"] = time.time()
        self.data["已运行秒"] = int(time.time() - self.started)
        try:
            os.makedirs(ROOT, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.path)      # 原子,读的一方不会看到半个文件
        except OSError:
            pass                            # 心跳写不进去不该影响主流程

    def done(self, msg=""):
        self.set(阶段="结束", 结果=msg)


def read_all():
    """→ [(名字, 数据, 状态)]。状态:在跑 / 可能卡住 / 已结束 / 进程没了"""
    out = []
    if not os.path.isdir(ROOT):
        return out
    for f in sorted(os.listdir(ROOT)):
        if not f.endswith(".json"):
            continue
        try:
            with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        age = time.time() - d.get("_ts", 0)
        if d.get("阶段") == "结束":
            st = "已结束"
        elif not _alive(d.get("pid")):
            st = "**进程没了**(心跳停在 %s)" % d.get("心跳", "?")
        elif age > STALE_S:
            st = "**可能卡住**(%.0f 分钟没动静)" % (age / 60)
        else:
            st = "在跑"
        out.append((d.get("名字", f[:-5]), d, st))
    return out


def _alive(pid):
    if not pid:
        return False
    if sys.platform.startswith("win"):
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        ctypes.windll.kernel32.CloseHandle(h)
        return True
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = read_all()
    if not rows:
        print("没有心跳记录")
    for name, d, st in rows:
        print("%-18s %-28s %s" % (name, st, d.get("阶段", "")))
        for k in ("进度", "当前", "结果"):
            if d.get(k):
                print("    %s: %s" % (k, d[k]))
