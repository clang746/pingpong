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
# 超过这么久没动,就不是"刚崩了"而是"早就不跑了" —— 两者对人的要求不同
OLD_S = 3 * 86400.0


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
            # **"刚崩了"和"早就不跑了"要分开说。** 两者都是"进程不在",
            # 但一个要人马上去看,另一个是正常状态(那个任务已经停用了)。
            # 混在一起报,人会习惯性忽略这一行 —— 真崩的时候也就看不见了。
            # (auto_harvest 的心跳停在 2026-09-04,天天报"进程没了",
            #  看的人早就当噪声了。)
            if age > OLD_S:
                st = "早就不跑了(上次 %s,已经 %d 天没动)" % (
                    d.get("心跳", "?"), int(age // 86400))
            else:
                st = "**进程没了**(心跳停在 %s)" % d.get("心跳", "?")
        elif age > STALE_S:
            # **光看"多久没更新"分不出卡死和被拖慢。** 实测遇到过:
            # process_pending 157 分钟没更新心跳,但 CPU 满负荷 —— 它是被
            # 另外两个任务抢资源拖慢的,不是卡住;而 auto_harvest 23 分钟
            # 没动静且 **CPU 为 0**,那才是真挂了(yt-dlp 下载不返回)。
            # 处理方式完全不同:前者等就行,后者要杀掉重启。
            cpu = _cpu_busy(d.get("pid"))
            if cpu is None:
                st = "**可能卡住**(%.0f 分钟没动静,CPU 测不到)" % (age / 60)
            elif cpu:
                st = "在跑但慢(%.0f 分钟没更新心跳,但 CPU 在忙)" % (age / 60)
            else:
                st = "**卡死**(%.0f 分钟没动静,CPU 为 0)" % (age / 60)
        else:
            st = "在跑"
        out.append((d.get("名字", f[:-5]), d, st))
    return out


def alerts(rows=None, stale_s=STALE_S):
    """要人马上看一眼的项。→ [(级别, 一句话)],级别 "bad" / "warn"

    任务-005 要的两件事都在这儿判:

      1. **心跳多久没更新** —— 进程卡死或被杀(和 read_all 同一套判断)。
      2. **单个任务处理了多久** —— 这一条不能只靠"多久没更新":worker 处理
         视频时每 20 秒跳一次心跳,心跳一直是新的,但视频可能已经卡在
         onnxruntime 里一小时了。所以看它自己报的「当前视频秒」有没有超过
         「当前视频上限秒」。

    **不报的两种**(2026-10-30 核对退回时补的,理由见下面各处注释):
    「早就不跑了」的任务(停用的 auto_harvest)一条都不报;「在跑但慢」
    (CPU 在忙)最多 warn —— 报成红字等于把真卡死淹掉。
    """
    if rows is None:
        rows = read_all()
    out = []
    for name, d, st in rows:
        if d.get("阶段") == "结束":
            continue
        age = time.time() - d.get("_ts", 0)
        # 1) **早就停用的任务一律不报。** read_all 特意把 auto_harvest 这种
        #    "停在两个月前、任务本身已经不要了"和"刚崩了"分开说,就是为了
        #    别天天报;这里再按 age 重判一遍,等于把那份区分抹掉 —— 结果
        #    status.py 和管理台每次打开都一片红字,人很快就学会无视它,
        #    真卡死那天也就看不见了。(2026-10-30 核对时抓到的就是这个)
        if "早就不跑了" in st:
            continue
        # 2) 进程没了 / 真卡死(CPU 为 0):急,马上要人
        if "进程没了" in st or "卡死" in st:
            out.append(("bad", "%s:%s" % (name, st)))
            continue
        # 3) 心跳停了但 CPU 测不到:只能说"可能",别喊得跟真卡死一样响
        if "可能卡住" in st:
            out.append(("warn", "%s:%s" % (name, st)))
        # 4) 在跑但慢(CPU 在忙):**和卡死是两回事,等就行。** read_all 用它
        #    区分"被别的任务抢了资源"和"真挂了";这里最多提一句,不能报红。
        elif "在跑但慢" in st:
            out.append(("warn", "%s:%s —— 不是卡死,先等着" % (name, st)))
        elif age > stale_s:
            out.append(("bad", "%s:心跳已经 %.0f 分钟没更新(最后一次 %s)"
                        % (name, age / 60.0, d.get("心跳", "?"))))
        try:
            sec = float(d.get("当前视频秒") or 0)
            lim = float(d.get("当前视频上限秒") or 0)
        except (TypeError, ValueError):
            sec, lim = 0, 0
        if d.get("阶段") == "处理中" and lim > 0 and sec >= lim:
            out.append(("bad", "%s:%s 已经处理了 %.0f 分钟(上限 %.0f 分钟),可能卡住了"
                        % (name, d.get("当前", "?"), sec / 60.0, lim / 60.0)))
    return out


def _cpu_busy(pid, sample_s=3.0, min_frac=0.02):
    """这个进程还在用 CPU 吗?→ True/False/None(测不到)

    区分"卡死"和"被拖慢"用的:卡死的进程 CPU 为 0,被拖慢的还在满负荷跑。
    """
    if not pid:
        return None
    try:
        import subprocess
        def t():
            o = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-Process -Id %d -ErrorAction Stop)"
                 ".TotalProcessorTime.TotalSeconds" % int(pid)],
                capture_output=True, text=True, timeout=15)
            return float((o.stdout or "").strip())
        a = t()
        time.sleep(sample_s)
        return (t() - a) > min_frac * sample_s
    except Exception:
        return None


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
