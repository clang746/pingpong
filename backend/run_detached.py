#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把长跑任务**脱离当前进程树**启动,这样关掉终端/会话它也继续跑。

## 为什么需要

`auto_harvest` / `process_pending` 要跑几小时到几天。之前它们是挂在
Claude 会话的进程树下启动的,**会话一结束就被连带杀掉**:

    process_pending  死在 15:04,卡在 1/37,退出码 1,**没有任何报错**
    auto_harvest     死在 18:35,第 1 轮刚开始

没有报错正是"被外部杀掉"的特征 —— 自己崩会留下 traceback。
心跳(heartbeat.py)能事后报出"进程没了",但那是发现问题,不是解决问题。

## 怎么做的

Windows 上用 `CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS`,
子进程不再属于父进程的控制台和进程组,父进程退出不影响它。
输出重定向到 `DATA_ROOT/logs/<名字>.log`,不占用父进程的管道
(管道被关掉会让子进程写 stdout 时直接崩)。

## 用法

    python backend/run_detached.py process_pending
    python backend/run_detached.py auto_harvest --rounds 0
    python backend/run_detached.py --list          # 看在跑什么
    python backend/run_detached.py --stop 名字      # 停掉

看运行状态用心跳:  python backend/heartbeat.py
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

# 名字 -> (脚本, 默认参数)。只放**真正需要长跑**的,别的还是前台跑。
JOBS = {
    "process_pending": ("process_pending.py", ["--device", "cuda"]),
    "auto_harvest": ("auto_harvest.py", ["--rounds", "0", "--device", "cuda"]),
    "worker": ("worker.py", ["--watch", "--device", "cuda"]),
}


def log_dir():
    try:
        import paths
        d = os.path.join(paths.DATA_ROOT, "logs")
    except Exception:
        d = os.path.join(HERE, "_logs")
    os.makedirs(d, exist_ok=True)
    return d


def python_exe():
    """优先用带 CUDA 的解释器 —— 这几个任务都吃 GPU。"""
    for p in (r"C:\Users\23108\Miniconda3\envs\Pose2SimGPU\python.exe",
              r"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe"):
        if os.path.exists(p):
            return p
    return sys.executable


def start(name, extra):
    if name not in JOBS:
        print("不认识的任务:%s。可选:%s" % (name, "、".join(JOBS)))
        return 1
    script, default_args = JOBS[name]
    args = extra if extra else default_args
    logp = os.path.join(log_dir(), name + ".log")
    cmd = [python_exe(), "-u", os.path.join(HERE, script)] + list(args)
    # **必须重定向到文件,不能继承父进程的管道。**
    # 父进程退出后管道关闭,子进程往 stdout 写就会崩 —— 那样"脱离"也是白脱离。
    f = open(logp, "a", encoding="utf-8", errors="replace")
    flags = 0
    if sys.platform.startswith("win"):
        flags = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                 | getattr(subprocess, "DETACHED_PROCESS", 0))
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=flags,
                         cwd=os.path.join(HERE, ".."), close_fds=True)
    print("已脱离启动 %s (PID %d)" % (name, p.pid))
    print("  日志: %s" % logp)
    print("  看状态: python backend/heartbeat.py")
    return 0


def listing():
    import heartbeat
    rows = heartbeat.read_all()
    if not rows:
        print("没有心跳记录(还没启动过任何长跑任务)")
        return 0
    for nm, d, st in rows:
        print("%-18s %-34s %s" % (nm, st, d.get("阶段", "")))
        for k in ("进度", "当前", "结果"):
            if d.get(k):
                print("    %s: %s" % (k, d[k]))
    return 0


def stop(name):
    import heartbeat
    for nm, d, st in heartbeat.read_all():
        if nm != name:
            continue
        pid = d.get("pid")
        if not pid or not heartbeat._alive(pid):
            print("%s 已经不在跑了" % name)
            return 0
        subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                       capture_output=True)
        print("已停 %s (PID %s)" % (name, pid))
        return 0
    print("没找到 %s 的心跳记录" % name)
    return 1


def main():
    ap = argparse.ArgumentParser(description="脱离会话启动长跑任务")
    ap.add_argument("job", nargs="?", help="、".join(JOBS))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stop", default="")
    ap.add_argument("rest", nargs=argparse.REMAINDER,
                    help="传给子脚本的参数")
    a = ap.parse_args()
    if a.list:
        return listing()
    if a.stop:
        return stop(a.stop)
    if not a.job:
        ap.print_help()
        return 1
    return start(a.job, a.rest)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
