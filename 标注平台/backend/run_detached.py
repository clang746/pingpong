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

# 名字 -> (脚本, 默认参数, 需要什么能力)。只放**真正需要长跑**的。
#
# 第三项是选解释器的依据。两个环境是**分工**的,不是"一个更好":
#
#     Pose2SimGPU   onnxruntime 带 CUDA provider   没有 torch、没有 fastapi
#     Pose2Sim      torch(CPU) + fastapi           onnxruntime 只有 CPU
#
# 踩过两个坑,方向相反:
#   1. 一开始所有任务都用 GPU 环境 -> server 起不来(没 fastapi)。而脱离
#      启动时报错只进日志,前台打印"已脱离启动 server (PID xxx)"看着成功,
#      **实际平台是断的**。
#   2. 改成按模块挑之后,GPU 任务我写成需要 "torch" —— 但它们靠的是
#      onnxruntime 的 CUDA provider,GPU 环境**恰恰没装 torch**,
#      于是三个 GPU 任务全被派到 CPU 环境,**慢 3.3 倍**还不报错。
#
# 所以查的是**能力**不是模块名:"cuda" = onnxruntime 能列出 CUDA provider。
JOBS = {
    "process_pending": ("process_pending.py", ["--device", "cuda"], "cuda"),
    "auto_harvest": ("auto_harvest.py", ["--rounds", "0", "--device", "cuda"],
                     "cuda"),
    "worker": ("worker.py", ["--watch", "--device", "cuda"], "cuda"),
    # 落点是纯 CPU(OpenCV),不占 GPU;但整批跑要几十分钟,该脱离会话
    "landing": ("landing_jobs.py", [], None),
    # 网站后端也该脱离会话 —— 否则关掉终端手机就访问不了平台了
    "server": ("server.py", [], "fastapi"),
    # 外网隧道(Cloudflare,见 tunnel.py):组员不在同一个 WiFi 里全靠它。
    # 地址不限流量,但**每次重启都会变**,所以才需要下面那个固定入口。
    # 只用标准库,不挑环境
    "tunnel": ("tunnel.py", [], None),
}

# 能力名 -> 一段用来验证的代码。返回码 0 表示这个解释器满足。
PROBES = {
    "cuda": ("import onnxruntime,sys;"
             "sys.exit(0 if 'CUDAExecutionProvider' in "
             "onnxruntime.get_available_providers() else 1)"),
    "fastapi": "import fastapi",
}


def log_dir():
    try:
        import paths
        d = os.path.join(paths.DATA_ROOT, "logs")
    except Exception:
        d = os.path.join(HERE, "_logs")
    os.makedirs(d, exist_ok=True)
    return d


ENVS = [os.path.expanduser(r"~\Miniconda3\envs\Pose2SimGPU\python.exe"),
        os.path.expanduser(r"~\Miniconda3\envs\Pose2Sim\python.exe")]


def python_exe(need=None):
    """挑一个**真能满足 need 这项能力**的解释器。→ (路径, 是否验证通过)

    实际跑一段探针代码来验,不靠"哪个环境更好"的假设 ——
    两个坑都是假设出来的(见 JOBS 上方注释)。
    """
    cands = [p for p in ENVS if os.path.exists(p)] or [sys.executable]
    if not need:
        return cands[0], True
    probe = PROBES.get(need, "import " + need)
    # 2026-11-14:刚开机(页面文件刚建、杀毒在扫)时 import 一个大包能超过 90 秒,
    # 探测**超时**被当成"这个环境不行",退回第一个(GPU 环境,没 fastapi),
    # 平台断了 4 个小时。超时 ≠ 不满足:超时的那些放宽到 5 分钟再探一轮。
    slow = []
    for p in cands:
        try:
            r = subprocess.run([p, "-c", probe], capture_output=True, timeout=90)
            if r.returncode == 0:
                return p, True
        except subprocess.TimeoutExpired:
            slow.append(p)
        except Exception:
            continue
    for p in slow:
        try:
            r = subprocess.run([p, "-c", probe], capture_output=True, timeout=300)
            if r.returncode == 0:
                return p, True
        except Exception:
            continue
    # 一个都不满足:仍然返回第一个,但**明确告诉调用方没验过**,
    # 别让它以为一切正常 —— 静默降级正是上面第 2 个坑的成因。
    return cands[0], False


# Windows 进程创建标志。subprocess 模块里 3.7+ 都有,这里写死数值是为了
# 在旧版本上也能跑、而且一眼看得出用了哪几个。
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


def _spawn(cmd, logf):
    """在 Windows 上把一个长跑任务放出去,**而且不弹黑窗口**。→ Popen

    ## 以前用 DETACHED_PROCESS,会让黑窗口反复间歇性地弹(2026-09-18 查实)

    DETACHED_PROCESS 让子进程**完全没有控制台**。它再去调任何命令行程序
    (ffmpeg、探测用的 python……),Windows 就给那个孙进程**新开一个可见的
    控制台窗口**。worker 每处理一个视频要调好几次,于是黑窗口一阵一阵地弹。

    改成 CREATE_NO_WINDOW:子进程有控制台但不显示,孙进程继承这个隐形控制台,
    不会再各自开窗。探针对比过(默认参数起一个命令行孙进程):

        DETACHED_PROCESS   孙进程 有控制台窗口 True,  可见 True
        CREATE_NO_WINDOW   孙进程 有控制台窗口 False, 可见 False

    子进程仍然有自己的(隐形)控制台,不挂在启动它的终端上,
    关掉那个终端不会把它带走 —— "脱离"的目的照样达到。

    ## 【已推翻,别照着走】"后台进程挂在 Claude 的作业里,导致 Claude 打不开"

    用户同时还报了"Claude 闪退、提示有程序正在使用、不重启打不开"。
    我一度认定是这里起的后端和 worker 挂在 Claude Desktop 的作业对象里,
    加了 CREATE_BREAKAWAY_FROM_JOB。**这个判断是错的**,已经撤掉:

      - `IsProcessInJob` 返回 True 根本不说明问题 —— 连从 WMI 起的、
        父进程是 WmiPrvSE 的测试进程也是 True。Windows 11 上很多进程
        都在某个作业里。
      - 真正该查的是**应用包身份**(Claude 是商店版 MSIX,Windows 按包身份
        判断应用是否还在运行)。`GetPackageFullName` 实测:Claude 主进程
        有包身份,**后端和 worker 都没有** —— 它们不在 Claude 的包里,
        不是它们让 Claude 打不开的。
      - 应用日志近 14 天没有一条 Claude 的崩溃记录(1000/1002);
        系统日志倒是有 11 次内存耗尽告警,大头是 MATLAB/Julia/Edge/Trae/Gephi。

    教训:**"在作业里"是个没有区分度的判据**,和"在不在 Claude 的包里"是两回事。
    """
    kw = dict(stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
              cwd=os.path.join(HERE, ".."), close_fds=True)
    if not sys.platform.startswith("win"):
        return subprocess.Popen(cmd, start_new_session=True, **kw)
    return subprocess.Popen(
        cmd, creationflags=_CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW, **kw)


LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_KEEP = 3


def rotate_log(logp, max_bytes=LOG_MAX_BYTES, keep=LOG_KEEP):
    """日志超过 max_bytes 就挪成 `name.1.log … name.<keep>.log`,最老的删掉。→ 挪没挪

    在 `start()` 打开日志**之前**调(任务-009)。断网重连一天能涨 0.5 MB,
    一直不清理会越来越大;这几份是我们自己的日志,不是库里的数据。

    **Windows 上文件正被那个进程写着时改名会失败**(PermissionError):
    抓住、跳过、照常追加 —— 轮转是打扫卫生,**不能因为它起不来**。

    **只碰这个名字的日志**:`logs/` 里的 `handoff_queue.lock`、
    `handoff_sentinel.json`、`sentinel_*` 是交接哨兵的状态,一个都不动。
    """
    try:
        if not os.path.isfile(logp) or os.path.getsize(logp) <= max_bytes:
            return False
    except OSError:
        return False
    base, ext = os.path.splitext(logp)          # ('…\worker', '.log')
    try:
        for i in range(keep - 1, 0, -1):        # 最老的先被覆盖掉
            src = "%s.%d%s" % (base, i, ext)
            if os.path.exists(src):
                os.replace(src, "%s.%d%s" % (base, i + 1, ext))
        os.replace(logp, "%s.1%s" % (base, ext))
        return True
    except PermissionError:
        return False                            # 正被写着,下次再说
    except OSError:
        return False


def start(name, extra):
    if name not in JOBS:
        print("不认识的任务:%s。可选:%s" % (name, "、".join(JOBS)))
        return 1
    script, default_args, need = JOBS[name]
    args = extra if extra else default_args
    logp = os.path.join(log_dir(), name + ".log")
    rotate_log(logp)                 # 打开之前轮转,别把这一轮的新内容也挪走
    exe, ok = python_exe(need)
    if not ok:
        print("**没有解释器满足「%s」** —— %s 仍会启动,但可能跑不起来"
              "或悄悄降级。先修环境再说。" % (need, name))
    cmd = [exe, "-u", os.path.join(HERE, script)] + list(args)
    # **必须重定向到文件,不能继承父进程的管道。**
    # 父进程退出后管道关闭,子进程往 stdout 写就会崩 —— 那样"脱离"也是白脱离。
    f = open(logp, "a", encoding="utf-8", errors="replace")
    p = _spawn(cmd, f)
    print("已脱离启动 %s (PID %d)" % (name, p.pid))
    print("  解释器: %s" % os.path.basename(os.path.dirname(exe)))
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
        # **/T 不能省**:worker 还带着 `--one` 子进程,只杀正主会留下一个
        # 还在占 GPU、还在写输出目录的孤儿(任务-009)。
        subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"],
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
