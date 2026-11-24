# -*- coding: utf-8 -*-
"""跨进程的 GPU 独占锁:同一时刻只让一个重活跑在显卡上。

## 为什么必须有

这台机器 16G 内存 + 一块笔记本独显。每个吃 GPU 的任务都要载一整套 ONNX
模型(约 1G),同时跑三个就撞 OOM。今天已经因此:

    废掉 2 个视频(被判 failed,实际是内存不足)
    崩掉 3 次标定/回归
    process_pending 卡在一个视频上 183 分钟(被抢资源拖慢)
    一次进程被系统直接杀掉(83 字节输出、退出码 1、无任何错误信息)

而且用户会同时开多个会话/fork,各自启动任务 —— **光靠自己记着"别同时跑"
是靠不住的**,必须在代码里挡住。

## 为什么用文件锁

要跨**不同进程、不同会话、不同 fork**生效,进程内的锁没用。
文件锁是唯一简单可靠的跨进程手段(`os.open` 带 O_EXCL 是原子的)。

## 死锁怎么办

持锁进程崩了会留下锁文件。所以锁里写 PID,等待方发现持锁进程已经不在,
就把锁抢过来。**不能只靠时间戳判断** —— 一个跑 40 分钟的正常任务
和一个死了 40 分钟的僵尸,时间戳看起来一样。

## 用法

    import gpu_lock
    with gpu_lock.hold("worker"):        # 拿不到就排队等
        ...跑 GPU 的活...

    gpu_lock.status()                    # 现在谁占着
"""

import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

try:
    import paths
    LOCK = os.path.join(paths.DATA_ROOT, "gpu.lock")
except Exception:
    LOCK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_gpu.lock")

POLL_S = 10.0          # 多久重试一次
REPORT_EVERY = 60.0    # 等待时多久打印一次,免得看起来像卡死

# **最长持有时间。** 超过这么久还不放,等待方直接抢走。
#
# 为什么需要:一个持锁者卡死会把所有人饿死。实测发生过 ——
# process_pending 处理一个**纯音频文件**(yt-dlp 残留的 .webm)时死循环,
# 握着锁 7 小时不放,auto_harvest 等了 445 分钟一次都没拿到,最后一起失败。
#
# 光靠"持锁进程还活着"判断不够:那个进程一直活着,只是在死循环。
# 所以还要有时间上限。
#
# 45 分钟是这么定的:实测最慢的单个视频 condense 约 25 分钟(1500 秒),
# 留一倍余量。真需要更久的活应该自己分段,而不是长期霸占 GPU。
MAX_HOLD_S = 45 * 60.0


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


def _read():
    try:
        with open(LOCK, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _try_take(name):
    """原子地建锁文件。→ 拿到了吗"""
    try:
        os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    except OSError:
        pass
    try:
        # O_EXCL:文件已存在就失败。这一步是原子的,两个进程同时来只有一个成功。
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    except OSError:
        return False
    try:
        os.write(fd, json.dumps(
            {"名字": name, "pid": os.getpid(),
             "拿到时间": time.strftime("%Y-%m-%d %H:%M:%S"),
             "_ts": time.time()}, ensure_ascii=False).encode("utf-8"))
    finally:
        os.close(fd)
    return True


def _steal_if_dead():
    """该抢锁了吗?两种情况都抢:持锁进程没了,或者持有太久。→ 抢了吗"""
    d = _read()
    if d is None:
        # 锁文件在但读不出(可能正在写),不动它
        return False
    held = time.time() - d.get("_ts", time.time())
    if not _alive(d.get("pid")):
        why = "进程已经不在"
    elif held > MAX_HOLD_S:
        # **进程活着但卡死了** —— 光判 PID 抓不到这种。
        why = "持有 %.0f 分钟超过上限 %.0f 分钟(多半卡死了)" % (
            held / 60, MAX_HOLD_S / 60)
    else:
        return False
    try:
        os.remove(LOCK)
        print("   抢锁:上一个持有者 %s(pid %s)%s。"
              % (d.get("名字", "?"), d.get("pid"), why), flush=True)
        return True
    except OSError:
        return False


def acquire(name, timeout=None, quiet=False):
    """拿到 GPU 锁,拿不到就排队等。→ 拿到了吗(timeout 到了返回 False)"""
    t0 = time.time()
    last = 0.0
    while True:
        if _try_take(name):
            return True
        _steal_if_dead()
        if _try_take(name):
            return True
        if timeout is not None and time.time() - t0 > timeout:
            return False
        now = time.time()
        if not quiet and now - last > REPORT_EVERY:
            d = _read() or {}
            print("   等 GPU:被 %s(pid %s)占着,已等 %.0f 分钟"
                  % (d.get("名字", "?"), d.get("pid", "?"),
                     (now - t0) / 60), flush=True)
            last = now
        # **睡眠不能睡过超时点。** 轮询间隔是 10 秒,如果调用方只给 1.5 秒,
        # 直接 sleep(10) 会让 timeout 形同虚设 —— 等 10 秒才返回,
        # 而且期间锁可能已经被别人拿走又放掉。
        nap = POLL_S
        if timeout is not None:
            nap = min(nap, max(0.05, t0 + timeout - now))
        time.sleep(nap)


def release(name=None):
    """放锁。**只放自己拿的** —— 免得误删别人的锁。"""
    d = _read()
    if d and d.get("pid") == os.getpid():
        try:
            os.remove(LOCK)
        except OSError:
            pass


@contextlib.contextmanager
def hold(name, timeout=None):
    """with gpu_lock.hold('worker'): ...

    **异常时也会放锁** —— 不然一次崩溃就把 GPU 永久占住。
    """
    got = acquire(name, timeout)
    try:
        yield got
    finally:
        if got:
            release(name)


def status():
    """→ (谁占着, 说明)"""
    d = _read()
    if not d:
        return None, "没人占用"
    if not _alive(d.get("pid")):
        return d, "**锁是僵尸**(%s pid %s 已经不在),下一个任务会自动接管" \
            % (d.get("名字", "?"), d.get("pid"))
    return d, "被 %s(pid %s)占着,已 %.0f 分钟" % (
        d.get("名字", "?"), d.get("pid"),
        (time.time() - d.get("_ts", time.time())) / 60)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--force-release" in sys.argv:
        try:
            os.remove(LOCK)
            print("已强制清锁")
        except OSError:
            print("没有锁文件")
    d, msg = status()
    print("GPU 锁:%s" % msg)
