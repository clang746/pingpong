# -*- coding: utf-8 -*-
"""验证 tunnel.py 的看门狗:公网打不通时真的会去杀 cloudflared。

看门狗这种东西**不能靠读代码确认** —— 它跑在后台线程里,判错一次就变成
"每分钟杀一次隧道"。所以这里用一个假的子进程(自己 sleep)顶替 cloudflared,
把探针/本机判活/出口 IP 全换成假的,看它在四种情况下分不分辨得清:

    A 公网打不通         → 连续 2 次后杀
    B 公网正常           → 一直不杀
    C 公网打不通但平台也挂了 → 不杀(这是平台的事,不怪隧道)
    D 出口 IP 变了 + 打不通  → 第 1 次就杀(网络换了,不用再等一个周期)

    python analysis/check_tunnel_watchdog.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

import tunnel  # noqa: E402

PY = sys.executable


def fake_child(secs=30):
    return subprocess.Popen([PY, "-c", "import time; time.sleep(%d)" % secs])


def run(name, probe, local, ips, want_dead, ticks=60):
    """让看门狗跑一会儿,看子进程死没死。"""
    p = fake_child()
    tunnel._child = p
    tunnel._child_t0 = time.time() - 3600          # 早过了握手期
    class IP:
        """第 n 次调用之后换成 ips[1](模拟换了网络)。"""

        def __init__(self):
            self.n = 0

        def __call__(self):
            self.n += 1
            return ips[0] if self.n <= 2 else ips[-1]

    dog = tunnel._Watchdog(probe=probe, ip=IP(), local=local)
    dog.start()
    try:
        for _ in range(ticks):
            if p.poll() is not None:
                break
            time.sleep(0.02)
    finally:
        dog.stop()
        time.sleep(0.05)
    dead = p.poll() is not None
    if not dead:
        p.kill()
        p.wait()
    ok = dead == want_dead
    print("%-38s 死=%s 期望=%s  %s" % (name, dead, want_dead, "✓" if ok else "✗"))
    return ok


def main():
    tunnel.WATCH_SECS = 0.05
    tunnel.FAILS_TO_RESTART = 2
    tunnel.GRACE_SECS = 45
    tunnel._announce = lambda *a, **k: None        # 别去碰真的 announce

    ok = True
    ok &= run("A 公网一直打不通", lambda: False, lambda: True, ["10.0.0.5"], True)
    ok &= run("B 公网正常", lambda: True, lambda: True, ["10.0.0.5"], False, ticks=20)
    ok &= run("C 打不通但本机平台also挂", lambda: False, lambda: False,
              ["10.0.0.5"], False, ticks=20)
    ok &= run("D 换了网络 + 打不通", lambda: False, lambda: True,
              ["10.0.0.5", "192.168.1.9"], True, ticks=6)
    print("\n全部通过" if ok else "\n有用例没过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
