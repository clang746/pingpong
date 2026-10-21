#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""外网隧道:常驻跑 ngrok,把本机的平台挂到固定的外网地址上。

## 为什么要有

组员大多不和这台电脑在同一个 WiFi 里,进平台全靠 ngrok 给的外网地址
https://yeah-lagoon-mop.ngrok-free.dev 。以前 ngrok 是手动在终端里开的:
电脑一重启、终端一关,外网就断了,组员那边只看到"打不开" ——
和 2026-09-20 服务停了一上午没人知道是同一类事。
用户 2026-10-21 选了「加进开机自启」:登录时和平台一起拉起来(autostart.py)。

## 怎么做的

- 跑的命令和之前手动开的那条一样:
      ngrok http <端口> --url <地址> --log stdout --log-format logfmt
  只多了 `--log-level warn`:info 级每进一个连接记一行,日志会一直涨;
  "通了没有"由这里自己问 4040 之后记一行,不靠 ngrok 的 info 日志。
- ngrok 的输出原样转进 run_detached 给的日志(DATA_ROOT/logs/tunnel.log)。
- **ngrok 退出就隔一会儿重启,退避**:5 秒起翻倍,5 分钟封顶;一次连续跑够
  10 分钟算正常过,退避回到 5 秒。不退避的话,没网、ngrok 没登录这种
  一时好不了的情况会一秒一次地刷日志。
- **同一个地址已经有别的 ngrok 在线时不抢。** 一个免费域名同时只能连一个
  ngrok,第二个会被服务端拒掉(ERR_NGROK_334)。所以起之前先问 4040:
  那个地址已经通着、指向本机平台端口(比如用户手动开的那个),就不起,
  每分钟看一眼,它停了再接手;起了以后还是被拒(334),也按退避等。
  免费账号同时只能开一个 ngrok(ERR_NGROK_108):开着的那个连的要是别的
  地址/端口,4040 上就看不到目标隧道,这里会去起、被拒,也是按退避等,
  日志里单独说清是 108,不和"ngrok 自己退出了"混在一起。
- 判活**直接测行为**(autostart.py 用 online()):问 ngrok 本机的
  http://127.0.0.1:4040/api/tunnels,有这个外网地址、而且 addr 指向本机平台端口
  的隧道才算通。**不认进程名** —— 用户手动开的 ngrok 也是通的,
  开机自启要是不认它,就会去起第二个,而第二个连不上同一个域名。
- 问 4040 **不走系统代理**:这台机器开着代理时,urllib 默认会把
  127.0.0.1 的请求也往代理上送,结果永远是"没开"。

## 停掉

tunnel.py 被 taskkill 时,它起的 ngrok 不会跟着退(还在通着,无害)。
要彻底停:先停 tunnel.py,再停 ngrok.exe(pid 用 status 那行看不出来,
用任务管理器或 `tasklist | findstr ngrok`)。只停 ngrok 的话 tunnel.py 会按退避重启它。

## 用法

    python backend/run_detached.py tunnel     # 脱离会话常驻(开机自启走的就是这个)
    python backend/tunnel.py status           # 4040 上现在有哪些隧道
    python backend/tunnel.py --dry-run        # 只打印将要执行的命令,不起
    python backend/tunnel.py                  # 前台跑(调试用,Ctrl+C 停)

环境变量:PINGPONG_PORT(平台端口,默认 8620)、
         PINGPONG_NGROK_URL(外网地址,默认 https://yeah-lagoon-mop.ngrok-free.dev)。
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

DEFAULT_URL = "https://yeah-lagoon-mop.ngrok-free.dev"
API = "http://127.0.0.1:4040/api/tunnels"
BACKOFF_MIN, BACKOFF_MAX = 5, 300       # 秒:5 秒起翻倍,5 分钟封顶
HEALTHY_SECS = 600                      # 一次连续跑够这么久,退避回到起点
OTHERS_POLL = 60                        # 别的 ngrok 占着这个地址时,多久看一眼
DUP_MARKS = ("ERR_NGROK_334", "is already online")
# 免费账号同时只能有 1 个 ngrok 在线(不管连的是哪个地址)。用户手动开着一个
# 连别的端口/别的地址的、或者别的电脑上用同一个账号开着,这里起的就会被拒
ONE_SESSION_MARKS = ("ERR_NGROK_108", "simultaneous ngrok agent sessions")

_child = None                           # 正在跑的 ngrok(Ctrl+C 时要带走它)


def port():
    return int(os.environ.get("PINGPONG_PORT", "8620"))


def target_url():
    return os.environ.get("PINGPONG_NGROK_URL", DEFAULT_URL)


def find_ngrok():
    """ngrok.exe 在哪。→ 路径 / None

    先 shutil.which;找不到再试商店版的固定位置(本机装的是商店版 3.39.9,
    在 WindowsApps 下是个"应用执行别名")—— 登录时拉起来的进程 PATH 不一定带它。
    """
    p = shutil.which("ngrok")
    if p:
        return p
    la = os.environ.get("LOCALAPPDATA")
    if la:
        p = os.path.join(la, "Microsoft", "WindowsApps", "ngrok.exe")
        if os.path.exists(p):
            return p
    return None


def command(exe=None):
    return [exe or find_ngrok() or "ngrok", "http", str(port()),
            "--url", target_url(),
            "--log", "stdout", "--log-format", "logfmt", "--log-level", "warn"]


# ------------------------------------------------------------ 判活 -----

def status(timeout=2):
    """问 ngrok 本机接口现在有哪些隧道。→ [(public_url, addr)];4040 不通返回 []。

    **回的东西长得不对也返回 [],不抛异常。** 4040 不是 ngrok 专用的端口
    (别的开发工具也爱用它),对抗测试里回一个 JSON 数组就让这里抛
    AttributeError —— 它会顺着 autostart.run() 往上冒,整次自启半路崩掉、
    连 autostart.log 那一行都记不上;tunnel.py 的常驻循环也会跟着退出。
    """
    # ProxyHandler({}):不走系统代理(见文件头)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(API, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return []
    tunnels = d.get("tunnels") if isinstance(d, dict) else None
    out = []
    for t in tunnels if isinstance(tunnels, list) else []:
        if not isinstance(t, dict):
            continue
        cfg = t.get("config")
        addr = cfg.get("addr") if isinstance(cfg, dict) else None
        out.append((str(t.get("public_url") or ""), str(addr or "")))
    return out


def _norm(u):
    return (u or "").strip().rstrip("/").lower()


def local_port(addr):
    """ngrok 报的 addr 指向本机哪个端口。→ 端口号;不是本机返回 None。

    ngrok 报出来的写法不固定:"http://localhost:8620"(实测)、"localhost:8620"、
    "127.0.0.1:8620"、"8620" 都可能,一律认。
    """
    a = (addr or "").strip()
    scheme = ""
    if "://" in a:
        scheme, a = a.split("://", 1)
    a = a.split("/", 1)[0]
    if a.isdigit():
        return int(a)
    if a.startswith("["):                       # [::1]:8620
        host, _, rest = a[1:].partition("]")
        p = rest.lstrip(":")
    elif a.count(":") == 1:
        host, p = a.split(":")
    else:
        host, p = a, ""
    if host.lower() not in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return None
    if p.isdigit():
        return int(p)
    return {"http": 80, "https": 443}.get(scheme.lower())


def online(url=None, want_port=None, rows=None):
    """目标地址的隧道通着、而且指向本机平台端口吗?→ (public_url, addr) / None

    rows:已经问过的 status() 结果,给了就不再问一遍。**4040 没人听时 Windows
    要 2 秒才报"连不上"**(实测 127.0.0.1 上拒绝连接也是 2.0 秒),
    一屏状态里问三遍就是 6 秒。
    """
    url, want_port = _norm(url or target_url()), want_port or port()
    for pub, addr in (status() if rows is None else rows):
        if _norm(pub) == url and local_port(addr) == want_port:
            return pub, addr
    return None


# ------------------------------------------------------------ 常驻 -----

def say(msg):
    print("%s  [tunnel] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def _announce(p, wait=30):
    """ngrok 起来以后看它通了没有,记一行(warn 级日志不会说"通了")。

    按截止时间等,不按次数:4040 还没起来时每问一次要 2 秒(见 online),
    数 30 次实际是 90 秒,提示里的"起了 30 秒"就不对了。
    """
    end = time.time() + wait
    while time.time() < end:
        if p.poll() is not None:
            return
        t = online()
        if t:
            say("隧道已通:%s → %s" % t)
            return
        time.sleep(1)
    if p.poll() is None:
        say("ngrok 起了 %d 秒,4040 上还没看到 %s 指向 %d 的隧道 —— 看上面 ngrok 的输出"
            % (wait, target_url(), port()))


def _run_once(cmd):
    """起一次 ngrok,把它的输出转进日志,直到它退出。

    → (退出码, 被拒的原因:"334" 地址已在线 / "108" 账号只能开一个 / None)
    """
    global _child
    _child = p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    threading.Thread(target=_announce, args=(p,), daemon=True).start()
    why = None
    try:
        for ln in p.stdout:
            ln = ln.rstrip()
            if not ln:
                continue
            print(ln, flush=True)
            if any(m in ln for m in DUP_MARKS):
                why = "334"
            elif why is None and any(m in ln for m in ONE_SESSION_MARKS):
                why = "108"
    except Exception:
        # 这边读日志出了事(比如日志盘写满了),ngrok 本身可能还活着。
        # 不带走它的话,下一轮会再起一个 —— 两个抢同一个域名
        if p.poll() is None:
            p.kill()
        raise
    return p.wait(), why


def loop(cmd=None, rounds=None, sleep=time.sleep, run_once=None):
    """常驻:ngrok 退出就按退避重启。rounds / sleep / run_once 是给测试换的。

    cmd 不给就每轮重新找一次 ngrok —— 开机时没找到(比如商店版还没就绪),
    装好或就绪以后下一轮自己就接上了,不用重启这个脚本。
    """
    run_once = run_once or _run_once
    wait, n, others = BACKOFF_MIN, 0, False
    say("外网隧道:%s → 本机 %d(ngrok:%s)"
        % (target_url(), port(), (cmd or command())[0]))
    while rounds is None or n < rounds:
        n += 1
        c = cmd or command()
        t = online()
        if t:
            # 别的 ngrok(多半是手动开的)已经通着这个地址,不抢,等它停了再接手
            if not others:
                say("%s 已经通着(→ %s),不是这里起的 —— 不抢,每 %d 秒看一眼"
                    % (t[0], t[1], OTHERS_POLL))
                others = True
            sleep(OTHERS_POLL)
            continue
        if others:
            say("之前那个 ngrok 不在了,这里接手")
            others = False
        say("起 ngrok:%s" % subprocess.list2cmdline(c))
        t0 = time.time()
        try:
            code, why = run_once(c)
        except OSError as e:          # ngrok.exe 找不到 / 起不来
            code, why = "起不来:%s" % e, None
        except Exception as e:
            # 别的意外也只算这一轮失败。这个脚本没人看着:一个没接住的异常
            # 就是整个隧道停掉,直到下次开机才有人把它拉起来
            code, why = "出错:%s: %s" % (type(e).__name__, e), None
        ran = time.time() - t0
        if ran >= HEALTHY_SECS:
            wait = BACKOFF_MIN
        if why == "334":
            say("同一个地址已经有别的 ngrok 在线(ERR_NGROK_334)—— 不抢,%d 秒后再看" % wait)
        elif why == "108":
            say("这个 ngrok 账号同时只能开一个(ERR_NGROK_108)—— 这台或别的电脑上"
                "已经开着一个(可能连的不是 %s → 本机 %d),%d 秒后再看"
                % (target_url(), port(), wait))
        else:
            say("ngrok 退出了(%s,跑了 %.0f 秒),%d 秒后重启" % (code, ran, wait))
        sleep(wait)
        wait = min(wait * 2, BACKOFF_MAX)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="外网隧道(ngrok)常驻")
    ap.add_argument("cmd", nargs="?", choices=["status"], help="status:看现在有哪些隧道")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令")
    a = ap.parse_args()
    if a.cmd == "status":
        rows = status()
        if not rows:
            print("4040 不通 —— 这台机器上没有 ngrok 在跑(外网访问不了平台)")
            return 1
        mine = online(rows=rows)
        for pub, addr in rows:
            print("%s → %s%s" % (pub, addr, "   <- 平台的外网地址"
                                 if mine and (pub, addr) == mine else ""))
        if not mine:
            print("**没有一条是 %s 指向本机 %d 的**" % (target_url(), port()))
        return 0 if mine else 1
    exe = find_ngrok()
    if a.dry_run:
        print("ngrok: %s" % (exe or "**找不到**(PATH 里没有,商店版位置也没有)"))
        print("将执行: %s" % subprocess.list2cmdline(command(exe)))
        t = online()
        print("现在: %s" % ("已经通着 %s → %s(真跑时不会再起第二个)" % t if t
                            else "没通,真跑时会起上面这条"))
        return 0
    if not exe:
        say("找不到 ngrok(PATH 里没有,%LOCALAPPDATA%\\Microsoft\\WindowsApps 也没有)"
            "—— 照样按退避重试,装好以后会自己接上")
    try:
        loop()
    except KeyboardInterrupt:
        if _child is not None and _child.poll() is None:
            _child.terminate()
        say("停了(Ctrl+C)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
