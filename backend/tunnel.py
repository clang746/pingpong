#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""外网隧道:常驻跑 Cloudflare Tunnel(cloudflared),把本机的平台挂到外网上。

## 为什么从 ngrok 换过来(2026-10-23)

用户要"没有流量限制的隧道"。查了 ngrok 官方 free plan:出站**1GB/月**、
20,000 请求/月;按实测"打开一段视频 ≈ 9.5MB"(视频本体 8.2MB + 人员骨架 774KB
+ 逐帧骨架 550KB)算,**1GB 只够开约 108 次视频** —— 5 个人分,一人二十来次就没了。

Cloudflare Tunnel **不限流量**,而且**没有插页警告**(ngrok 免费版每个访客第一次
都会看到英文确认页)。代价说清楚:**快速隧道的网址是随机的,cloudflared 一重启就换**。
本机会把当前网址落盘(见 URL_FILE),`status` 和 status.py 都从那里读。
要**固定网址**得用"命名隧道"——那需要在 Cloudflare 上挂一个自己的域名(几十块/年),
用法见文件末尾。

## 怎么做的

- 命令:`cloudflared tunnel --url http://localhost:<端口> --no-autoupdate --protocol http2`
  `--protocol http2` 是保险:这台机器出网要过代理时,QUIC(UDP)可能被挡,http2 一定通。
- cloudflared 的输出原样转进日志;从里面正则抓出 `https://<随机>.trycloudflare.com`,
  写进 `URL_FILE`(外网地址.txt)+ `外网地址.json`(带端口和时间,给脚本读)。
- **退出就退避重启**:5 秒起翻倍、5 分钟封顶;一次连续跑够 10 分钟算正常过,退避归位。
- 判活**直接测行为**:拿当前网址去请求平台自己的 `/api/status`,200 才算真通 ——
  不看进程名。云侧隧道断了、本机平台挂了,都能测出来。

## 停掉

被 taskkill 时它起的 cloudflared 不一定跟着退(还在通着,无害)。
要彻底停:先停 tunnel.py,再停 cloudflared.exe(`tasklist | findstr cloudflared`)。

## 用法

    python backend/run_detached.py tunnel     # 脱离会话常驻(开机自启走的就是这个)
    python backend/tunnel.py status           # 看当前外网地址通不通
    python backend/tunnel.py --dry-run        # 只打印将要执行的命令,不起
    python backend/tunnel.py                  # 前台跑(调试用,Ctrl+C 停)

环境变量:PINGPONG_PORT(平台端口,默认 8620)、
         PINGPONG_CLOUDFLARED(cloudflared.exe 的路径)、
         PINGPONG_NGROK_URL 已废弃(保留只为不炸老配置)

## 两种模式(自动切换,不用改代码)

- **快速隧道(默认)**:`cloudflared tunnel --url http://localhost:<端口>`。
  零配置、不限流量、无警告页,但**网址每次重启都换** —— 所以另有一个跳转用的
  "固定入口"(gate.py),把 ngrok 的保留域名当永久链接 302 过来。
- **命名隧道(接了自己的域名以后)**:只要 `固定地址.txt` 和 `cloudflared.yml`
  两个文件在(`E:\pingpong_data\platform\` 下),这里就自动改用
  `cloudflared tunnel --config cloudflared.yml run`。**地址永久固定**,
  学生怎么收藏都不会失效,登录态(localStorage 按域名隔离)也不会丢。
  这种模式下 **gate.py 就不需要了**(autostart 会自动跳过它)。

## 以后要固定网址(命名隧道)—— 具体怎么接

1. 买个域名(阿里云/腾讯云最便宜的 .top/.xyz,十几到几十块一年,要实名);
2. 在 Cloudflare 注册免费账号 → Add a site → 填域名 → 把域名注册商那里的
   **NS 改成 Cloudflare 给的两个**(等生效,几分钟到几小时);
3. 本机跑一次 `cloudflared tunnel login`(会开浏览器,点一下 Authorize),
   生成 `C:\Users\<你>\.cloudflared\cert.pem`;
4. `cloudflared tunnel create pingpong` → 记下隧道 UUID,并生成凭据 json;
5. `cloudflared tunnel route dns pingpong pingpong.<你的域名>` → 建 CNAME;
6. 写 `E:\pingpong_data\platform\cloudflared.yml`(tunnel/credentials-file/ingress),
   内容照抄 `backend/cloudflared.sample.yml`(那是填空模板,三个值换成自己的);
7. 写 `E:\pingpong_data\platform\固定地址.txt`,一行 `https://pingpong.<你的域名>`;
8. 重启 tunnel(或重新登录让自启拉起)。**完事,地址再也不会变。**
   (autostart 看到固定地址会自动**跳过 gate.py** —— 那个跳转门不再需要了。)

**为什么域名必须托管在 Cloudflare**:官方文档明确写了
"cfargotunnel.com 只在同一个 Cloudflare 账号内的 DNS 记录上代理流量",
外部 DNS 指向 cfargotunnel 是不支持的。所以没有"不托管也能用"的免费捷径。

## 停掉

被 taskkill 时它起的 cloudflared 不一定跟着退(还在通着,无害)。
要彻底停:先停 tunnel.py,再停 cloudflared.exe(`tasklist | findstr cloudflared`)。

## 用法

    python backend/run_detached.py tunnel     # 脱离会话常驻(开机自启走的就是这个)
    python backend/tunnel.py status           # 看当前外网地址通不通
    python backend/tunnel.py --dry-run        # 只打印将要执行的命令,不起
    python backend/tunnel.py                  # 前台跑(调试用,Ctrl+C 停)

环境变量:PINGPONG_PORT(平台端口,默认 8620)、
         PINGPONG_CLOUDFLARED(cloudflared.exe 的路径)、
         PINGPONG_CF_CONFIG(命名隧道配置文件)、
         PINGPONG_FIXED_URL(直接指定固定域名,优先级最高)、
         PINGPONG_NGROK_URL 已废弃(保留只为不炸老配置)
"""
import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

BACKOFF_MIN, BACKOFF_MAX = 5, 300       # 秒:5 秒起翻倍,5 分钟封顶
HEALTHY_SECS = 600                      # 一次连续跑够这么久,退避回到起点
URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")

_child = None                           # 正在跑的 cloudflared(Ctrl+C 时要带走它)


def port():
    return int(os.environ.get("PINGPONG_PORT", "8620"))


def _data_dir():
    p = os.environ.get("PINGPONG_DB")
    if p:
        return os.path.dirname(p)
    return r"E:\pingpong_data\platform"


URL_FILE = os.path.join(_data_dir(), "外网地址.txt")
URL_JSON = os.path.join(_data_dir(), "外网地址.json")
# 有了自己的域名以后用"命名隧道":地址永久固定,下面这两个文件一出现就自动切过去。
FIXED_FILE = os.path.join(_data_dir(), "固定地址.txt")
CF_CONFIG = os.path.join(_data_dir(), "cloudflared.yml")


def cf_config():
    """命名隧道的配置文件。有它就用命名隧道(固定地址),没有就走快速隧道。"""
    p = os.environ.get("PINGPONG_CF_CONFIG")
    if p:
        return p if os.path.exists(p) else None
    return CF_CONFIG if os.path.exists(CF_CONFIG) else None


def fixed_hostname():
    """固定域名(命名隧道模式)。→ "https://xxx" / None

    从 `固定地址.txt` 读一行。**这个文件在,就说明已经接了自己的域名**,地址
    永久不变 —— 那么"每次重启会变"的快速隧道、以及那个跳转用的固定入口
    (gate.py)都不需要了。
    """
    p = os.environ.get("PINGPONG_FIXED_URL")
    if not p and os.path.exists(FIXED_FILE):
        try:
            with open(FIXED_FILE, encoding="utf-8") as f:
                p = f.read().strip()
        except Exception:
            p = None
    p = (p or "").strip().rstrip("/")
    if p.startswith("https://") and "." in p[8:]:
        return p
    return None


def target_url():
    """当前外网地址。固定域名优先;**快速隧道每次重启都会变**,那种情况读落盘的。"""
    return fixed_hostname() or current_url() or "(cloudflared 还没起来,地址待定)"


def find_cloudflared():
    """cloudflared.exe 在哪。→ 路径 / None

    顺序:环境变量 → 项目约定的工具目录 → PATH → %LOCALAPPDATA%。
    开机自启拉起来的进程 PATH 不一定全,所以固定位置那条很重要。
    """
    p = os.environ.get("PINGPONG_CLOUDFLARED")
    if p and os.path.exists(p):
        return p
    p = os.path.join(r"E:\pingpong_data\tools", "cloudflared.exe")
    if os.path.exists(p):
        return p
    p = shutil.which("cloudflared")
    if p:
        return p
    la = os.environ.get("LOCALAPPDATA")
    if la:
        for c in (os.path.join(la, "cloudflared", "cloudflared.exe"),
                  os.path.join(la, "Microsoft", "WindowsApps", "cloudflared.exe")):
            if os.path.exists(c):
                return c
    return None


def command(exe=None):
    """要执行的命令。有固定域名走**命名隧道**(地址永久不变),否则走快速隧道。

    命名隧道靠 `cloudflared.yml`:`tunnel:` 写隧道 UUID、`credentials-file:` 写
    凭据、`ingress:` 写"域名 → 本机端口"。所以这里只要 `--config` + `tunnel run`。
    """
    exe = exe or find_cloudflared() or "cloudflared"
    cfg = cf_config()
    if cfg:
        return [exe, "--config", cfg, "--no-autoupdate", "tunnel", "run"]
    return [exe, "tunnel", "--url", "http://localhost:%d" % port(),
            "--no-autoupdate", "--protocol", "http2"]


# ------------------------------------------------------------ 判活 -----

def current_url():
    """当前外网地址。固定域名优先;快速隧道那份是落盘的,可能过期。→ None"""
    f = fixed_hostname()
    if f:
        return f
    try:
        with open(URL_JSON, encoding="utf-8") as f:
            d = json.load(f)
        u = str(d.get("url") or "")
        if u.startswith("https://") and ".trycloudflare.com" in u:
            return u
    except Exception:
        pass
    try:
        with open(URL_FILE, encoding="utf-8") as f:
            u = f.read().strip()
        if u.startswith("https://") and ".trycloudflare.com" in u:
            return u
    except Exception:
        pass
    return None


def save_url(url):
    """把地址落盘。**txt 给人看,json 给脚本读**(带端口和时间,便于排查)。"""
    try:
        with open(URL_FILE, "w", encoding="utf-8") as f:
            f.write(url + "\n")
        with open(URL_JSON, "w", encoding="utf-8") as f:
            json.dump({"url": url, "port": port(),
                       "at": time.strftime("%Y-%m-%d %H:%M:%S")},
                      f, ensure_ascii=False, indent=1)
    except Exception as e:
        print("[tunnel] 地址写不进 %s:%s" % (URL_FILE, e), flush=True)


def status(timeout=4):
    """当前隧道通不通。→ [(public_url, addr)];没通返回 []。

    **直接测行为**:拿落盘的地址去请求平台自己的 /api/status,200 才算通。
    比"问 cloudflared 的管理接口"更接近学生实际能不能打开。
    """
    u = current_url()
    if not u:
        return []
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    # 自带 UA 必须写:接了固定域名以后流量过 Cloudflare,默认的
    # "Python-urllib/x.y" 会被 Bot Fight 直接 403,判活就永远"不通"
    req = urllib.request.Request(u + "/api/status",
                                 headers={"User-Agent": "pingpong-healthcheck/1.0"})
    try:
        with opener.open(req, timeout=timeout) as r:
            if r.status == 200:
                return [(u, "http://localhost:%d" % port())]
    except Exception:
        pass
    return []


def _norm(u):
    return (u or "").strip().rstrip("/").lower()


def local_port(addr):
    """ngrok 时代留下的兼容函数:从 addr 里取出本机端口。"""
    a = (addr or "").strip()
    if "://" in a:
        a = a.split("://", 1)[1]
    a = a.split("/", 1)[0]
    if a.isdigit():
        return int(a)
    if a.count(":") == 1:
        _, p = a.split(":")
        if p.isdigit():
            return int(p)
    return None


def online(url=None, want_port=None, rows=None):
    """隧道通着吗?→ (public_url, addr) / None。

    留 `url` 这个参数是为了兼容 status.py 里的老调用;快速隧道的地址不固定,
    传了 url 也只跟"当前落盘的地址"比。
    """
    want_port = want_port or port()
    rows = status() if rows is None else rows
    for pub, addr in rows:
        if url is None or _norm(pub) == _norm(url):
            if local_port(addr) in (None, want_port):
                return pub, addr
    return None


# ------------------------------------------------------------ 常驻 -----

def say(msg):
    print("%s  [tunnel] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


# ------------------------------------------------------------ 看门狗 ----
#
# **为什么需要**(2026-10-27 实查):cloudflared 只在**启动那一刻**解析一次隧道
# 边缘节点的地址。本机开着 Clash 时,那一刻解析到的常是 fake-ip
# (`198.18.0.x`),而它之后**不会重新解析**(日志原话:`there are no free edge
# addresses left to resolve to`)。等 Clash 换了模式或规则,这些假地址就拨不动了
# —— 于是连着几天一直在拨死地址,公网 530,而本机一切正常。用户只会看到
# "网站打不开",而本机上什么都是好的。
#
# 用户的原话:"我什么时候用 Clash 你根本不会知道,你没法让我标的时候关掉。"
# 所以不能靠人:**公网打不通就杀掉 cloudflared 重起**,重起会按当前网络重新
# 解析,拿到此刻(以及此刻 Clash 模式)下对的地址。重启只要几秒,固定域名不变。
#
# 顺带盯本机出口 IP:换 WiFi / 插拔网线 / 开关 Clash 都会让它变,变了就立刻探
# 一次,不用等满两个周期。

WATCH_SECS = 25          # 多久探一次公网
FAILS_TO_RESTART = 2     # 连续几次探不通就重启(约 50 秒)
GRACE_SECS = 45          # 刚起来这段时间不判 —— 还在握手,探不通是正常的
RESTART_BUDGET = 4       # 10 分钟内最多重启几次,超了先歇着
RESTART_WINDOW = 600

_child_t0 = 0.0          # 当前这个 cloudflared 是什么时候起的


def _local_ip(timeout=0.4):
    """本机默认出口 IP。UDP connect 不发包,只让系统选一条路由。→ str / None"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.settimeout(timeout)
        s.connect(("1.1.1.1", 80))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def _get(url, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=timeout) as r:
        return r.status == 200


def local_ok(timeout=4):
    """本机平台自己活着吗。→ True/False"""
    try:
        return _get("http://127.0.0.1:%d/api/status" % port(), timeout)
    except Exception:
        return False


def public_ok(url=None, timeout=8):
    """从本机绕公网真打一次平台的 /api/status。→ True/False

    **别拿它当判活标准**(2026-10-27 实测):本机开着 Clash 时,这个请求
    从本机绕出去、又经 Cloudflare 回到本机的隧道,会被代理规则拖成 25 秒超时
    —— 同一时刻外网(WebFetch)访问是正常的 200。拿它判活会**误杀健康的隧道**。
    所以看门狗用 online()(cloudflared 自己的 metrics:有没有登记成功),
    这个函数只留给 status 显示、人工排查用。
    """
    u = (url or current_url() or "").rstrip("/")
    if not u:
        return False
    try:
        return _get(u + "/api/status", timeout)
    except Exception:
        return False


def registered(timeout=2):
    """隧道登记上了吗。→ True/False

    问 cloudflared 自己的 metrics(`127.0.0.1:20241..20245/ready`),返回
    `{"status":200,"readyConnections":4,...}` —— **完全不碰公网**,所以本机
    开着 Clash 也不会把它拖成超时(这正是 `status()`/`public_ok()` 的毛病:
    它们从本机绕公网打自己,实测能被拖到 25 秒)。

    假地址那次故障在这里是可见的:cloudflared 一直在拨 198.18.0.x,登记不上,
    `/ready` 就没有可用连接(或干脆没这个端口)。
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for p in (20241, 20242, 20243, 20244, 20245):
        try:
            with opener.open("http://127.0.0.1:%d/ready" % p, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            if int(d.get("status") or 0) == 200 and int(d.get("readyConnections") or 0) > 0:
                return True
        except Exception:
            continue
    return False


class _Watchdog(threading.Thread):
    """公网连着打不通就重启 cloudflared。daemon:主循环退出它跟着走。"""

    def __init__(self, probe=None, ip=None, local=None):
        super().__init__(daemon=True)
        self._stop = threading.Event()
        self.probe = probe or registered
        self.ip = ip or _local_ip
        self.local = local or local_ok

    def stop(self):
        self._stop.set()

    def run(self):
        pid, last_ip, fails, restarts = None, self.ip(), 0, []
        while not self._stop.wait(WATCH_SECS):
            p = _child
            if p is None or p.poll() is not None:       # 没在跑,轮不到我管
                pid, fails = None, 0
                continue
            if pid != p.pid:                            # 换了一个进程:重新计时
                pid, last_ip, fails = p.pid, self.ip(), 0
                continue
            if time.time() - _child_t0 < GRACE_SECS:    # 还在握手
                continue
            cur = self.ip()
            moved = bool(cur and last_ip and cur != last_ip)
            if moved:
                say("本机出口地址变了(%s → %s),马上查隧道" % (last_ip, cur))
                last_ip = cur
            if self.probe():
                if fails:
                    say("隧道又登记上了")
                fails = 0
                continue
            if not self.local():
                # 平台自己没起 —— 跟隧道无关,别乱重启
                if fails == 0:
                    say("本机平台没响应,先不动隧道(等它起来)")
                fails = 0
                continue
            fails += 1
            need = 1 if moved else FAILS_TO_RESTART
            say("隧道没登记上(%d/%d)%s" % (fails, need, ",网络刚变过" if moved else ""))
            if fails < need:
                continue
            now = time.time()
            restarts = [t for t in restarts if now - t < RESTART_WINDOW]
            if len(restarts) >= RESTART_BUDGET:
                say("**十分钟内重启 %d 次还是不通** —— 先歇一个周期。多半是本机"
                    "代理(Clash 等)把隧道节点解析成了假地址,退出代理或给 "
                    "cloudflared 设直连就会好。" % len(restarts))
                fails = 0
                continue
            restarts.append(now)
            fails = 0
            say("**重启 cloudflared**,让它按当前网络重新解析隧道地址")
            try:
                p.kill()
            except Exception:
                pass


# -------------------------------------------------- 只许开一个(锁) -----
#
# **2026-10-23 踩的坑**:`启动隧道.bat` 每双击一次就调一次
# `run_detached.py tunnel`,而 run_detached **不查重** —— 反复点就起来好几个
# tunnel.py,各自拉一个 cloudflared,两个都在往 `外网地址.txt` 里写地址。
# 于是"当前地址"来回跳:门的跳转目标跟着跳,学生一会儿通一会儿 502。
# 这里用一把锁文件挡住:已经有一个活着,后来的一律直接退出。

LOCK = os.path.join(_data_dir(), "tunnel.lock")


def _pid_alive(pid):
    try:
        r = subprocess.run(["tasklist", "/FI", "PID eq %d" % int(pid)],
                           capture_output=True, text=True, timeout=20)
        return str(int(pid)) in (r.stdout or "")
    except Exception:
        return False


def take_lock():
    """抢锁。→ (拿到了吗, 占着锁的那个 pid)

    用 O_EXCL 原子创建,不是"先读再看"——两个同时启动也能只有一个成功。
    锁里的 pid 已经死了(上次被强杀)就接管,不让一个死 pid 把隧道永久锁死。
    """
    me = str(os.getpid())
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode("utf-8"))
        os.close(fd)
        return True, None
    except FileExistsError:
        try:
            with open(LOCK, encoding="utf-8") as f:
                other = int((f.read() or "0").strip() or 0)
        except Exception:
            other = 0
        if other and other != os.getpid() and _pid_alive(other):
            return False, other
        try:                                  # 死 pid:接管
            with open(LOCK, "w", encoding="utf-8") as f:
                f.write(me)
            return True, None
        except Exception:
            return False, other or None
    except OSError as e:
        say("(锁文件写不了:%s —— 照常跑,只是挡不住重复启动)" % e)
        return True, None


def release_lock():
    try:
        with open(LOCK, encoding="utf-8") as f:
            if (f.read() or "").strip() == str(os.getpid()):
                os.remove(LOCK)
    except Exception:
        pass


def kill_stale_cloudflared():
    """收掉上一次留下的 cloudflared 孤儿。→ 收掉了几个

    和 gate.py 里的 ngrok 孤儿同一个道理:父进程(这个脚本)被强杀时,
    Windows 不会带走子进程。留下的 cloudflared 还在往公网挂着平台,纯属浪费,
    而且地址是它的、`外网地址.txt` 却不会再更新。开一个护一个,不留旧的。
    """
    try:
        r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq cloudflared.exe"],
                           capture_output=True, text=True, timeout=20)
        if "cloudflared.exe" not in (r.stdout or ""):
            return 0
        n = sum(1 for ln in r.stdout.splitlines()
                if ln.strip().startswith("cloudflared.exe"))
        subprocess.run(["taskkill", "/IM", "cloudflared.exe", "/F"],
                       capture_output=True, text=True, timeout=20)
        return max(n, 1)
    except Exception:
        return 0


def _announce(p, wait=60):
    """等 cloudflared 报出地址、并且地址真能打开平台,各记一行。"""
    end = time.time() + wait
    announced = False
    while time.time() < end:
        if p.poll() is not None:
            return
        if announced:
            if registered():
                say("隧道已通:%s → 本机 %d" % (current_url(), port()))
                # 给启动的人一份"能直接复制"的东西 —— 这个地址就是要发给组员的
                print("=" * 62, flush=True)
                print("  外网地址（发给组员的就是这个）:", flush=True)
                print("  %s" % current_url(), flush=True)
                if fixed_hostname():
                    print("  这是**固定域名**,重启也不会变,可以写死在说明里。", flush=True)
                print("=" * 62, flush=True)
                return
        elif current_url():
            announced = True
            say("cloudflared 报出的地址:%s(正在确认能不能打开平台)" % current_url())
        time.sleep(1)
    if p.poll() is None:
        say("cloudflared 起了 %d 秒,还没确认通 —— 看上面它的输出" % wait)


def _run_once(cmd):
    """起一次 cloudflared,把输出转进日志、顺手抓地址,直到它退出。→ 退出码"""
    global _child, _child_t0
    _child = p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    _child_t0 = time.time()
    threading.Thread(target=_announce, args=(p,), daemon=True).start()
    try:
        for ln in p.stdout:
            ln = ln.rstrip()
            if not ln:
                continue
            print(ln, flush=True)
            m = URL_RE.search(ln)
            if m and m.group(0) != current_url():
                old = current_url()
                save_url(m.group(0))
                if old:
                    say("**外网地址变了**:%s → %s(旧地址作废,发出去的链接要更新)"
                        % (old, m.group(0)))
    except Exception:
        if p.poll() is None:
            p.kill()
        raise
    return p.wait()


def loop(cmd=None, rounds=None, sleep=time.sleep, run_once=None, watch=True):
    """常驻:cloudflared 退出就按退避重启。rounds / sleep / run_once / watch 是给测试换的。"""
    run_once = run_once or _run_once
    exe = find_cloudflared()
    if fixed_hostname():
        say("外网隧道(Cloudflare 命名隧道):本机 %d → **%s**(固定地址、不限流量、无警告页)"
            % (port(), fixed_hostname()))
    else:
        say("外网隧道(Cloudflare 快速隧道):本机 %d → 公网(**不限流量**,但地址每次重启会变;"
            "要固定地址就接自己的域名 —— 见文件头)" % port())
    say("cloudflared:%s" % (exe or "**找不到** —— 会按退避一直重试,放好以后自己接上"))
    dog = _Watchdog() if watch else None
    if dog:
        dog.start()
        say("看门狗:每 %d 秒查一次隧道登记,连续 %d 次没登记上就重启 cloudflared"
            "(换网络/开关代理都跟着走)" % (WATCH_SECS, FAILS_TO_RESTART))
    wait, n = BACKOFF_MIN, 0
    try:
        while rounds is None or n < rounds:
            n += 1
            c = cmd or command()
            say("起 cloudflared:%s" % subprocess.list2cmdline(c))
            t0 = time.time()
            try:
                code = run_once(c)
            except OSError as e:
                code = "起不来:%s" % e
            except Exception as e:
                code = "出错:%s: %s" % (type(e).__name__, e)
            ran = time.time() - t0
            if ran >= HEALTHY_SECS:
                wait = BACKOFF_MIN
            say("cloudflared 退出了(%s,跑了 %.0f 秒),%d 秒后重启" % (code, ran, wait))
            sleep(wait)
            wait = min(wait * 2, BACKOFF_MAX)
    finally:
        if dog:
            dog.stop()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="外网隧道(Cloudflare Tunnel)常驻")
    ap.add_argument("cmd", nargs="?", choices=["status"], help="status:看当前外网地址")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令")
    ap.add_argument("--no-watch", action="store_true",
                    help="关掉看门狗(只重启退出的 cloudflared,不主动重启)")
    a = ap.parse_args()
    if a.cmd == "status":
        u = current_url()
        if not u:
            print("还没有地址 —— cloudflared 没起来过(外网访问不了平台)")
            return 1
        if fixed_hostname():
            print("模式:命名隧道(**固定域名,重启也不变**)")
        else:
            print("模式:快速隧道(不限流量,但**地址每次重启会变**)")
        up, reg = local_ok(), registered()
        if reg and up:
            print("%s   <- 隧道已登记、本机平台也在跑(可以用)" % u)
            return 0
        if not up:
            print("%s   <- 隧道那边没问题,但**本机平台没在跑**(8620 连不上)" % u)
            return 1
        print("%s   <- cloudflared 在跑,但**没登记上**(网络/代理挡住了;"
              "双击 启动隧道.bat 重启一次)" % u)
        return 1
    exe = find_cloudflared()
    if a.dry_run:
        print("cloudflared: %s" % (exe or "**找不到**"))
        print("将执行: %s" % subprocess.list2cmdline(command(exe)))
        print("现在: %s" % ("已经通着 %s" % current_url() if online()
                            else "没通,真跑时会起上面这条"))
        return 0
    got, other = take_lock()
    if not got:
        say("**已经有一个 tunnel.py 在跑了(pid %s)** —— 这个不起了。"
            "开两个会各自拉一个 cloudflared、抢着写外网地址,地址就来回跳。\n"
            "  要重启它:先 `python backend/run_detached.py --stop tunnel`,再起。"
            % other)
        return 1
    stale = kill_stale_cloudflared()
    if stale:
        say("收掉了上次留下的 %d 个 cloudflared 孤儿" % stale)
    try:
        loop(watch=not a.no_watch)
    except KeyboardInterrupt:
        if _child is not None and _child.poll() is None:
            _child.terminate()
        say("停了(Ctrl+C)")
    finally:
        release_lock()
    return 0


if __name__ == "__main__":
    sys.exit(main())
