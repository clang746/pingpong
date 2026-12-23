"""固定入口:把"每次都变"的外网地址,藏在一个**永不变的网址**后面。

## 要解决什么

平台的外网地址是 Cloudflare 快速隧道给的(见 tunnel.py)。它**不限流量**,
但**每次重启都换一个新域名** —— 学生手里收藏的链接就废了,只能等管理员重发。

## 办法

ngrok 免费账号带一个**保留域名**(默认 https://yeah-lagoon-mop.ngrok-free.dev),
它是永不变的。让 ngrok 指向本机这个"门"(gate,默认 127.0.0.1:8622):

    学生 → 固定链接(ngrok) → 门 → 302 → 当前那份 Cloudflare 地址 → 平台

学生只记一个固定链接;管理员换了隧道也不影响。

## 为什么不让 ngrok 直接指向平台

ngrok 免费版**出站流量 1GB/月**。按实测量,开一段视频约 9.5MB(persons +
keypoints + 视频本体),1GB ≈ 只能开 108 次 —— 5 个人一人二十来次就用光。
门只回一个几百字节的 302,**视频字节全走 Cloudflare(不限量)**,ngrok 那
1GB 就只花在"跳转"上,够用几万次(ngrok 免费另有一条"20,000 请求/月",
一次进平台算一个请求,也够)。

## 代价(要知道)

受保护的资源在**另一个域名**上,而浏览器的 localStorage 是按域名隔离的。
这个平台的登录令牌(`pp_token`)就存在 localStorage 里,所以**隧道地址一变,
学生要重新登录一次**(不是每次都登,是"地址变了那一次")。
想连这个都免掉,只有一条路:固定域名 + Cloudflare 命名隧道,见 tunnel.py 文件尾。

## 用法

    python backend/gate.py              # 前台跑(它会自己把 ngrok 也拉起来)
    python backend/gate.py --dry-run    # 只打印将要执行的命令,不起
    python backend/gate.py status       # 看固定链接 + 现在跳去哪 + 通不通

环境变量:PINGPONG_GATE_PORT(门自己的端口,默认 8622)、
         PINGPONG_NGROK_URL(固定链接,默认见 DEFAULT_URL)、
         PINGPONG_NGROK(ngrok.exe 路径)、
         PINGPONG_PORT(平台端口,默认 8620,只用来判活)。
"""

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# 让 `python backend/gate.py` 也能 import 同目录的 tunnel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tunnel as T                                          # noqa: E402

DEFAULT_URL = "https://yeah-lagoon-mop.ngrok-free.dev"
BACKOFF_MIN, BACKOFF_MAX = 5, 300       # 秒:5 秒起翻倍,5 分钟封顶
HEALTHY_SECS = 600                      # 一次连续跑够这么久,退避回到起点
LIVE_CACHE = 20                         # 秒:"跳过去通不通"的结论缓存这么久
DUP_MARKS = ("ERR_NGROK_334", "is already online")
ONE_SESSION_MARKS = ("ERR_NGROK_108", "simultaneous ngrok agent sessions")

_child = None                           # 正在跑的 ngrok(Ctrl+C 时要带走它)
_live = {"at": 0.0, "ok": False, "target": ""}


# ------------------------------------------------------------ 配置 -----

def port():
    """门自己听哪个端口(不是平台端口)。"""
    return int(os.environ.get("PINGPONG_GATE_PORT", "8622"))


def public_url():
    """给学生用的**固定**链接。"""
    return os.environ.get("PINGPONG_NGROK_URL", DEFAULT_URL).rstrip("/")


def find_ngrok():
    """ngrok.exe 在哪。→ 路径 / None

    先 PINGPONG_NGROK、再 shutil.which、最后试商店版的固定位置
    (本机装的是商店版,在 WindowsApps 下是个"应用执行别名")——
    登录时拉起来的进程 PATH 不一定带它。
    """
    p = os.environ.get("PINGPONG_NGROK")
    if p and os.path.exists(p):
        return p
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
            "--url", public_url(),
            "--log", "stdout", "--log-format", "logfmt", "--log-level", "warn"]


_PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy",
               "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")


def child_env():
    """给 ngrok 用的环境变量:**摘掉代理**。

    ngrok 免费版走 http/s 代理直接报 ERR_NGROK_9009
    ("Running the agent with an http/s proxy is a Pay-as-you-go feature"),
    而登录/桌面环境里往往带着 http_proxy。ngrok 要的是直连,这台机器也直连得通
    (门判活用的就是直连),所以把代理变量拿掉再交给它。
    """
    env = dict(os.environ)
    for k in _PROXY_VARS:
        env.pop(k, None)
    return env


def _busy(p):
    """本机端口 p 上已经有人在听了吗。"""
    try:
        with socket.create_connection(("127.0.0.1", p), 1.0):
            return True
    except OSError:
        return False


def kill_stale_ngrok():
    """收掉上一次留下的 ngrok 孤儿。→ 收掉了几个

    Windows 上父进程被杀,子进程 ngrok **不会跟着死**。门(这个脚本)被强杀、
    或者蓝屏重启后残留,就会留下一个"还占着固定链接、但后面已经没有门"的
    ngrok —— 学生看到的是 502(不是 3200,更难看),而且**ngrok 免费账号同时
    只允许一个在线**,新起的门会被 ERR_NGROK_108 拒掉,一直等那个孤儿死。

    现在 ngrok 只服务于这个门(外网隧道已经改用 Cloudflare,见 tunnel.py),
    所以本机残留的 ngrok 一定是没用的,开机时直接收掉,不跟它客气。
    """
    try:
        r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq ngrok.exe"],
                           capture_output=True, text=True, timeout=20)
        if "ngrok.exe" not in (r.stdout or ""):
            return 0
        n = sum(1 for ln in r.stdout.splitlines() if ln.strip().startswith("ngrok.exe"))
        subprocess.run(["taskkill", "/IM", "ngrok.exe", "/F"],
                       capture_output=True, text=True, timeout=20)
        return max(n, 1)
    except Exception:
        return 0


# ------------------------------------------------------------ 跳转 -----

def target(force=False):
    """现在该跳到哪。→ (网址, 通不通)

    通不通**直接测行为**:拿地址去请求平台的 /api/status,200 才算通。
    结论缓存 LIVE_CACHE 秒 —— 每次点击都去测一遍太慢,但缓存太久又会在
    隧道刚好断掉时把学生送进一个打不开的页面。
    """
    u = T.current_url()
    if not u:
        return "", False
    now = time.time()
    if not force and _live["target"] == u and now - _live["at"] < LIVE_CACHE:
        return u, _live["ok"]
    ok = bool(T.status(timeout=4))
    _live.update(at=now, ok=ok, target=u)
    return u, ok


DOWN_PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>平台正在重连</title>
<style>
 body{margin:0;font:15px/1.7 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
      background:#f4f1e6;color:#241d10;display:flex;min-height:100vh;
      align-items:center;justify-content:center}
 .c{max-width:430px;padding:30px 34px;background:#fffdf6;border-radius:14px;
    box-shadow:0 2px 14px rgba(60,45,20,.10);border:1px solid #e6ddc6}
 h1{margin:0 0 10px;font-size:19px}
 p{margin:8px 0;color:#4a3f2c}
 .b{display:inline-block;margin-top:14px;padding:9px 18px;background:#245c3a;
    color:#fff;border-radius:9px;text-decoration:none;font-weight:600}
 .s{margin-top:14px;font-size:12.5px;color:#7a6c52}
</style>
<div class="c">
  <h1>平台正在重连，请稍等十几秒</h1>
  <p>管理端的对外地址刚刚换过，这个固定入口正在接上新的地址。</p>
  <p>页面每 10 秒自己重试一次；等不及就点下面这个按钮。</p>
  <a class="b" href="/">立即重试</a>
  <div class="s">如果一直这样，请把这句话发给管理员：<b>gate 一直没接上平台</b>。</div>
</div>
<script>setTimeout(function(){location.replace('/');},10000);</script>
</html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "pingpong-gate/1.0"

    def _send(self, code, body=b"", ctype="text/plain; charset=utf-8", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _go(self):
        path = self.path or "/"
        # 门自己的探针:给 status.py / 排查用,不跳
        if path.split("?")[0] == "/__gate":
            u, ok = target()
            body = ('{"fixed":"%s","target":"%s","ok":%s}'
                    % (public_url(), u, "true" if ok else "false")).encode("utf-8")
            return self._send(200, body, "application/json; charset=utf-8")

        u, ok = target()
        if not ok:
            return self._send(503, DOWN_PAGE.encode("utf-8"),
                              "text/html; charset=utf-8")
        # 把原样的路径和查询串带过去(深链接也能用);只允许站内相对路径,防开放跳转
        if not path.startswith("/") or path.startswith("//"):
            path = "/"
        return self._send(302, b"", extra={"Location": u + path})

    do_GET = _go
    do_HEAD = _go

    def log_message(self, fmt, *a):
        pass                                     # 别把访问日志灌进隧道日志


def serve(host="127.0.0.1"):
    """把门挂起来。→ httpd(调用方负责 serve_forever)。"""
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((host, port()), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


# ------------------------------------------------------------ 常驻 -----

def say(msg):
    print("%s  [gate] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def _announce(p, wait=45):
    """ngrok 起来以后看固定链接通不通,记一行。"""
    end = time.time() + wait
    while time.time() < end:
        if p.poll() is not None:
            return
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(public_url() + "/__gate",
                                         headers={"User-Agent": "pingpong-gate-check"})
            with opener.open(req, timeout=8) as r:
                if r.status == 200:
                    say("固定入口已通:%s → %s(现在跳去:%s)"
                        % (public_url(), "本机 %d" % port(), target()[0] or "还没地址"))
                    return
        except Exception:
            pass
        time.sleep(2)
    if p.poll() is None:
        say("ngrok 起了 %d 秒,还没确认固定链接能通 —— 看上面 ngrok 的输出" % wait)


def _run_once(cmd):
    """起一次 ngrok,把它的输出转进日志,直到它退出。

    → (退出码, 被拒的原因:"334" 地址已在线 / "108" 账号只能开一个 / None)
    """
    global _child
    _child = p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
        env=child_env())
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
        if p.poll() is None:
            p.kill()
        raise
    return p.wait(), why


def loop(cmd=None, rounds=None, sleep=time.sleep, run_once=None):
    """常驻:ngrok 退出就按退避重启。rounds / sleep / run_once 是给测试换的。"""
    run_once = run_once or _run_once
    wait, n = BACKOFF_MIN, 0
    say("固定入口:%s → 本机 %d;它跳去 tunnel.py 的当前地址"
        % (public_url(), port()))
    while rounds is None or n < rounds:
        n += 1
        c = cmd or command()
        say("起 ngrok:%s" % subprocess.list2cmdline(c))
        t0 = time.time()
        try:
            code, why = run_once(c)
        except OSError as e:              # ngrok.exe 找不到 / 起不来
            code, why = "起不来:%s" % e, None
        except Exception as e:
            code, why = "出错:%s: %s" % (type(e).__name__, e), None
        ran = time.time() - t0
        if ran >= HEALTHY_SECS:
            wait = BACKOFF_MIN
        if why == "334":
            say("固定链接已经有别的 ngrok 在线(ERR_NGROK_334)—— 不抢,%d 秒后再看" % wait)
        elif why == "108":
            say("这个 ngrok 账号同时只能开一个(ERR_NGROK_108)—— 这台或别的电脑上"
                "已经开着一个,%d 秒后再看" % wait)
        else:
            say("ngrok 退出了(%s,跑了 %.0f 秒),%d 秒后重启" % (code, ran, wait))
        sleep(wait)
        wait = min(wait * 2, BACKOFF_MAX)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if "--dry-run" in sys.argv:
        print("门会听:%s" % ("127.0.0.1:%d" % port()))
        print("固定链接:%s" % public_url())
        print("要执行的命令:%s" % subprocess.list2cmdline(command()))
        u, ok = target(force=True)
        print("现在跳去:%s(%s)" % (u or "(还没有地址)", "通" if ok else "不通"))
        return 0
    if "status" in sys.argv:
        u, ok = target(force=True)
        print("固定入口(发给组员的就是这个):%s" % public_url())
        print("它现在跳去:%s" % (u or "(还没有地址,看 tunnel.log)"))
        print("跳过去通不通:%s" % ("通" if ok else "不通"))
        return 0 if ok else 1

    # 门已经有别的实例在跑了?**先查这个,再动 ngrok** —— 反过来的话,第二个实例
    # 会把第一个的 ngrok 收掉,然后自己因为端口被占退出,结果一个都不剩。
    if _busy(port()):
        say("**本机 %d 已经被占** —— 门已经有一个在跑了,这个不起了(要换端口设 "
            "PINGPONG_GATE_PORT)" % port())
        return 1
    n = kill_stale_ngrok()
    if n:
        say("收掉了上次留下的 %d 个 ngrok 孤儿(它们占着固定链接但没有门)" % n)
    serve()
    if find_ngrok() is None:
        say("**找不到 ngrok.exe** —— 固定入口起不来。装一个,或设 PINGPONG_NGROK 指路径。")
    try:
        loop()
    except KeyboardInterrupt:
        pass
    finally:
        if _child and _child.poll() is None:
            _child.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
