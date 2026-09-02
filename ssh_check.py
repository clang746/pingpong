#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断 SSH 到底能不能连上,连不上是卡在哪一环。

    python ssh_check.py
    python ssh_check.py --user 你的用户名
    python ssh_check.py --host 别的服务器 --port 2222

## 为什么要分这么多步

"连不上"有五六种完全不同的原因,处理方式也完全不同:

  - 域名解析不了            → DNS 问题
  - 解析到 IPv6 但本地没 v6 → 报「Network is unreachable」,加 -4 就好
  - 本机出站 22 被封        → 换网络
  - 服务器那侧过滤 22       → 要校园网/VPN,或者端口不是 22
  - 端口通但认证失败        → 密钥或用户名不对

**光看一句报错分不清是哪种。** 所以这里逐环测,每环都给出下一步该干什么。
关键是第 3 步的**对照测试**:同时测一个已知开放 SSH 的公网主机,
用来区分「你出不去」和「它不让进」—— 少了这一步,两种情况的现象一模一样。
"""

import argparse
import os
import re
import socket
import subprocess
import sys

DEFAULT_HOST = "gemini.sufe.edu.cn"
DEFAULT_KEY = os.path.expanduser(os.path.join("~", ".ssh", "pingpong_id_rsa"))
CONTROL_HOST = "github.com"          # 已知开放 22 的公网主机,用作对照
ALT_PORTS = [22, 2222, 2022, 10022, 22022, 8022, 222]
# 服务商给的默认用户名就这么几种;真实用户名以平台里写的为准
GUESS_USERS = ["root", "ubuntu", "admin", "centos"]

OK, BAD, WARN = "[通]", "[不通]", "[注意]"


def line(t=""):
    print(t, flush=True)


def head(n, t):
    line()
    line("-" * 66)
    line(" 第 %d 步  %s" % (n, t))
    line("-" * 66)


def tcp(host, port, timeout=6):
    """→ (能连上吗, 说明)。分清超时和拒绝:超时=防火墙丢包,拒绝=端口没服务。"""
    sk = socket.socket()
    sk.settimeout(timeout)
    try:
        sk.connect((host, port))
        try:
            b = sk.recv(80).decode("utf-8", "replace").strip()
        except Exception:
            b = ""
        return True, b
    except socket.timeout:
        return False, "超时(防火墙在丢包,不是没服务)"
    except ConnectionRefusedError:
        return False, "被拒绝(能到达,但这个端口没开服务)"
    except OSError as e:
        return False, "%s: %s" % (type(e).__name__, e)
    finally:
        sk.close()


def step1_dns(host):
    head(1, "域名解析")
    v4 = v6 = None
    try:
        v4 = socket.getaddrinfo(host, None, socket.AF_INET)[0][4][0]
        line("  %s IPv4  %s" % (OK, v4))
    except Exception as e:
        line("  %s IPv4  解析失败:%s" % (BAD, e))
    try:
        v6 = socket.getaddrinfo(host, None, socket.AF_INET6)[0][4][0]
        line("  %s IPv6  %s" % (WARN, v6))
        line("        有 AAAA 记录。ssh 会**优先试 IPv6**,")
        line("        如果本机没有 v6 就会报「Network is unreachable」——")
        line("        那不是服务器的问题,加 -4 强制走 IPv4 即可。")
    except Exception:
        line("  [无]  IPv6  没有 AAAA 记录")
    return v4, v6


def step2_where():
    head(2, "你现在在哪个网")
    ssid = ""
    try:
        out = subprocess.run(["netsh", "wlan", "show", "interfaces"],
                             capture_output=True, text=True,
                             encoding="gbk", errors="replace",
                             timeout=20).stdout or ""
        m = re.search(r"^\s*SSID\s*:\s*(.+)$", out, re.M)
        if m:
            ssid = m.group(1).strip()
            line("  当前 WiFi:%s" % ssid)
    except Exception:
        pass
    org = ip = ""
    try:
        sk = socket.socket()
        sk.settimeout(8)
        sk.connect(("ipinfo.io", 80))
        sk.sendall(b"GET /json HTTP/1.1\r\nHost: ipinfo.io\r\n"
                   b"User-Agent: curl/8\r\nConnection: close\r\n\r\n")
        buf = b""
        while True:
            x = sk.recv(4096)
            if not x:
                break
            buf += x
        sk.close()
        t = buf.decode("utf-8", "replace")
        ip = (re.search(r'"ip":\s*"([^"]+)"', t) or [None, ""])[1] \
            if re.search(r'"ip":\s*"([^"]+)"', t) else ""
        ip = re.search(r'"ip":\s*"([^"]+)"', t)
        ip = ip.group(1) if ip else ""
        o = re.search(r'"org":\s*"([^"]+)"', t)
        org = o.group(1) if o else ""
        line("  出口 IP :%s   %s" % (ip, org))
    except Exception as e:
        line("  出口 IP 查不到:%s" % e)
    carrier = bool(re.search(r"mobile|unicom|telecom|chinanet", org, re.I))
    campus = bool(re.search(r"educat|cernet|university|CERNET", org, re.I))
    # **查不到出口 IP 不等于"在校园网"。** 第一版这里只有 carrier/campus 两个
    # 布尔量,ipinfo 一超时两个都是 False,结论就滑进"你已经在教育网上了" ——
    # 明明 SSID 写着 sufe-cmcc-1x。不知道要如实说不知道。
    known = bool(org)
    if not known and ssid:
        # 退而求其次:SSID 里带运营商名的,基本可以断定是运营商网
        if re.search(r"cmcc|unicom|tel(ecom)?-|chinanet", ssid, re.I):
            carrier, known = True, True
            line("  (出口 IP 查不到,按 WiFi 名「%s」判断为运营商网络)" % ssid)
    if not known:
        line("  %s 查不到出口 IP,也认不出 WiFi —— 现在算不算校园网**不确定**。"
             % WARN)
    if carrier:
        line("  %s 这是**运营商**网络。SSID 里带 sufe 不代表是校园网 ——" % WARN)
        line("        cmcc / tel / unicom 都是运营商在校内架的,")
        line("        流量从运营商出去,学校一律当校外。")
    elif campus:
        line("  %s 教育网出口,校内资源应该能访问。" % OK)
    # 附近有没有真正的校园网 SSID
    try:
        out = subprocess.run(["netsh", "wlan", "show", "networks"],
                             capture_output=True, text=True,
                             encoding="gbk", errors="replace",
                             timeout=20).stdout or ""
        all_ssid = [s.strip() for s in re.findall(r"SSID\s+\d+\s*:\s*(.+)", out)]
        good = [s for s in all_ssid
                if re.search(r"sufe|edu", s, re.I)
                and not re.search(r"cmcc|tel|unicom|guest", s, re.I)]
        if all_ssid:
            line("  附近的网:%s" % "、".join(all_ssid))
        if good and carrier:
            line("  %s 可以切到:%s  (这些才是校园网本身)" % (OK, "、".join(good)))
    except Exception:
        pass
    return carrier, campus, known


def step3_ports(ip, host, ports):
    head(3, "端口探测(带对照)")
    line("  先测一个已知开放 SSH 的公网主机,用来区分")
    line("  「你这边出不去」和「服务器那边不让进」:")
    ok, info = tcp(CONTROL_HOST, 22)
    line("    %s %s:22  %s" % (OK if ok else BAD, CONTROL_HOST, info[:44]))
    egress_ok = ok
    line()
    line("  再测目标:")
    open_ports = []
    for p in ports:
        ok, info = tcp(ip, p)
        line("    %s %s:%-6d %s" % (OK if ok else BAD, ip, p, info[:44]))
        if ok:
            open_ports.append(p)
    return egress_ok, open_ports


def step4_ssh(host, port, key, users):
    head(4, "实际握手")
    if not os.path.exists(key):
        line("  %s 私钥不存在:%s" % (BAD, key))
        return None
    line("  用私钥 %s" % key)
    got = None
    for u in users:
        cmd = ["ssh", "-4", "-p", str(port),
               "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
               "-o", "StrictHostKeyChecking=accept-new",
               "-o", "PasswordAuthentication=no",
               "-i", key, "%s@%s" % (u, host), "echo __OK__"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=30)
        except subprocess.TimeoutExpired:
            line("    %s %-8s 超时" % (BAD, u))
            continue
        out = (r.stdout or "") + (r.stderr or "")
        if "__OK__" in out:
            line("    %s %-8s **连上了**" % (OK, u))
            got = u
            break
        first = out.strip().splitlines()
        first = first[-1][:56] if first else "(无输出)"
        # 认证失败 = 端口通、密钥或用户名不对,这是**好消息**
        if re.search(r"Permission denied|publickey", out):
            line("    %s %-8s 认证被拒(说明端口是通的,只是用户名/密钥不对)"
                 % (WARN, u))
        else:
            line("    %s %-8s %s" % (BAD, u, first))
    return got


def verdict(v4, v6, carrier, campus, known, egress_ok, open_ports,
            user, port):
    head(5, "结论")
    if user:
        line("  可以连了。命令:")
        line()
        line("    ssh -4 -i \"%s\" %s@%s%s"
             % (DEFAULT_KEY, user, DEFAULT_HOST,
                "" if port == 22 else " -p %d" % port))
        line()
        return
    if not open_ports:
        if not egress_ok:
            line("  你这边**出站 22 被封**(对照主机也连不上)。")
            line("  → 换个网络,或者问网管开放出站 22。")
        elif carrier:
            line("  服务器那侧过滤了 SSH,而你现在在**运营商网络**上。")
            line("  → 这是最常见的情况:校内服务器只对校园网开放。")
            line()
            line("  按顺序试:")
            line("    1. 切到 WiFi「sufe1x」(不是 sufe-cmcc-1x/tel/unicom),")
            line("       用校园账号做 802.1x 认证,然后重跑本脚本")
            line("    2. 或者连学校 VPN")
            line("    3. 如果平台给的是**非 22 端口**或跳板机,")
            line("       用 --port 指定后再测")
        elif campus:
            line("  端口全部不通,但你**确实**在校园网/教育网出口上。")
            line("  → 那就不是网络位置的问题,大概率 SSH 不在 22 端口,")
            line("     或者要走跳板机。去平台工作台看「SSH 连接」说明:")
            line("       python ssh_check.py --port 端口号 --user 用户名")
        else:
            line("  端口全部不通,而**现在算不算校园网没查出来**。")
            line("  先确认这一点再往下判断,不要瞎猜:")
            line("    - WiFi 名里带 cmcc / tel / unicom 的都是运营商网,算校外")
            line("    - 「sufe1x」这种不带运营商名的才是校园网本身")
            line("  切到校园网后重跑本脚本;如果那时仍不通,")
            line("  再去平台工作台拿端口号和用户名。")
    else:
        line("  端口 %s 是通的,但没认证成功。" % ",".join(str(p) for p in open_ports))
        line("  → 用户名不对。真实用户名在平台工作台里,拿到后:")
        line("       python ssh_check.py --user 真实用户名")
    if v6 and not v4:
        line()
        line("  另外:这个域名只有 IPv6,而 ssh 默认可能选错协议族。")


def main():
    ap = argparse.ArgumentParser(description="诊断 SSH 连不上卡在哪一环")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=None, help="只测这个端口")
    ap.add_argument("--user", default=None, help="已知用户名就直接给")
    ap.add_argument("--key", default=DEFAULT_KEY)
    a = ap.parse_args()

    line("=" * 66)
    line("  SSH 连通性诊断  ->  %s" % a.host)
    line("=" * 66)
    v4, v6 = step1_dns(a.host)
    if not v4 and not v6:
        line()
        line("域名解析不了,后面没法测。先检查网络和 DNS。")
        return 1
    carrier, campus, known = step2_where()
    ports = [a.port] if a.port else ALT_PORTS
    egress_ok, open_ports = step3_ports(v4 or a.host, a.host, ports)
    user = None
    if open_ports:
        users = [a.user] if a.user else GUESS_USERS
        user = step4_ssh(a.host, open_ports[0], a.key, users)
    else:
        head(4, "实际握手")
        line("  没有端口通,跳过。")
    verdict(v4, v6, carrier, campus, known, egress_ok, open_ports,
            user, open_ports[0] if open_ports else 22)
    line()
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
