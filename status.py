#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一个入口看清楚系统在干什么。

    python status.py            # 看状态
    python status.py --net      # 额外测服务器连通性(慢几秒)

分六块:后台任务 / 标注平台 / 网上素材 / 机器资源 / 服务器连通性 / 待办。
**只读,不改任何东西** —— 随时可以跑,跑多少次都行。
"""

import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))
sys.path.insert(0, os.path.join(HERE, "analysis"))

SERVER = "gemini.sufe.edu.cn"
KEY = os.path.expanduser(os.path.join("~", ".ssh", "pingpong_id_rsa"))


def line(t=""):
    print(t, flush=True)


def head(t):
    line()
    line("=" * 68)
    line("  " + t)
    line("=" * 68)


# --- 1. 后台任务 ------------------------------------------------------------
JOBS = [
    ("server.py", "网站后端(手机/电脑访问标注平台)"),
    ("worker.py", "姿态分析队列(给视频生成骨架)"),
    ("auto_harvest.py", "自动从网上找素材"),
    ("process_pending.py", "处理已下载但没筛过的原片"),
]


def jobs():
    head("1. 后台任务")
    try:
        out = subprocess.run(
            ["wmic", "process", "where", "name='python.exe'",
             "get", "ProcessId,CommandLine"],
            capture_output=True, text=True, encoding="gbk", errors="replace",
            timeout=30).stdout or ""
    except Exception as e:
        line("  查不到进程:%s" % e)
        return
    found = {}
    for ln in out.splitlines():
        for k, _ in JOBS:
            if k in ln:
                m = re.search(r"(\d+)\s*$", ln.strip())
                found.setdefault(k, []).append(m.group(1) if m else "?")
    for k, desc in JOBS:
        pids = found.get(k)
        if pids:
            line("  [在跑] %-20s %s  (PID %s)" % (k, desc, ",".join(pids)))
        else:
            line("  [停了] %-20s %s" % (k, desc))


# --- 2. 标注平台 ------------------------------------------------------------
ZH = {"accepted": "排队等分析", "processing": "正在分析",
      "processed": "分析完成,可标注", "rejected": "不合格",
      "failed": "处理失败"}


def platform():
    head("2. 标注平台")
    import db as D
    con = D.init()
    tot = 0
    for r in con.execute("SELECT status,COUNT(*) n FROM videos"
                         " GROUP BY 1 ORDER BY n DESC"):
        line("  %-12s %4d 个   %s" % (r["status"], r["n"],
                                      ZH.get(r["status"], "")))
        tot += r["n"]
    line("  %-12s %4d 个" % ("合计", tot))
    line()
    n_lab = con.execute("SELECT COUNT(*) n FROM labels"
                        " WHERE deleted_at IS NULL").fetchone()["n"]
    done = con.execute("SELECT COUNT(*) n FROM videos"
                       " WHERE label_status='done'").fetchone()["n"]
    void = con.execute("SELECT COUNT(*) n FROM videos"
                       " WHERE label_status='void'").fetchone()["n"]
    line("  人工标注 %d 条 | 标完的视频 %d 个 | 作废 %d 个" % (n_lab, done, void))


# --- 3. 网上素材 ------------------------------------------------------------
def harvest():
    head("3. 网上素材(隔离的试验库,不和主库混)")
    import import_trial as IT
    ct = IT.tdb()
    tot = ct.execute("SELECT COUNT(*) n FROM candidates").fetchone()["n"]
    pend = ct.execute("SELECT COUNT(*) n FROM candidates"
                      " WHERE reason IS NULL").fetchone()["n"]
    ready = 0
    for r in ct.execute("SELECT local_path FROM candidates"
                        " WHERE reason IS NULL AND local_path IS NOT NULL"):
        if r["local_path"] and os.path.exists(r["local_path"]):
            ready += 1
    line("  候选合计 %d | 待处理 %d(其中 %d 个原片已在盘上,不用重下)"
         % (tot, pend, ready))
    line()
    line("  已处理的结果:")
    for r in ct.execute("SELECT reason,COUNT(*) n FROM candidates"
                        " WHERE reason IS NOT NULL"
                        " GROUP BY 1 ORDER BY n DESC LIMIT 6"):
        line("     %3d 个  %s" % (r["n"], (r["reason"] or "")[:52]))


# --- 4. 机器资源 ------------------------------------------------------------
class _MEM(object):
    pass


def machine():
    head("4. 机器资源")
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("t", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong),
                    ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong),
                    ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong),
                    ("f", ctypes.c_ulonglong)]
    try:
        s = MS()
        s.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        line("  内存  总 %.1fG / 可用 %.1fG / 占用 %d%%"
             % (s.t / 2 ** 30, s.a / 2 ** 30, s.dwMemoryLoad))
        if s.a / 2 ** 30 < 2.0:
            line("        低于 2G 时新任务会自动等待,不会硬撞 OOM")
    except Exception as e:
        line("  内存读取失败:%s" % e)
    import paths
    try:
        u = shutil.disk_usage(paths.DATA_ROOT)
        line("  磁盘  总 %.0fG / 可用 %.1fG   (采集下限 3.0G)"
             % (u.total / 2 ** 30, u.free / 2 ** 30))
    except Exception as e:
        line("  磁盘读取失败:%s" % e)


# --- 5. 服务器 --------------------------------------------------------------
def net():
    head("5. 部署目标服务器 " + SERVER)
    import socket
    try:
        ip = socket.gethostbyname(SERVER)
        line("  解析到 %s" % ip)
    except Exception as e:
        line("  解析失败:%s" % e)
        return
    for port, what in ((22, "SSH"), (443, "网页")):
        sk = socket.socket()
        sk.settimeout(6)
        try:
            sk.connect((ip, port))
            line("  端口 %-4d %-4s 开放" % (port, what))
        except Exception as e:
            line("  端口 %-4d %-4s 不通 (%s)" % (port, what, type(e).__name__))
        finally:
            sk.close()
    # 自己的出口 IP —— 用来判断现在算不算校园网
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
        myip = re.search(r'"ip":\s*"([^"]+)"', t)
        org = re.search(r'"org":\s*"([^"]+)"', t)
        if myip:
            o = org.group(1) if org else ""
            line("  你的出口 IP %s   %s" % (myip.group(1), o))
            if re.search(r"mobile|unicom|telecom|chinanet", o, re.I):
                line("        这是运营商网络,学校当校外。")
                line("        要连 SSH 得切到 WiFi「sufe1x」(校园网本身)")
            elif re.search(r"educat|cernet|university", o, re.I):
                line("        教育网出口,应该能连 SSH")
    except Exception as e:
        line("  出口 IP 查不到:%s" % e)
    line()
    line("  私钥 %s  %s" % (KEY, "已就位" if os.path.exists(KEY) else "不存在"))


# --- 6. 待办 ----------------------------------------------------------------
TODO = [
    ("继续标注",
     "标注台的未标注框现在按进度倒序,快标完的排最前 —— 接着标最省力"),
    ("等 worker 清完队列",
     "清完后 process_pending 自动继续处理剩下的原片,不用管"),
]
# 已搁置:部署到 gemini.sufe.edu.cn。
# 校内服务器只对校园网开放,而当前只能用运营商 WiFi(cmcc/tel/unicom),
# 切不到 sufe1x。等能上校园网了再跑 ssh_check.py。


def todo():
    head("6. 接下来要做的")
    for i, (what, why) in enumerate(TODO, 1):
        line("  %d) %s" % (i, what))
        line("     %s" % why)


def main():
    ap = argparse.ArgumentParser(description="一个入口看清系统状态")
    ap.add_argument("--net", action="store_true", help="额外测服务器连通性")
    a = ap.parse_args()
    for fn in (jobs, platform, harvest, machine):
        try:
            fn()
        except Exception as e:
            line("  [这一节出错] %s: %s" % (fn.__name__, e))
    if a.net:
        try:
            net()
        except Exception as e:
            line("  [连通性检查出错] %s" % e)
    else:
        line()
        line("  (加 --net 可以顺带测服务器连通性)")
    todo()
    line()
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
