#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一个入口看清楚系统在干什么。

    python status.py            # 看状态
    python status.py --net      # 额外测服务器连通性(慢几秒)

分七块:后台任务 / 标注平台 / 网上素材 / 剪辑判据 / 机器资源 /
服务器连通性 / 待办。
**只读,不改任何东西** —— 随时可以跑,跑多少次都行。
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))
sys.path.insert(0, os.path.join(HERE, "analysis"))

SERVER = "gemini.sufe.edu.cn"
KEY = os.path.expanduser(os.path.join("~", ".ssh", "pingpong_id_rsa"))


def line(t=""):
    print(t, flush=True)


def warn(t):
    """红字。只在真的终端上色 —— 重定向到文件时不要留一堆转义符。"""
    _color(t, 31)


def note(t):
    """黄字:值得看一眼,但不用马上动手(比如"在跑但慢")。"""
    _color(t, 33)


def _color(t, code):
    try:
        tty = sys.stdout.isatty()
    except Exception:
        tty = False
    print(("\033[%dm%s\033[0m" % (code, t)) if tty else t, flush=True)


def _alarms(rows, skip=()):
    """任务-005:处理程序卡住要有人知道。有问题才出声,正常时不啰嗦。

    **红字只留给"真卡住 / 进程没了"。** 早就不跑了的任务(停用的 auto_harvest)
    一律不出声;"在跑但慢"只给一行黄字 —— 它是被抢了资源,等就行,报成红字
    会让人把这一整块当噪声跳过。
    """
    try:
        import heartbeat
        al = heartbeat.alerts(rows)
    except Exception as e:
        warn("  ⚠ 卡死检查没跑起来:%s" % str(e)[:60])
        return
    al = [x for x in al if not any(x[1].startswith(n + ":") for n in skip)]
    if not al:
        return
    bad = [x for x in al if x[0] == "bad"]
    if bad:
        warn("  ⚠ 处理程序可能卡住了 —— 下面这条要人去看:")
    else:
        note("  · 后台任务有点慢,不用急:")
    for lv, msg in al:
        if lv == "bad":
            warn("      [急] %s" % msg)
        else:
            note("      %s" % msg)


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
    # 先看心跳 —— 光看进程在不在,分不出"正常在跑"和"卡住了",
    # 而卡住才是最需要人介入的情况。
    try:
        sys.path.insert(0, os.path.join(HERE, "backend"))
        import heartbeat
        hb = heartbeat.read_all()
        if hb:
            try:
                import autostart as AS
            except Exception:
                AS = None
            clipped = set()
            for name, d, st in hb:
                # **心跳和进程打架时以进程为准,并把矛盾说出来。**
                # 几个同名任务写同一个心跳文件会互相覆盖:留下的 pid 可能属于
                # 已经退出的那一个,于是明明有人在跑,心跳却说"进程没了"。
                if AS is not None and "进程没了" in st:
                    live = AS.running_pids(name + ".py")
                    if live:
                        st += "  —— 但确实有 %s 在跑(PID %s)," \
                              "心跳被同名任务覆盖了" % (
                                  name, ",".join(map(str, live)))
                        clipped.add(name)
                line("  %-20s %s" % (name, st))
                for k in ("阶段", "进度", "当前", "结果"):
                    if d.get(k):
                        line("      %s: %s" % (k, str(d[k])[:56]))
                # 任务-005:卡在某个视频里的时候心跳还在跳,"多久没更新"看不出来,
                # 得把这一段的耗时摆出来。
                if d.get("阶段") == "处理中":
                    line("      这一段已经处理了 %.0f 分钟(上限 %.0f 分钟)"
                         % (float(d.get("当前视频秒") or 0) / 60.0,
                            float(d.get("当前视频上限秒") or 0) / 60.0))
            line()
            _alarms(hb, skip=clipped)
    except Exception as e:
        line("  (心跳读不到:%s)" % str(e)[:40])
    # GPU 锁:同一时刻只允许一个重活跑在显卡上
    try:
        import gpu_lock
        d, msg = gpu_lock.status()
        line("  GPU 锁:%s" % msg)
        line()
    except Exception:
        pass
    # **不要用 wmic**:Windows 11 上已经没有这个命令了(实测 WinError 2),
    # 而它一报错整段进程信息就没了 —— 界面上只剩一行"查不到进程",
    # 看的人根本不知道后台到底在不在跑。改走 autostart.running_pids(PowerShell CIM)。
    found = {}
    try:
        import autostart as AS
        for k, _desc in JOBS:
            pids = AS.running_pids(k)
            if pids:
                found[k] = [str(x) for x in pids]
    except Exception as e:
        line("  查不到进程:%s" % str(e)[:60])
        return
    for k, desc in JOBS:
        pids = found.get(k)
        if pids and len(pids) > 1:
            # 同一个任务跑好几份不是"更保险",是事故:两个 worker 抢库抢 GPU,
            # 两个 server 抢不到端口会当场退出。必须一眼看得出来。
            line("  [跑了%d份] %-16s %s  (PID %s)  <- 停掉多余的"
                 % (len(pids), k, desc, ",".join(pids)))
        elif pids:
            line("  [在跑] %-20s %s  (PID %s)" % (k, desc, ",".join(pids)))
        else:
            line("  [停了] %-20s %s" % (k, desc))
    # 开机自启:装没装、上次触发拉起了谁。**这是给用户看的唯一入口** ——
    # 不显示的话,装没装、有没有生效,除了翻计划任务没有别的办法知道。
    try:
        import autostart as AS
        info = AS.task_info()
        sp = AS.startup_path()
        in_startup = bool(sp and os.path.exists(sp))
        line()
        if info.get("装没装") or in_startup:
            # 两种装法都要认。计划任务在有的机器上要管理员(实测"拒绝访问"),
            # 那时装的是启动文件夹里的 .cmd —— 只认前者会报"没装",
            # 而人明明装过,那比不显示更糟。
            how = ("计划任务「%s」" % AS.TASK_NAME) if info.get("装没装") else "启动文件夹"
            line("  开机自启:已装(%s,登录时触发)" % how)
            if in_startup:
                line("      启动项: %s" % sp)
            for kk in ("上次触发", "上次结果"):
                if info.get(kk):
                    line("      %s: %s" % (kk, info[kk]))
            lt = AS.last_trigger()
            if lt:
                line("      上次拉起: %s" % lt)
        else:
            line("  开机自启:**没装** —— 关机再开机后平台不会自己起来。")
            line("      装: python backend/autostart.py install")
    except Exception as e:
        line("  (自启状态读不到:%s)" % str(e)[:40])
    # 外网隧道(Cloudflare Tunnel,见 tunnel.py 文件头为什么从 ngrok 换过来):
    # 组员不在同一个 WiFi 里,全靠这个地址进平台。
    # **看行为不看进程**:拿当前地址去请求平台自己的 /api/status,200 才算通。
    try:
        import tunnel as TN
        rows = TN.status()          # 内部带一次外网探测,不通时会等几秒
        t = TN.online(rows=rows)
        if t:
            line("  外网隧道:%s → %s" % t)
        elif TN.current_url():
            line("  外网隧道:**没通** —— 地址是 %s,但打不开平台"
                 % TN.current_url())
            line("      (cloudflared 或平台服务没在跑?看 logs/tunnel.log)")
        else:
            line("  外网隧道:**没开** —— 组员在外网打不开平台")
            line("      开: python backend/run_detached.py tunnel")
    except Exception as e:
        line("  (隧道状态读不到:%s)" % str(e)[:40])
    # (以前这里还查"固定入口" gate.py。换成 Cloudflare 自己的域名后它没用了,
    #  2026-10-29 用户说废弃,已搬进 _已废弃/backend/。)


# --- 2.5 团队这周标了多少(只算人手标的)---------------------------------
def team():
    head("2.5 团队这周标了多少(只算人手标的,脚本写进去的不算)")
    try:
        import db as D
        import team_activity as TA
        for ln in TA.text(TA.summary(D.init())):
            line(ln)
    except Exception as e:
        line("  (算不出来:%s)" % str(e)[:60])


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


# --- 2b. 备份 ---------------------------------------------------------------
# 30 分钟一份,容一次漏 → 超过 90 分钟没备份就报警。
# **口径和 backend/autostart.py 的 _backup_line() 一致**(那边是简版)。
BACKUP_STALE_MIN = 90


def backups():
    head("2b. 备份(组员标注的保命绳)")
    import db as D
    line("  目录: %s" % D.BACKUP_DIR)
    at, why = None, ""
    try:
        with open(os.path.join(D.BACKUP_DIR, ".last_backup.json"),
                  encoding="utf-8") as f:
            d = json.load(f)
        at = float(d.get("at") or 0) or None
        why = d.get("why") or ""
    except Exception:
        at = None
    if at is None:
        # 老版本没有状态文件(或者文件被删了):退回看目录里最新的 .db
        try:
            cands = [os.path.join(D.BACKUP_DIR, f)
                     for f in os.listdir(D.BACKUP_DIR) if f.endswith(".db")]
            at = max(os.path.getmtime(p) for p in cands) if cands else None
        except Exception:
            at = None
    if at is None:
        line("  **⚠ 一份备份都没有** —— 组员的标注没有任何副本,"
             "先去看 logs\\server.log(以及 server.1.log)里的「[警告] 备份失败」")
        return
    mins = (time.time() - at) / 60
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(at))
    tail = ("、%s" % why) if why else ""
    if mins > BACKUP_STALE_MIN:
        line("  **⚠ 备份停了 %.0f 分钟**(上次 %s%s)" % (mins, stamp, tail))
        line("     平台可能卡住了,或者待机醒来备份线程没动。"
             "日志里搜「[backup]」看心跳还在不在(日志会轮转,也看看 server.1.log):")
        line("     findstr backup E:\\pingpong_data\\logs\\server.log "
             "E:\\pingpong_data\\logs\\server.1.log")
    else:
        line("  ✓ 最近一份备份 %.0f 分钟前(%s%s)" % (mins, stamp, tail))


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


# --- 3.5 剪辑判据 ---------------------------------------------------------
def criteria():
    head("4. 剪辑判据(决定哪些素材进标注队列)")
    try:
        sys.path.insert(0, os.path.join(HERE, "analysis"))
        import shot_split as S
    except Exception as e:
        line("  读不到判据:%s" % str(e)[:50])
        return
    line("  整片一票否决:")
    line("     渲染/动画      零梯度像素 >= %.0f%%" % (100 * S.ANIM_ZERO_GRAD_MAX))
    line("     整片没见过球    球飞上限 < %.2f 次/秒(仅网上素材)" % S.BALL_ANY_MIN)
    line("  窗口级肯定(三条依据不同,满足一条即留):")
    line("     挥拍达标       腕速 >= %.2f" % S.SWING_SPEED_MIN)
    line("     胯在动         >= %.2f" % S.HIP_MOVE_CONFIRM)
    line("     球在飞         >= %.1f 次/秒(链长 >= %d)"
         % (S.BALL_FLIGHT_CONFIRM, S._FLIGHT_MIN_LEN))
    line("  碎片化:单机位 >= %.0fs 且最长段 >= %.0fs"
         % (S.MIN_TOTAL_S, S.MIN_LONGEST_S))
    line()
    import json
    fp = os.path.join(HERE, "analysis", "clip_regression_last.json")
    if not os.path.exists(fp):
        line("  **还没在回归集上验证过。** 跑:")
        line("     python analysis/clip_regression.py --quick")
        return
    try:
        d = json.load(open(fp, encoding="utf-8"))
    except Exception:
        line("  回归结果读不出")
        return
    line("  上次验证 %s(%d 个样本%s):"
         % (d.get("时间", "?"), d.get("样本数", 0),
            ",子集" if d.get("子集") else ",全集"))
    kill = d.get("误杀好素材", 0)
    line("     判对 %d | %s误杀好素材 %d%s | 漏网 %d | 崩溃 %d"
         % (d.get("判对", 0), "**" if kill else "", kill, "**" if kill else "",
            d.get("漏网坏素材", 0), d.get("崩溃", 0)))
    line("     好素材保留 %d 秒" % d.get("好素材保留秒", 0))
    # 判据改过但没重验的话,上面的数字是过期的 —— 必须提示
    cur = {"腕速": S.SWING_SPEED_MIN, "板每秒": S.SWING_PEAKS_PER_S,
           "胯速肯定": S.HIP_MOVE_CONFIRM, "球飞肯定": S.BALL_FLIGHT_CONFIRM,
           "整片球下限": S.BALL_ANY_MIN, "动画零梯度": S.ANIM_ZERO_GRAD_MAX}
    old_ = d.get("判据") or {}
    diff = [k for k in cur if abs(float(cur[k]) - float(old_.get(k, -999))) > 1e-9]
    if diff:
        line()
        line("  **判据在验证之后改过(%s),上面的结果已过期。**"
             % "、".join(diff))
        line("     重跑:python analysis/clip_regression.py --quick")


# --- 4. 机器资源 ------------------------------------------------------------
class _MEM(object):
    pass


def tokens():
    head("4.5 界面设计变量(webapp/ui/tokens.css)")
    # **这一节存在的唯一理由:回退值会把 404 吞掉。**
    # 页面里写的是 `var(--text, #2a2419)`,样式表加载不上也不会白屏 —— 好事,
    # 但坏处是**没人会发现它没加载**。平时无害,换装那天就是
    # 「改了 tokens.css 全站没反应」,而且查不出为什么。
    # 所以平时就把它显式报出来。
    import analysis.check_tokens as CT  # noqa: F401  (放函数里,免得拖慢别的节)
    live, why = CT.serving_check()
    if live:
        line("  正式服务已在提供:%s" % why)
    elif live is None:
        line("  没查成:%s" % why)
    else:
        line("  **没生效**:%s" % why.split("\n")[0])
        line("     现在页面走 var() 的回退值,外观和原来一样、不会白屏;")
        line("     但改 tokens.css 不会有任何效果。重启服务即可。")


def machine():
    head("5. 机器资源")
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
    head("6. 部署目标服务器 " + SERVER)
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


def growth():
    head("6.5 用户成长记录")
    import db as D
    con = D.init()
    n = con.execute("SELECT COUNT(*) c FROM growth_metrics").fetchone()["c"]
    nu = con.execute("SELECT COUNT(DISTINCT uploader_id) c"
                     " FROM growth_metrics").fetchone()["c"]
    line("  已入记录的视频 %d 个,涉及 %d 位用户" % (n, nu))
    # **这个数字小是正常的,不是 bug。** 成长记录只统计用户自己上传的;
    # 网上爬来的素材没有上传者,不属于任何人的训练记录。
    web = con.execute("SELECT COUNT(*) c FROM videos"
                      " WHERE uploader_id IS NULL").fetchone()["c"]
    line("  (另有 %d 个视频没有上传者 —— 网上爬的素材,"
         "只进标注队列不进任何人的记录)" % web)
    for r in con.execute("SELECT week, COUNT(*) n FROM growth_metrics"
                         " GROUP BY week ORDER BY week DESC LIMIT 4"):
        line("     %s  %d 个视频" % (r["week"], r["n"]))
    try:
        sys.path.insert(0, os.path.join(HERE, "backend"))
        import llm_summary as L
        ok, info = L.available()
        line("  本地模型:%s —— %s" % ("可用" if ok else "不可用", info))
        if not ok:
            line("     模型缺席时数据照常显示,只是没有那段文字总结。")
    except Exception as e:
        line("  本地模型:查不了(%s)" % str(e)[:50])


def todo():
    head("7. 接下来要做的")
    for i, (what, why) in enumerate(TODO, 1):
        line("  %d) %s" % (i, what))
        line("     %s" % why)


def main():
    ap = argparse.ArgumentParser(description="一个入口看清系统状态")
    ap.add_argument("--net", action="store_true", help="额外测服务器连通性")
    a = ap.parse_args()
    for fn in (jobs, platform, backups, team, harvest, criteria, tokens, growth, machine):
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
