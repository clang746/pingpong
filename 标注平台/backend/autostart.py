#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""开机(登录)自动把平台拉起来 —— 装/拆/看状态/执行,都在这一个文件里。

## 为什么要有

2026-09-20 查出来:服务从 01:20 停到 10:55,原因是**电脑关机了**
(Windows 事件 1074)。这期间标注台打不开、上传进不来,而没有任何人知道 ——
组员那边只会看到"页面打不开",不会有人想到是后台没开。

2026-10-21 加了第三样:**外网隧道**(ngrok,见 tunnel.py)。组员大多不和这台
电脑在同一个 WiFi 里,进平台全靠 https://yeah-lagoon-mop.ngrok-free.dev ;
以前 ngrok 是手动开的,重启一次外网就断一次。用户选了「加进开机自启」。

## 怎么做的(以及几条硬约束)

- **登录时触发,不要管理员权限、不改系统服务**:这台机器是用户自己的
  开发机,往系统服务里塞东西,出了问题他不好收拾。
  两种装法,优先前者、自动退到后者:
    ① 计划任务(`schtasks /SC ONLOGON`)—— 有"上次触发时间"可查,信息全;
    ② **启动文件夹**里放一个 `.cmd` —— 2026-09-21 实测这台机器上 ①
       报"拒绝访问"(注册登录触发的任务要管理员,组策略常见),
       所以真正用上的是 ②。它是纯用户级的一个文件,
       用户自己在资源管理器里就能看见、能删,比往注册表里塞更透明。
- **拉起来的活交给现成的 `run_detached.py`**,这里不自己 spawn ——
  那边已经踩平了"日志不能继承父管道"「解释器要选对环境」这些坑。
  **也不要再叠一层 shell 后台**(CLAUDE.md 的硬约定:多叠一层,
  进程会被静默回收,表现是"退出码 0 但输出文件是空的")。
- **幂等**:已经在跑的一律不重复拉。判断方式是**直接测行为**,不猜:
    server —— 连 127.0.0.1:<端口>,连得上就是活的(它根本不写心跳);
    worker —— 问操作系统谁在跑 worker.py;
    tunnel —— 问 ngrok 本机的 4040 接口:有一条外网地址是目标地址、
              addr 指向本机平台端口的隧道才算活。**不认进程**:用户手动开的
              ngrok 也是活的 —— 不认它的话开机时会去起第二个,而同一个免费
              域名只能连一个,第二个会被拒(ERR_NGROK_334)。
              tunnel.py 在跑但隧道还没通(比如开机时网还没好,它在退避重试),
              也不再起第二份 —— 它自己会接上。
  **不信心跳**:几个 worker 写同一个 `worker.json`,互相覆盖,
  留下的 pid 可能属于已经退出的那个,于是"看起来没人在跑"。
  2026-09-20 就是这么变出 4 个 worker 的(3 个在空等 GPU 锁)。
  同时跑两个 worker 会抢库抢 GPU,这是这个项目出过事的地方。
- **每次触发都往 `logs/autostart.log` 记一行**,`status.py` 能看出
  "自启装没装、上次什么时候触发、那次拉起了谁"。

## 用法

    python backend/autostart.py status     # 装没装、上次触发、现在谁在跑、隧道通没通
    python backend/autostart.py run        # 立刻按幂等规则补齐(计划任务执行的就是它)
    python backend/autostart.py install    # 注册登录时触发的计划任务
    python backend/autostart.py uninstall  # 拆掉
"""
import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TASK_NAME = "乒乓平台自启"
JOBS = ("server", "worker", "tunnel")
SCRIPTS = {"server": "server.py", "worker": "worker.py",
           "tunnel": "tunnel.py"}
# 隧道起完以后最多等多久再确认"通了"(秒)。ngrok 要连外网、握手,几秒钟不够
TUNNEL_WAIT = 30


def _log_path():
    import run_detached as RD
    return os.path.join(RD.log_dir(), "autostart.log")


def _port():
    return int(os.environ.get("PINGPONG_PORT", "8620"))


def server_alive(timeout=1.5):
    """**直接连端口**,不看进程名也不看心跳 —— 服务活没活,以能不能连上为准。"""
    try:
        with socket.create_connection(("127.0.0.1", _port()), timeout):
            return True
    except OSError:
        return False


def running_pids(script, role="main", with_parent=False):
    """正在跑 `<script>` 的 python 进程有哪些 → [pid] / [(pid, 父pid)]

    `role` 决定算不算 `--one` 子进程(worker 做超时隔离时起的那个,任务-009):

    - `"main"`(**默认**):只要正主。**判活、判重复、数份数一律用这个。**
      子进程是正主自己起的,把它算进来会得出"跑了 2 份"的假象(还会让人真去
      taskkill 掉一个,亲手制造孤儿);自启也会因为"worker 还活着"而不去补
      那个其实已经死掉的 worker。
    - `"child"`:只要 `--one` 子进程。worker 启动时清孤儿用。
    - `"any"`:都要,排查用。

    `with_parent=True` 时每项是 `(pid, 父进程 pid)` —— 清孤儿的那个调用方靠它
    分辨"这个子进程的爸爸还活着吗",别把一个**活着的** worker 正在用的子进程
    当孤儿杀掉(那会白毁一段素材)。

    **判活不能只信心跳。** worker 的心跳写在同一个 `worker.json` 里,
    同时跑几个就互相覆盖:文件里留下的可能是**已经退出的那个**的 pid,
    于是 read_all() 报"进程没了",自启脚本以为没人在跑,又拉起一个。
    2026-09-20 实测就是这么变成 4 个 worker 的(其中 3 个在空等 GPU 锁)。
    所以这里直接问操作系统:谁的命令行里有这个脚本。
    """
    role_filter = {
        # 子进程的命令行里一定有 "--one <视频ID>",正主没有
        "main": " | Where-Object { $_.CommandLine -notlike '*--one*' }",
        "child": " | Where-Object { $_.CommandLine -like '*--one*' }",
        "any": "",
    }.get(role)
    if role_filter is None:
        raise ValueError("role 只能是 main/child/any:%r" % (role,))
    pick = ("{ $_.ProcessId.ToString() + ' ' + $_.ParentProcessId }"
            if with_parent else "{ $_.ProcessId }")
    out = []
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name like '%python%'\""
             # 只认 backend 目录下的脚本(`?` 匹配 \ 或 /)。只按文件名认的话,
             # 机器上 mcp_servers/fetch_server.py 这种同名尾巴的进程也算成 server:
             # 2026-10-29 平台其实停了,状态还显示"server 在跑",自启也就不会去补。
             " | Where-Object { $_.CommandLine -like '*backend?" + script + "*' }"
             + role_filter + " | ForEach-Object " + pick],
            capture_output=True, text=True, timeout=30)
        for line in (r.stdout or "").splitlines():
            parts = line.split()
            if parts and parts[0].strip().isdigit():
                pid = int(parts[0].strip())
                if with_parent:
                    ppid = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
                    out.append((pid, ppid))
                else:
                    out.append(pid)
    except Exception:
        pass
    return out


def worker_alive():
    return bool(running_pids("worker.py"))


def tunnel_alive():
    """**直接测行为**:拿当前外网地址去请求平台自己的 /api/status,200 才算活。

    2026-10-23 从 ngrok 换成 Cloudflare Tunnel(不限流量;原因见 tunnel.py 文件头)。
    地址不固定,所以由 tunnel.py 落盘、这里读那份。
    """
    import tunnel
    return tunnel.online(want_port=_port()) is not None


def alive(job):
    return {"server": server_alive, "worker": worker_alive,
            "tunnel": tunnel_alive}[job]()


def duplicates():
    """同一个任务跑了不止一份 → {任务: [pid, ...]}。

    两个 worker 会同时抢库、抢 GPU;两个 server 抢不到端口会当场退出,
    但那会留下"看着起来了其实没起"的假象;两个 tunnel.py 会轮流去连同一个
    域名,一个连上、另一个一直被拒着刷日志。都要报出来。
    """
    out = {}
    for job, script in SCRIPTS.items():
        pids = running_pids(script)
        if len(pids) > 1:
            out[job] = pids
    return out


def wanted_jobs():
    """这次该补齐哪些任务。

    以前还有个"固定入口" gate.py(ngrok 保留域名 302 跳到会变的快速隧道地址)。
    接了自己的域名(Cloudflare 命名隧道)以后它就没用了,2026-10-29 用户说废弃,
    已搬进 _已废弃/backend/。
    """
    return tuple(JOBS)


def run(jobs=None, quiet=False):
    """按幂等规则补齐。→ (拉起来的, 本来就在跑的)"""
    import run_detached as RD
    jobs = wanted_jobs() if jobs is None else jobs
    started, already = [], []
    dup = duplicates()
    why = {"worker": "两个 worker 会互相抢库抢 GPU",
           "server": "两个 server 抢同一个端口,真在服务的只有一个",
           "tunnel": "两个 tunnel.py 会轮流去连同一个域名"}
    for j, pids in dup.items():
        print("**%s 已经在跑 %d 份**(pid %s)—— 这次不再拉起它。"
              % (j, len(pids), "、".join(map(str, pids))))
        print("   %s,先停掉多余的:taskkill /PID <多余的> /F /T"
              "（**/T 不能省**:worker 还带着 --one 子进程,只杀正主会留下孤儿）"
              % why.get(j, "同一个任务跑几份只会互相抢"))
    for j in jobs:
        if alive(j):
            already.append(j)
            continue
        if j == "tunnel" and running_pids(SCRIPTS[j]):
            # 脚本在跑、但那个"通不通"还没成立:它在退避重试(多半是网还没好),
            # 再起一份只会两个抢同一条隧道
            already.append(j + "(%s 在跑但还没通,看 logs/%s.log)"
                           % (SCRIPTS[j], j))
            continue
        RD.start(j, [])
        # 起完再确认一次,免得把"起失败"记成"起好了"(端口占用就会这样)
        if j == "tunnel":
            # 要连外网,按截止时间等、不按次数
            end = time.time() + TUNNEL_WAIT
            while time.time() < end and not alive(j):
                time.sleep(1)
        else:
            for _ in range(10):
                time.sleep(0.5)
                if alive(j):
                    break
            # 2026-11-14:开机后 server 挑错环境当场崩了,自启只记一笔"没起来",
            # 平台断了 4 小时没人知道。现在:多等一会儿(慢的只是还没开端口);
            # 进程确实已经没了,才再拉一次 —— 进程还在就不拉,免得起出两份抢端口
            if not alive(j):
                end = time.time() + 60
                while time.time() < end and not alive(j) and running_pids(SCRIPTS[j]):
                    time.sleep(2)
                if not alive(j) and not running_pids(SCRIPTS[j]):
                    time.sleep(20)
                    RD.start(j, [])
                    end = time.time() + 60
                    while time.time() < end and not alive(j):
                        time.sleep(2)
                    if alive(j):
                        j = j + "(第一次没起来,重拉一次起来了)"
        started.append(j if alive(j.split("(")[0]) else j + "(**没起来,看日志**)")
    line = "%s  拉起: %s | 本来就在跑: %s" % (
        time.strftime("%Y-%m-%d %H:%M:%S"),
        "、".join(started) or "无", "、".join(already) or "无")
    try:
        RD.rotate_log(_log_path())      # 和 worker.log 一个规则(任务-009)
        with open(_log_path(), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    if not quiet:
        print(line)
    return started, already


# ------------------------------------------------------------ 计划任务 ----

def _schtasks(args):
    return subprocess.run(["schtasks"] + args, capture_output=True,
                          text=True, encoding="mbcs", errors="replace")


def installed():
    return _schtasks(["/Query", "/TN", TASK_NAME]).returncode == 0


# 启动文件夹里可能的启动项,按优先级。2026-10-23 另一个 agent 按用户要求("开机不想看见
# 黑色终端页面跳出来")换成了 PingPongAutoStart.vbs(WScript 隐藏窗口跑 pythonw autostart.py run),
# 原来的 .cmd 不在了。只认 .cmd 的话 status 会误报"没装"(2026-10-29 就误导过一次)。
STARTUP_NAMES = ("PingPongAutoStart.vbs", TASK_NAME + ".cmd")


def startup_path():
    """启动文件夹里那个启动项的路径:哪个在就返回哪个(.vbs 优先);
    都不在就返回 .cmd 的路径(install_startup 要往那儿写)。没有 APPDATA 返回 None。"""
    ap = os.environ.get("APPDATA")
    if not ap:
        return None
    d = os.path.join(ap, "Microsoft", "Windows", "Start Menu", "Programs", "Startup")
    for n in STARTUP_NAMES:
        p = os.path.join(d, n)
        if os.path.exists(p):
            return p
    return os.path.join(d, TASK_NAME + ".cmd")


def _launcher_cmd():
    """拉起用的命令行。用 pythonw 避免登录时闪一个黑窗口。"""
    import run_detached as RD
    exe, _ok = RD.python_exe("fastapi")
    w = os.path.join(os.path.dirname(exe), "pythonw.exe")
    if os.path.exists(w):
        exe = w
    return exe, os.path.join(HERE, "autostart.py")


def install_startup():
    """在启动文件夹里放一个 .cmd。纯用户级,不需要任何权限。"""
    pth = startup_path()
    if not pth:
        print("找不到启动文件夹(APPDATA 没设)。")
        return 1
    if os.path.exists(pth):
        # 已经有启动项(多半是不弹窗口的 PingPongAutoStart.vbs),别再另装一份 .cmd
        print("已经装着(启动文件夹):%s —— 不重复装。" % pth)
        return 0
    exe, script = _launcher_cmd()
    os.makedirs(os.path.dirname(pth), exist_ok=True)
    # 用 utf-8-sig + chcp:.cmd 里有中文路径时,不设代码页会乱码到跑不起来
    with open(pth, "w", encoding="utf-8-sig") as f:
        f.write("@echo off\r\n")
        f.write("chcp 65001 >nul\r\n")
        f.write("rem 乒乓平台开机自启。删掉这个文件即可取消。\r\n")
        f.write('start "" "%s" "%s" run\r\n' % (exe, script))
    print("已装(启动文件夹):%s" % pth)
    print("  登录后会自动补齐 server / worker / tunnel(外网隧道),已经在跑的不会重复拉。")
    print("  取消:删掉上面那个文件,或 python backend/autostart.py uninstall")
    return 0


def install():
    """装自启:先试计划任务,被拒就退到启动文件夹。"""
    import run_detached as RD
    exe, _ok = RD.python_exe("fastapi")
    cmd = '"%s" "%s" run' % (exe, os.path.join(HERE, "autostart.py"))
    r = _schtasks(["/Create", "/TN", TASK_NAME, "/TR", cmd,
                   "/SC", "ONLOGON", "/F"])
    if r.returncode == 0:
        print("已注册登录时自启(计划任务):%s" % TASK_NAME)
        print("  执行: %s" % cmd)
        print("  拆掉: python backend/autostart.py uninstall")
        return 0
    why = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    print("计划任务装不上(%s)。" % (why[-1].strip() if why else "原因不明"))
    print("  注册'登录时触发'的计划任务要管理员权限,这很常见 ——")
    print("  **不为这个开管理员**,改用启动文件夹,效果一样。")
    return install_startup()


def uninstall():
    """两种都拆掉,拆了哪个说哪个。"""
    done = []
    if installed():
        r = _schtasks(["/Delete", "/TN", TASK_NAME, "/F"])
        done.append("计划任务" if r.returncode == 0 else "计划任务(拆不掉)")
    pth = startup_path()
    if pth and os.path.exists(pth):
        try:
            os.remove(pth)
            done.append("启动文件夹里的启动项")
        except OSError as e:
            done.append("启动文件夹(删不掉:%s)" % e)
    print("已拆:" + "、".join(done) if done else "本来就没装。")
    return 0


def task_info():
    """→ {装没装, 上次触发, 上次结果, 下次触发}(没装就只有第一项)。"""
    if not installed():
        return {"装没装": False}
    r = _schtasks(["/Query", "/TN", TASK_NAME, "/FO", "LIST", "/V"])
    out = {"装没装": True}
    keys = {"Last Run Time": "上次触发", "上次运行时间": "上次触发",
            "Last Result": "上次结果", "上次运行结果": "上次结果",
            "Next Run Time": "下次触发", "下次运行时间": "下次触发",
            "Status": "状态", "状态": "状态"}
    for line in (r.stdout or "").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k in keys:
            out[keys[k]] = v
    return out


def last_trigger():
    """自启脚本自己记的最后一行(计划任务的"上次运行时间"只说触发了,
    说不出那次到底拉起了谁)。"""
    try:
        with open(_log_path(), encoding="utf-8") as f:
            lines = [x.strip() for x in f if x.strip()]
        return lines[-1] if lines else ""
    except OSError:
        return ""


def _backup_line():
    """备份有多新。超过 90 分钟没更新 = 平台在跑、保命绳却断了,必须让人看见。

    口径和 status.py 的 backups() 一致(那边有详细版:目录、上次原因、怎么查日志)。
    **这里只读 .last_backup.json,不碰库** —— status 是只读诊断,别在这开库。
    """
    import json
    import db as D
    at = None
    try:
        with open(os.path.join(D.BACKUP_DIR, ".last_backup.json"),
                  encoding="utf-8") as f:
            at = float(json.load(f).get("at") or 0) or None
    except Exception:
        at = None
    if at is None:      # 老版本服务不写状态文件:退回看目录里最新的 .db
        try:
            cands = [os.path.join(D.BACKUP_DIR, f)
                     for f in os.listdir(D.BACKUP_DIR) if f.endswith(".db")]
            at = max(os.path.getmtime(p) for p in cands) if cands else None
        except Exception:
            at = None
    if at is None:
        print("    %-8s **没有记录** —— 看 status.py 的「备份」一节" % "备份")
        return
    mins = (time.time() - at) / 60
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(at))
    if mins > 90:
        print("    %-8s **⚠ 停了 %.0f 分钟**(上次 %s)—— 组员标注没有新副本"
              % ("备份", mins, stamp))
    else:
        print("    %-8s ✓ %.0f 分钟前(%s)" % ("备份", mins, stamp))


def status():
    info = task_info()
    pth = startup_path()
    in_startup = bool(pth and os.path.exists(pth))
    how = []
    if info.get("装没装"):
        how.append("计划任务")
    if in_startup:
        how.append("启动文件夹")
    print("开机自启: %s" % ("已装(%s)" % "、".join(how) if how else
                        "**没装** —— python backend/autostart.py install"))
    if in_startup:
        print("    启动项: %s" % pth)
    for k in ("状态", "上次触发", "上次结果", "下次触发"):
        if info.get(k):
            print("    %s: %s" % (k, info[k]))
    lt = last_trigger()
    if lt:
        print("    上次自启脚本记录: %s" % lt)
    print("现在的状态:")
    for j, script in SCRIPTS.items():
        pids = running_pids(script)
        if j == "tunnel":
            _tunnel_status(pids)
        elif not pids:
            print("    %-8s **没在跑**" % j)
        elif len(pids) == 1:
            print("    %-8s 在跑 (pid %d)" % (j, pids[0]))
        else:
            print("    %-8s **跑了 %d 份**(pid %s)—— 该停掉多余的"
                  % (j, len(pids), "、".join(map(str, pids))))
    _backup_line()
    return 0


def _tunnel_status(pids):
    """隧道那一行:以"通没通"为准,再说是谁起的。"""
    import tunnel
    rows = tunnel.status()          # 只问一次 4040:没开时每问一次要 2 秒
    t = tunnel.online(want_port=_port(), rows=rows)
    if len(pids) > 1:
        print("    %-8s **tunnel.py 跑了 %d 份**(pid %s)—— 该停掉多余的"
              % ("tunnel", len(pids), "、".join(map(str, pids))))
    if t and pids:
        print("    %-8s 通着 %s → %s(tunnel.py pid %s)"
              % ("tunnel", t[0], t[1], "、".join(map(str, pids))))
    elif t:
        print("    %-8s 通着 %s → %s(不是 tunnel.py 起的,是另外开的 ngrok;"
              "自启认它,不会再起第二个)" % ("tunnel", t[0], t[1]))
    elif pids:
        print("    %-8s **没通** —— tunnel.py 在跑(pid %s)但 4040 上没有 %s → 本机 %d,"
              "看 logs/tunnel.log" % ("tunnel", "、".join(map(str, pids)),
                                     tunnel.target_url(), _port()))
    elif rows:
        # ngrok 开着,但不是这个地址、或者指到了别的端口。自启会去起 tunnel.py;
        # 要是那个 ngrok 占的正是这个域名,tunnel.py 会被拒(334)一直退避 —— 要人看一眼
        print("    %-8s **没指向平台** —— 4040 上的是 %s(要的是 %s → 本机 %d)"
              % ("tunnel", "、".join("%s → %s" % x for x in rows),
                 tunnel.target_url(), _port()))
    else:
        print("    %-8s **没开** —— 外网 %s 打不开平台;开:python backend/run_detached.py tunnel"
              % ("tunnel", tunnel.target_url()))


def main():
    ap = argparse.ArgumentParser(description="平台开机自启")
    ap.add_argument("cmd", choices=["status", "run", "install", "uninstall"])
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    if a.cmd == "run":
        run()
        return 0
    return install() if a.cmd == "install" else uninstall()


if __name__ == "__main__":
    sys.exit(main())
