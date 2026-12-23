"""交接哨兵:队列里一出现「📬 待核对」,当场替核对方占好位,然后退出报信。

用户 2026-10-30:"有没有办法一收到消息就自动启动,像脚本一样精确"、
"就在这个 gui 页面就可以启动类似进程"。

用法是挂在 Claude 桌面版的「交接值班」会话里当后台命令:它一退出,桌面版就
立刻叫醒那个会话去核对 —— 用的是桌面版自己的登录。本程序**不用大模型**,
每 2 秒读一下 `交接/队列.md`:

  python backend/handoff_sentinel.py --wait-review --who 值班
      等到可以核的「📬」→ 当场把那一格改成「🔍 Claude 在核对(值班 时间)」→ 打印「📬 任务-N」退出(0)
      某个「🔍」挂了超过 3 小时 → 打印「⚠ …」退出(3),让会话去问用户(每个任务只报一次)
  python backend/handoff_sentinel.py --claim 005 --who 定时兜底
      只在那一格还是「📬」时占位 → 0;已被别人占了 → 1(调用方就别核了)
  python backend/handoff_sentinel.py --release 005 --who 值班
      核不下去时把**自己占的**「🔍」放回「📬」(别人的不动)

**为什么占位要由这里当场做,不让核对的 Claude 自己改**(2026-10-30 复查查出来的):
Claude 被叫醒后要先读三份文档才去改状态,中间几十秒里队列还是「📬」——
兜底的定时任务恰好这时来看,两边会同时核、同时合并。现在"看到📬"和"改成🔍"
在同一把锁里一步做完;🔍 里写着是谁占的、几点占的,放回时只认自己的。

〔已撤掉〕最早一版是常驻后台、自己用 `claude -p` 叫起 Claude。命令行版 Claude
和桌面版各登各的(命令行没登录),而且复查查出叫起/超时/重试那套有好几处会
卡死队列或重复合并,换成桌面版值班会话后整段删了。别再加回来。

测试别碰真队列:`--handoff-dir 副本目录 --state-dir 副本目录`。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

TICK = 2                    # 多久看一次队列(秒)
STALE_HOURS = 3             # 「🔍」挂了这么久没变就当卡住了,报给用户

# 队列表格的一行:| 5 | 任务-005 标题 | 状态 |
ROW = re.compile(r"^\|\s*\d+\s*\|\s*任务-(\d+)[^|]*\|\s*(.*?)\s*\|\s*$")
# 「🔍 Claude 在核对(值班 10-30 07:50)」里的占位人和时间
CLAIM = re.compile(r"[(（]\s*(\S+)\s+(\d\d-\d\d \d\d:\d\d)\s*[)）]")

REVIEWING = "🔍"
WAITING = "📬"
READY = "⏳"

_CREATE_NO_WINDOW = 0x08000000


def state_dir(args):
    if args.state_dir:
        os.makedirs(args.state_dir, exist_ok=True)
        return args.state_dir
    import run_detached as RD
    return RD.log_dir()


# ------------------------------------------------------------ 队列 -----

def read_rows(queue):
    """→ [(编号, 状态)];读不到(正被别人写、文件没了)→ None,这一轮跳过。"""
    try:
        with open(queue, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    return [(m.group(1), m.group(2)) for m in map(ROW.match, text.splitlines())
            if m]


class QueueLock:
    """哨兵、兜底定时任务之间的互斥:"看一眼 + 改一格"必须在同一把锁里做完。
    (WorkBuddy 不走这把锁,但它只改 ⏳/🔨/📬,不会去抢 📬→🔍。)"""

    def __init__(self, sdir):
        self.path = os.path.join(sdir, "handoff_queue.lock")
        self.f = None

    def __enter__(self):
        import msvcrt
        self.f = open(self.path, "a+")
        end = time.time() + 30
        while True:
            try:
                self.f.seek(0)
                msvcrt.locking(self.f.fileno(), msvcrt.LK_NBLCK, 1)
                return self
            except OSError:
                if time.time() > end:
                    self.f.close()
                    raise
                time.sleep(0.2)

    def __exit__(self, *exc):
        import msvcrt
        try:
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self.f.close()


def _cas(queue, num, want_prefix, new_status, must_contain=""):
    """任务-num 那一格**以 want_prefix 开头(且含 must_contain)时**才改成 new_status。
    → True=改了。写失败(文件被占用)重试几次,还不行就抛出去 —— 不能悄悄当没事。"""
    for attempt in range(5):
        try:
            with open(queue, encoding="utf-8", newline="") as f:
                lines = f.read().splitlines(keepends=True)
            for i, line in enumerate(lines):
                body = line.rstrip("\r\n")
                m = ROW.match(body)
                if not (m and m.group(1) == num):
                    continue
                st = m.group(2)
                if not st.startswith(want_prefix) or must_contain not in st:
                    return False
                head = body[:body.rstrip().rstrip("|").rstrip().rfind("|") + 1]
                lines[i] = "%s %s |%s" % (head, new_status, line[len(body):])
                tmp = queue + ".sentinel.tmp"
                with open(tmp, "w", encoding="utf-8", newline="") as f:
                    f.writelines(lines)
                os.replace(tmp, queue)
                return True
            return False
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.5)


def claim(queue, sdir, num, who):
    stamp = time.strftime("%m-%d %H:%M")
    with QueueLock(sdir):
        return _cas(queue, num, WAITING,
                    "%s Claude 在核对（%s %s）" % (REVIEWING, who, stamp))


def release(queue, sdir, num, who):
    with QueueLock(sdir):
        return _cas(queue, num, REVIEWING, "%s 待核对" % WAITING,
                    must_contain="（%s " % who)


def claimed_hours(status):
    """「🔍 …(值班 10-30 07:50)」占了几小时。没写时间(老格式/手写的)→ None"""
    m = CLAIM.search(status)
    if not m:
        return None
    try:
        t = time.strptime("%s-%s" % (time.strftime("%Y"), m.group(2)),
                          "%Y-%m-%d %H:%M")
    except ValueError:
        return None
    h = (time.time() - time.mktime(t)) / 3600
    return h if h >= 0 else None        # 跨年这类算出负数的,不报


# ------------------------------------------------------------ 通知 -----

_TOAST_PS = r"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$x = $t.GetElementsByTagName('text')
$x.Item(0).AppendChild($t.CreateTextNode($env:SENTINEL_TITLE)) > $null
$x.Item(1).AppendChild($t.CreateTextNode($env:SENTINEL_BODY)) > $null
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show([Windows.UI.Notifications.ToastNotification]::new($t))
"""


def toast(title, body, enabled=True):
    """右下角弹通知。弹不出来就算了 —— 通知是锦上添花,不能把哨兵搞死。"""
    if not enabled:
        return
    try:
        env = dict(os.environ, SENTINEL_TITLE=title, SENTINEL_BODY=body[:600])
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive",
                          "-Command", _TOAST_PS],
                         env=env, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=_CREATE_NO_WINDOW)
    except Exception:
        pass


# ------------------------------------------------------------ 等 -----

def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save(path, d):
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        pass


def wait_review(args):
    sdir = state_dir(args)
    queue = os.path.join(args.handoff_dir, "队列.md")
    pause = os.path.join(args.handoff_dir, "暂停")
    spath = os.path.join(sdir, "handoff_sentinel.json")
    st = _load(spath)
    told_ready = st.setdefault("told_ready", [])     # 弹过"WorkBuddy 有活"的
    told_stale = st.setdefault("told_stale", [])     # 报过"🔍 卡住"的(编号|那一格原文)
    deadline = time.time() + args.wait_max if args.wait_max else None
    while True:
        rows = None if os.path.exists(pause) else read_rows(queue)
        if rows:
            for num, s in rows:
                if s.startswith(READY) and num not in told_ready:
                    told_ready.append(num)
                    _save(spath, st)
                    toast("WorkBuddy 有新任务可以开始",
                          "任务-%s 可以开始了。WorkBuddy 的自动化到点会自己接;"
                          "想马上开工,在 WorkBuddy 的自动化里点「立即运行」。" % num,
                          not args.no_toast)
                if not s.startswith(READY) and num in told_ready:
                    told_ready.remove(num)
                    _save(spath, st)
            busy = [(n, s) for n, s in rows if s.startswith(REVIEWING)]
            # **自己占着、却没在核的**:先报它。会话核对时不挂哨兵,所以新挂上的
            # 哨兵看到自己名下的「🔍」,只能是上次占位后叫醒没接上(10-31 00:04
            # 任务-006 就这样悬了一阵:哨兵占了位,值班会话没醒)。
            mine = [(n, s) for n, s in busy if "（%s " % args.who in s]
            if mine:
                print("📬 任务-%s 早就替「%s」占好位了(%s),上次叫醒没接上 —— 照 交接/核对指令.md 核对"
                      % (mine[0][0], args.who, mine[0][1]), flush=True)
                return 0
            for num, s in busy:
                h = claimed_hours(s)
                key = "%s|%s" % (num, s)
                if h is not None and h >= STALE_HOURS and key not in told_stale:
                    told_stale.append(key)
                    _save(spath, st)
                    print("⚠ 任务-%s 的「%s」已经挂了 %.0f 小时没变,可能核对的那一方断了。"
                          "请用户看一下;确认没人在核,就运行 --release %s --who <占位人> 放回待核对。"
                          % (num, s, h, num), flush=True)
                    return 3
            if not busy:
                for num, s in rows:
                    if s.startswith(WAITING) and claim(queue, sdir, num, args.who):
                        print("📬 任务-%s 待核对 —— 已替「%s」占好位(🔍),照 交接/核对指令.md 核对"
                              % (num, args.who), flush=True)
                        return 0
        if deadline and time.time() > deadline:
            print("等满 %d 秒,没有待核对" % args.wait_max, flush=True)
            return 2
        time.sleep(args.tick)


def main():
    ap = argparse.ArgumentParser(description="交接哨兵:等待核对并当场占位")
    ap.add_argument("--handoff-dir", default=os.path.join(ROOT, "交接"))
    ap.add_argument("--state-dir", default="", help="锁和状态放哪(默认 logs/)")
    ap.add_argument("--who", default="值班", help="占位人,写进「🔍」那一格")
    ap.add_argument("--wait-review", action="store_true")
    ap.add_argument("--claim", default="", metavar="编号")
    ap.add_argument("--release", default="", metavar="编号")
    ap.add_argument("--wait-max", type=int, default=0, help="最多等几秒(0=一直等)")
    ap.add_argument("--tick", type=float, default=TICK)
    ap.add_argument("--no-toast", action="store_true")
    a = ap.parse_args()
    queue = os.path.join(a.handoff_dir, "队列.md")
    if a.claim:
        ok = claim(queue, state_dir(a), a.claim.zfill(3), a.who)
        print("占到了" if ok else "没占到(那一格已经不是「📬 待核对」)")
        return 0 if ok else 1
    if a.release:
        ok = release(queue, state_dir(a), a.release.zfill(3), a.who)
        print("已放回「📬 待核对」" if ok else "没放(那一格不是「%s」占的🔍)" % a.who)
        return 0 if ok else 1
    if a.wait_review:
        return wait_review(a)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
