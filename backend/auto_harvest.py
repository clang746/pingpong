#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自动拉取网上合格素材:搜索 → 下载 → 筛选 → 入库,循环不停。

## 它做什么

用户要求「自动无限量拉网上的合格视频」。整条链路自动跑:

    yt-dlp 的 ytsearch  →  下载  →  切镜头 / 只留真在击球的 / 按机位分组
                        →  太碎的整片废弃  →  合格的自动进主库

**不需要人工找链接** —— yt-dlp 自带 `ytsearchN:关键词`,可以直接枚举候选。

## "无限量"必须有边界

不设边界的话第一个撞上的不是"没视频了",而是**硬盘写满**,
而磁盘一满 SQLite 写不进去会连数据一起坏。所以硬性护栏:

  - 磁盘剩余低于 `--min-free-gb`(默认 3G)就停
  - 已经见过的视频 ID 直接跳过(试验库的 url 有唯一索引)
  - 每轮之间歇 `--pause` 秒,不打成 DoS
  - `--max-videos` 给一个总量上限,想真无限就设很大

## 搜索词优先补缺口

从数据库读「哪些技术还缺素材」,优先搜那些 —— 与其再收一百段反手推挡,
不如收一段正手扣杀。缺口从 `db.wanted()` 来,和首页显示的是同一份。

## 关于来源

各站点服务条款与素材版权由使用者自行判断。本工具只处理它搜到的公开结果,
不绕过任何限制。**自动批量下载通常违反站点条款**,请自行评估。

## 用法

    python backend/auto_harvest.py --rounds 0          # 0 = 一直跑
    python backend/auto_harvest.py --rounds 3 --per-term 10
    python backend/auto_harvest.py --dry-run           # 只搜不下
"""

import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D
import gpu_lock
import heartbeat
import import_trial as IT

# 技术名 → 搜索词。中文搜出来多是文章,英文才是视频,所以两种都给。
TERM_MAP = {
    "正手前冲弧圈": ["table tennis forehand loop drill multiball",
                     "乒乓球 正手前冲弧圈 多球训练"],
    "正手高吊弧圈": ["table tennis forehand loop against backspin drill"],
    "正手扣杀": ["table tennis forehand smash drill practice"],
    "正手滑板攻": ["table tennis forehand punch block drill"],
    "侧身正手攻": ["table tennis pivot forehand drill footwork"],
    "反手快拨": ["table tennis backhand drive drill multiball"],
    "反手远攻": ["table tennis backhand topspin far from table drill"],
    "反手扣杀": ["table tennis backhand smash drill"],
    "侧下旋": ["table tennis pendulum serve practice slow motion"],
    "左推右攻": ["table tennis backhand forehand transition drill"],
    "正手弧圈": ["table tennis forehand loop training multiball"],
    "反手搓球": ["table tennis backhand push drill practice"],
    "平击发球": ["table tennis serve practice drill fixed camera"],
}
# 兜底词:缺口填满后仍能继续找
GENERIC = ["table tennis multiball training full session",
           "table tennis practice drill fixed camera full",
           "乒乓球 多球训练 完整"]


def free_gb(path):
    try:
        return shutil.disk_usage(path).free / (1024 ** 3)
    except OSError:
        return 999.0




def free_ram_gb():
    """可用物理内存(G)。取不到就返回一个大数,不因为探测失败而卡住采集。"""
    if not sys.platform.startswith("win"):
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / (1024.0 ** 2)
        except OSError:
            pass
        return 999.0
    import ctypes

    class _MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullExt", ctypes.c_ulonglong)]
    try:
        st = _MS()
        st.dwLength = ctypes.sizeof(_MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullAvailPhys / (1024.0 ** 3)
    except Exception:
        return 999.0


def wait_for_ram(need_gb, tag=""):
    """内存不够就等,等到够了再干活。→ True 表示可以继续

    **为什么要有这道闸**:16G 的机器上 worker、本采集、临时脚本都各自要载一套
    ONNX 模型。三个一起跑时可用内存掉到 1.7G,`cv2` 连 2.7MB 都分配不出来,
    已经因此废掉 2 个视频、崩掉 2 次标定。磁盘有 `--min-free-gb` 挡着,
    内存也该有同样的闸。等待而不是退出 —— worker 清完积压后内存自然会回来。
    """
    waited = 0
    while free_ram_gb() < need_gb:
        if waited == 0:
            print("   内存只剩 %.1fG(需要 %.1fG),等 worker 让出来再继续%s"
                  % (free_ram_gb(), need_gb, tag), flush=True)
        time.sleep(60)
        waited += 60
        if waited >= 3600:      # 等满一小时还不行就跳过这一个,不无限挂着
            print("   等了 1 小时内存仍不够,跳过。", flush=True)
            return False
    if waited:
        print("   内存已回到 %.1fG,继续(等了 %d 分钟)"
              % (free_ram_gb(), waited // 60), flush=True)
    return True


MIN_DUR, MAX_DUR = 60, 1800      # 太短凑不出连续段落;太长下载和处理都不划算


def search(term, n, con_t=None, depth=0, record=True):
    """→ [(url, title)]。用 yt-dlp 自带搜索,不下载。

    `depth`:跳过前多少条。**同一个词每轮往深里挖**,不然永远只看前 N 条 ——
    那样搜十轮和搜一轮拿到的是同一批东西。

    凡是返回过的都记进 `seen`(含被时长门槛滤掉的),下一轮不再浪费时间重判。
    """
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "noprogress": True,
            "extract_flat": True, "skip_download": True,
            "ignoreerrors": True, "socket_timeout": 25}
    out = []
    ok = True
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info("ytsearch%d:%s" % (depth + n, term),
                                  download=False)
            entries = [e for e in ((info or {}).get("entries") or []) if e]
            for e in entries[depth:]:
                u = e.get("url") or e.get("webpage_url")
                if not u:
                    continue
                if not u.startswith("http"):
                    u = "https://www.youtube.com/watch?v=" + u
                dur = e.get("duration") or 0
                title = (e.get("title") or "")[:90]
                if dur and dur < MIN_DUR:
                    why = "太短(%ds)" % dur
                elif dur and dur > MAX_DUR:
                    why = "太长(%ds)" % dur
                else:
                    why = ""
                if con_t is not None and record:
                    note_seen(con_t, u, title, dur, why or "进候选")
                if not why:
                    out.append((u, title))
        if con_t is not None and record:
            con_t.commit()
    except Exception as e:
        ok = False
        print("   搜索失败(%s): %s" % (term[:24], str(e)[:70]), flush=True)
    # **返回"这次搜索成不成功"。** 网络抖动(SSL EOF)和"这个词没结果"
    # 现象一样都是空列表,但处理完全相反:前者要原地重试,后者要往深里挖。
    # 分不开的话,一次网络抖动就会把这个词的 depth 白白推进、还被判成
    # "枯竭"降权 —— 那一段素材**永远不会再被搜到**。
    return out, ok


def term_depth(con_t, term):
    r = con_t.execute("SELECT depth FROM term_state WHERE term=?",
                      (term,)).fetchone()
    return int(r["depth"]) if r else 0


def bump_term(con_t, term, took, n_new):
    """记下这个词挖到哪了、这轮带来几个新的。

    连续几轮 n_new=0 就说明这个词枯竭了,`pick_terms` 会把它排到后面。
    """
    con_t.execute(
        "INSERT INTO term_state(term,depth,last_run,n_new)"
        " VALUES(?,?,datetime('now'),?)"
        " ON CONFLICT(term) DO UPDATE SET depth=depth+?,"
        " last_run=datetime('now'), n_new=?",
        (term, took, n_new, took, n_new))
    con_t.commit()


def pick_terms(con):
    """按缺口挑搜索词:缺得最狠的排前面。"""
    terms = []
    try:
        for w in D.wanted(con, limit=8):
            terms += TERM_MAP.get(w["tech"], [])
    except Exception:
        pass
    return terms + GENERIC


def order_by_yield(con_t, terms):
    """把**上轮没带来新素材**的词排到后面。

    搜索词会枯竭:前 50 条挖完,再往深处全是不相关的。与其每轮都在
    枯竭的词上花时间,不如先跑还在出货的。
    """
    def key(t):
        r = con_t.execute("SELECT depth, n_new FROM term_state WHERE term=?",
                          (t,)).fetchone()
        if not r:
            return (0, 0)              # 没跑过的优先
        return (1 if int(r["n_new"]) == 0 else 0, int(r["depth"]))
    return sorted(terms, key=key)


# --- 见过的素材:**搜到就记,不管有没有下** ------------------------------------
#
# 原来只有下载过的才进 candidates(159 条),被时长门槛滤掉的**根本没记录**。
# 于是每一轮搜索都把同一批视频重新拿回来、重新判一遍、重新扔掉 ——
# 搜索词又固定取前 N 条,等于每轮做同样的无用功。
#
# 现在:**凡是搜索返回过的都记进 seen**,附带跳过的原因。
# 再配合 term_state 记录每个搜索词已经挖到第几条,下一轮从更深处取,
# 这样同一个词能持续产出新素材,而不是永远盯着前 8 条。

def _ensure_seen(con_t):
    con_t.execute("""CREATE TABLE IF NOT EXISTS seen(
        vid TEXT PRIMARY KEY, url TEXT, title TEXT, duration INTEGER,
        first_seen TEXT, n_hit INTEGER DEFAULT 1, skip_why TEXT)""")
    con_t.execute("""CREATE TABLE IF NOT EXISTS term_state(
        term TEXT PRIMARY KEY, depth INTEGER DEFAULT 0,
        last_run TEXT, n_new INTEGER DEFAULT 0)""")
    # **把已有的 candidates 回填进 seen。**
    # 不回填的话,seen 刚建起来是空的,于是每条搜索结果都是"第一次见",
    # 连下载过、判过废的老素材也会被当成新的重新拉一遍 ——
    # 新表反而把原来的去重给废掉了。干跑时实测到:eL0BF7sp2-8、
    # rLrnvlDBmTs、zAGc3h7gpxs、rmyxpfdySTY 这些早就下过的又全冒出来了。
    # **幂等回填,不能用"表是空的"当条件。** 第一版写成 `if n == 0`,
    # 而回填是后加的 —— 那时 seen 已经被搜索写过几十条,条件永远不成立,
    # 159 条历史候选一条都没补进去。改成每次都补还没记的。
    rows = con_t.execute("SELECT url,title,duration FROM candidates").fetchall()
    n_add = 0
    for r in rows:
        cur = con_t.execute(
            "INSERT OR IGNORE INTO seen(vid,url,title,duration,"
            "first_seen,n_hit,skip_why) VALUES(?,?,?,?,datetime('now'),9,?)",
            (vid_of(r["url"]), r["url"], (r["title"] or "")[:120],
             int(r["duration"] or 0), "已在候选库"))
        n_add += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
    if n_add:
        print("回填 %d 条历史候选进 seen(避免重复拉取)" % n_add, flush=True)
    con_t.commit()


def vid_of(url):
    """从 URL 取平台内唯一 id。取不到就退回整个 URL(总比误匹配强)。"""
    u = url or ""
    if "v=" in u:
        return u.split("v=")[-1].split("&")[0]
    if "youtu.be/" in u:
        return u.split("youtu.be/")[-1].split("?")[0]
    return u.rstrip("/").rsplit("/", 1)[-1] or u


def note_seen(con_t, url, title="", dur=0, why=""):
    """记下"搜到过"。重复搜到就把命中次数加一 —— 命中次数高说明这个词挖干了。"""
    v = vid_of(url)
    con_t.execute(
        "INSERT INTO seen(vid,url,title,duration,first_seen,skip_why)"
        " VALUES(?,?,?,?,datetime('now'),?)"
        " ON CONFLICT(vid) DO UPDATE SET n_hit=n_hit+1",
        (v, url, title[:120], int(dur or 0), why[:60]))


def already_seen(con_t, url):
    """见过就跳过。**查 seen 和 candidates 两张表**,主键精确匹配不再全表扫。"""
    v = vid_of(url)
    if con_t.execute("SELECT 1 FROM seen WHERE vid=?", (v,)).fetchone():
        return True
    return con_t.execute("SELECT 1 FROM candidates WHERE url LIKE ?",
                         ("%" + v + "%",)).fetchone() is not None


# --- 单实例锁 ---------------------------------------------------------------
#
# 实测出过事:**两个 auto_harvest 同时在跑**,写同一个试验库、同一个心跳文件。
# 后果不只是浪费 ——
#   - 心跳文件被后写的覆盖,"当前在处理哪个"显示的是另一个进程的,
#     排查时看到的标题和日志里的对不上,白找半天
#   - 两边都往 candidates 里插同一批 url,靠唯一索引才没写坏
#   - 内存本来就紧,两份 yt-dlp + 两份姿态模型直接把机器压垮
#
# 用和 gpu_lock 一样的办法:`O_EXCL` 创建锁文件是原子的,两个进程同时来
# 只有一个能成功。持有者死了(进程没了)就接管,免得崩一次就再也起不来。

def _harvest_lock_path():
    try:
        import paths
        return os.path.join(paths.DATA_ROOT, "auto_harvest.lock")
    except Exception:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "_auto_harvest.lock")


def take_single_lock():
    """→ (拿到了吗, 说明)。拿到的话进程退出时自动清。"""
    import atexit
    import json as _json
    import gpu_lock                      # 复用它的跨平台"进程还活着吗"
    lock = _harvest_lock_path()
    for _ in range(2):
        try:
            os.makedirs(os.path.dirname(lock), exist_ok=True)
        except OSError:
            pass
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                with open(lock, encoding="utf-8") as f:
                    d = _json.load(f)
            except Exception:
                d = {}
            pid = d.get("pid")
            if gpu_lock._alive(pid):
                return False, ("已经有一个采集在跑(pid %s,起于 %s)"
                               % (pid, d.get("起于", "?")))
            # 持有者已经不在了 —— 接管。不这样的话崩一次就永远起不来。
            try:
                os.remove(lock)
            except OSError:
                return False, "锁文件清不掉:%s" % lock
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            _json.dump({"pid": os.getpid(),
                        "起于": time.strftime("%Y-%m-%d %H:%M:%S")},
                       f, ensure_ascii=False)
        atexit.register(lambda: os.path.exists(lock) and os.remove(lock))
        return True, ""
    return False, "抢锁失败"


def main():
    ap = argparse.ArgumentParser(description="自动拉取网上合格素材")
    ap.add_argument("--rounds", type=int, default=0, help="0 = 一直跑")
    ap.add_argument("--per-term", type=int, default=8, help="每个词搜几条")
    ap.add_argument("--max-videos", type=int, default=100000)
    # 用户定的:留 3G 就够(2026-09-01)。原来写死 20G,而数据盘总共才 35G ——
    # 等于 57% 永远空着,磁盘剩 8.2G 时采集就停摆了,明明还能再存几十个视频。
    ap.add_argument("--min-free-gb", type=float, default=3.0,
                    help="磁盘可用下限(G),低于此值停止拉取")
    ap.add_argument("--min-free-ram-gb", type=float, default=3.0,
                    help="可用内存低于此值就等,别和 worker 抢到 OOM")
    ap.add_argument("--pause", type=int, default=20, help="每个视频之间歇几秒")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="只搜不下")
    ap.add_argument("--allow-parallel", action="store_true",
                    help="**不建议**。跳过单实例锁,只在明确知道自己在干什么时用")
    a = ap.parse_args()

    if not a.allow_parallel:
        ok, why = take_single_lock()
        if not ok:
            print("不启动:%s" % why, flush=True)
            print("(想同时跑多个请加 --allow-parallel,但实测会抢库、"
                  "覆盖心跳、把内存压垮)", flush=True)
            return 1

    import shot_split as S
    con = D.init()
    con_t = IT.tdb()
    out_dir = os.path.join(IT.TRIAL_ROOT, "condensed")
    os.makedirs(out_dir, exist_ok=True)

    hb = heartbeat.Beat("auto_harvest")
    n_done = n_kept = n_clips = 0
    rnd = 0
    while a.rounds == 0 or rnd < a.rounds:
        rnd += 1
        _ensure_seen(con_t)
        terms = order_by_yield(con_t, pick_terms(con))
        print("=" * 66, flush=True)
        print("第 %d 轮 | 已处理 %d 个源视频,留用 %d 个,产出 %d 个片段"
              % (rnd, n_done, n_kept, n_clips), flush=True)
        print("搜索词(按缺口排序):%s" % "、".join(t[:26] for t in terms[:4]), flush=True)

        _ensure_seen(con_t)
        cands = []
        for t in terms:
            # **每轮从更深处取**:同一个词第 k 轮跳过前面已经看过的,
            # 否则搜十轮拿到的是同一批东西。
            d = term_depth(con_t, t)
            # **干跑不许写状态。** 否则 --dry-run 会把候选记成"已见"、
            # 把 depth 往前推 —— 明明什么都没下载,真实候选却被凭空消耗掉。
            got, ok = search(t, a.per_term, con_t, d, record=not a.dry_run)
            if not ok:
                # 搜索本身失败(多半是网络),**不推进 depth 也不记 n_new**,
                # 下一轮原样重试。否则这一段会被跳过且再也搜不到。
                continue
            # **不能用 already_seen 判新旧了**:search 内部已经把这一批
            # 全记进 seen,再查 already_seen 会全部命中,一个新素材都挑不出来。
            # 改看 n_hit —— 只有这次是第一次记(=1)才是真的新。
            fresh = []
            for u, ti in got:
                v = vid_of(u)
                r = con_t.execute("SELECT n_hit FROM seen WHERE vid=?",
                                  (v,)).fetchone()
                if a.dry_run:
                    if r:
                        continue                  # 干跑没记,有记录就是旧的
                elif not r or int(r["n_hit"]) != 1:
                    continue                      # 之前就见过
                # **第二道保险**:即使 seen 里是新的,只要 candidates 里有
                # 就说明下载过 —— 回填漏了或 id 解析不一致时兜底。
                if con_t.execute("SELECT 1 FROM candidates WHERE url LIKE ?",
                                 ("%" + v + "%",)).fetchone():
                    continue
                fresh.append((u, ti))
            if not a.dry_run:
                bump_term(con_t, t, a.per_term, len(fresh))
            cands += fresh
        # 去重
        seen, uniq = set(), []
        for u, t in cands:
            if u not in seen:
                seen.add(u); uniq.append((u, t))
        print("找到 %d 个没见过的候选" % len(uniq), flush=True)
        hb.set(阶段="第 %d 轮" % rnd, 进度="累计处理 %d 留用 %d" % (n_done, n_kept),
               当前="新候选 %d 个" % len(uniq))
        if not uniq:
            print("这一轮没有新候选。歇 5 分钟再试。", flush=True)
            time.sleep(300)
            continue
        if a.dry_run:
            for u, t in uniq[:20]:
                print("   %s  %s" % (u[-11:], t[:60]), flush=True)
            return 0

        n_ram_fail = 0
        for u, title in uniq:
            if n_done >= a.max_videos:
                print("到达 --max-videos 上限,停。", flush=True)
                hb.done("到达上限:处理 %d 留用 %d" % (n_done, n_kept)); return 0
            fg = free_gb(IT.TRIAL_ROOT)
            if fg < a.min_free_gb:
                print("磁盘只剩 %.1f G(低于 %.1f G),停止拉取。"
                      % (fg, a.min_free_gb), flush=True)
                hb.done("磁盘不足 %.1fG,停" % fg); return 0
            if not wait_for_ram(a.min_free_ram_gb):
                # **连着等不到内存就直接收工,别一个个耗。**
                # 第一版是 `continue`,于是每个候选各等一小时超时再跳下一个 ——
                # 实测一轮白等 3 小时,一个视频都没下,机器却一直被占着。
                # 内存不够是**全局**状况,不是这个候选的问题:等不到就是等不到,
                # 换下一个候选毫无帮助。候选没打 reason,下次重跑还在队列里。
                n_ram_fail += 1
                if n_ram_fail >= 2:
                    print("连续 %d 次等不到内存,本轮收工(候选保留,下次重跑)。"
                          % n_ram_fail, flush=True)
                    hb.done("内存长期不足,已停")
                    return 0
                continue
            n_ram_fail = 0
            n_done += 1
            hb.set(阶段="下载+筛选", 进度="累计 %d 留用 %d" % (n_done, n_kept),
                   当前=title[:56])
            print("[%d] %s" % (n_done, title[:60]), flush=True)
            got = IT.fetch_many(con_t, [u], workers=1)
            if not got:
                continue
            src = got[0][1]
            stem = os.path.splitext(os.path.basename(src))[0]
            # **崩了 ≠ 判废。** 异常走到下面的 else 分支会写死 reason 再删原片,
            # 于是一次内存不足就永久毁掉一个视频,而且因为 reason 已写,
            # `already_seen` 之后永远跳过它。临时故障不能造成永久删除。
            crashed = False
            try:
                # 只有筛选这一步吃 GPU,下载不占 —— 所以锁只包这一段,
                # 不要把下载也圈进来(下载可能几分钟,白占着 GPU)。
                with gpu_lock.hold("auto_harvest"):
                    outs, err = S.condense(src,
                                           os.path.join(out_dir, "ok_" + stem),
                                           device=a.device, verbose=False)
            except Exception as e:
                outs, err, crashed = [], "出错:" + str(e)[:90], True
            if crashed:
                print("    处理出错(原片保留,下次重跑):%s" % err, flush=True)
                time.sleep(a.pause)
                continue
            if outs:
                n_kept += 1; n_clips += len(outs)
                secs = sum(st["有效总时长"] for _, st in outs)
                print("    留用 %d 个机位 / %.0fs,自动入库" % (len(outs), secs), flush=True)
                _accept(con, con_t, outs)
            else:
                print("    废弃:%s" % err, flush=True)
                # 没用的原片删掉,不然磁盘很快就满
                try:
                    os.remove(src)
                except OSError:
                    pass
            con_t.execute("UPDATE candidates SET reason=? WHERE local_path=?",
                          (("留用%d机位" % len(outs)) if outs else str(err)[:150], src))
            con_t.commit()
            time.sleep(a.pause)
    return 0


def _accept(con, con_t, outs):
    """把剪好的片段收进主库。每个机位一个独立场次名。"""
    import re
    import intake
    for path, st in outs:
        stem = re.sub(r"^ok_", "", os.path.splitext(os.path.basename(path))[0])
        sess = "web_" + stem
        os.makedirs(D.UPLOAD_DIR, exist_ok=True)
        dst = os.path.join(D.UPLOAD_DIR, os.path.basename(path))
        if not os.path.exists(dst):
            shutil.copy2(path, dst)
        ok, why, checks, meta = intake.check(dst)
        row, is_new = D.add_video(con, os.path.basename(path), dst,
                                  uploader_id=None, session_key=sess,
                                  view_hint=None, meta=meta)
        if not is_new:
            os.remove(dst)
            continue
        for c in checks:
            D.add_check(con, row["id"], c["name"], c["passed"], c["detail"])
        D.set_status(con, row["id"], "accepted" if ok else "rejected", why)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
