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


def search(term, n):
    """→ [(url, title)]。用 yt-dlp 自带搜索,不下载。"""
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "noprogress": True,
            "extract_flat": True, "skip_download": True}
    out = []
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info("ytsearch%d:%s" % (n, term), download=False)
            for e in (info or {}).get("entries") or []:
                if not e:
                    continue
                u = e.get("url") or e.get("webpage_url")
                if u and not u.startswith("http"):
                    u = "https://www.youtube.com/watch?v=" + u
                dur = e.get("duration") or 0
                # 太短的凑不出连续段落;太长的下载和处理都不划算
                if u and 60 <= dur <= 1800:
                    out.append((u, (e.get("title") or "")[:90]))
    except Exception as e:
        print("   搜索失败(%s): %s" % (term[:24], str(e)[:70]), flush=True)
    return out


def pick_terms(con):
    """按缺口挑搜索词:缺得最狠的排前面。"""
    terms = []
    try:
        for w in D.wanted(con, limit=8):
            terms += TERM_MAP.get(w["tech"], [])
    except Exception:
        pass
    return terms + GENERIC


def already_seen(con_t, url):
    vid = url.split("v=")[-1].split("&")[0]
    r = con_t.execute("SELECT 1 FROM candidates WHERE url LIKE ?",
                      ("%" + vid + "%",)).fetchone()
    return r is not None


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
    a = ap.parse_args()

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
        terms = pick_terms(con)
        print("=" * 66, flush=True)
        print("第 %d 轮 | 已处理 %d 个源视频,留用 %d 个,产出 %d 个片段"
              % (rnd, n_done, n_kept, n_clips), flush=True)
        print("搜索词(按缺口排序):%s" % "、".join(t[:26] for t in terms[:4]), flush=True)

        cands = []
        for t in terms:
            for u, title in search(t, a.per_term):
                if not already_seen(con_t, u):
                    cands.append((u, title))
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
                continue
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
                outs, err = S.condense(src, os.path.join(out_dir, "ok_" + stem),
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
