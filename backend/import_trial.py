#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""网络素材可行性试验台 —— **与主库完全隔离**。

## 为什么要隔离

用户明确要求:「做这个通道,但是不要和已有的路线混在,单独隔离出来测试」。

隔离做到了什么程度:

  1. **独立的数据库文件** `import_trial.db`,不是主库里的一张表。
     主库的 videos / labels 一行都不会被碰到。
  2. **独立的下载目录** `import_trial/`,不在 uploads 下面。
  3. **从不调用 `D.add_video`**。试验台只回答一个问题:
     「这段网上的视频,能不能过我们的质检」。它不产生训练数据。
  4. 复用 `intake.check` 本体 —— 判定标准必须和正式通道**完全一致**,
     否则测出来的通过率没有参考价值。这是唯一共享的东西,而且是只读调用。

想把某一段真正收进训练集时,走正常上传流程,由人另行决定。

## 为什么值得先测

现有语料实测:比赛转播中位 2.09%、教学视频中位 3.06% 的机位位移,
而网上最多的恰恰是这两类。业余固定机位练球才是有用的那类,但占比小。
所以「爬取网上视频」到底可不可行,取决于一个数字:**通过率**。
低于两成就不该在这条路上继续投入。

## 用法

    python backend/import_trial.py --url "<视频地址>"
    python backend/import_trial.py --file urls.txt      # 一行一个地址
    python backend/import_trial.py --local D:/some.mp4  # 已经下好的本地文件
    python backend/import_trial.py --report             # 看累计通过率

## 关于来源

工具不预设任何站点,只处理你明确给出的地址。各站点的服务条款、以及素材的
版权归属,由使用者自行判断 —— 这不是工具能替你决定的事。
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D          # 只为拿到数据目录位置,不写它的库
import intake           # 只读复用质检逻辑

# --- 隔离区 -----------------------------------------------------------------
TRIAL_ROOT = os.environ.get(
    "PINGPONG_TRIAL", os.path.join(os.path.dirname(D.UPLOAD_DIR), "import_trial"))
TRIAL_DB = os.path.join(TRIAL_ROOT, "import_trial.db")
TRIAL_MEDIA = os.path.join(TRIAL_ROOT, "media")

SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    id          INTEGER PRIMARY KEY,
    url         TEXT,
    source      TEXT,              -- 站点域名,用来分来源看通过率
    title       TEXT,
    duration    REAL,
    added_at    TEXT,
    stage       TEXT,              -- pending / downloaded / checked / download_failed
    passed      INTEGER,           -- 1 通过 0 拒收 NULL 还没测
    reason      TEXT,
    motion      REAL,              -- 机位位移(占画面宽的比例)
    checks_json TEXT,
    local_path  TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_cand_url ON candidates(url);
"""


def tdb():
    os.makedirs(TRIAL_MEDIA, exist_ok=True)
    con = sqlite3.connect(TRIAL_DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# --- 下载 -------------------------------------------------------------------
#
# ## 为什么下载要放进子进程
#
# 这个卡死修过一次又复发了,原因是**选错了超时的种类**:
#
#   `socket_timeout` 只管**单次 socket 读写**。一个每 29 秒吐一个字节的
#   连接永远不超时,也永远下不完 —— 它一直"有进展",只是慢到没有意义。
#   `retries` 也救不了:根本没触发失败,谈不上重试。
#
#   而且 `merge_output_format` 会调 **ffmpeg 合并**音视频,那是另一个进程,
#   完全不在 yt-dlp 任何超时的管辖范围内。
#
# 实测代价:auto_harvest 卡 **446 分钟**(7.4 小时),CPU 为 0,心跳不动,
# 后面所有候选一个都不处理。之前还有一次 49 分钟。盘上留下 34MB 的 .part 垃圾。
#
# 唯一管用的是**从外面按墙钟计时,到点强杀**。所以:
#
#   1. yt-dlp 跑在**子进程**里(同一个解释器,`-m yt_dlp`,环境一致)
#   2. `subprocess` 的 timeout 到点就杀
#   3. **杀进程树**(`taskkill /T`)—— ffmpeg 是孙进程,只杀直接子进程它会留下
#   4. 清掉 .part / .ytdl 半成品,免得下次看见一堆垃圾
#
# 顺带用 `--print` 把**上传者/频道**取出来:按缺口采素材时要限制同源数量
# (同一个频道每个技术最多 2 段),没有频道信息就无从限制。

HARD_TIMEOUT_S = 420        # 单个视频最多下这么久(含 ffmpeg 合并),到点强杀
_PRINT_SEP = "\x1f"         # 单元分隔符,标题里不会出现
_PRINT_TAG = "@@FETCHED@@"   # after_move 作用域:真的下载落盘了才响
_PRINT_META = "@@META@@"     # 默认作用域:不管下没下都响,用来兜底


def _kill_tree(pid):
    """连孙进程一起杀。ffmpeg 是 yt-dlp 的子进程,只杀 yt-dlp 会把它留下。"""
    try:
        if sys.platform.startswith("win"):
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, timeout=30)
        else:
            import signal
            os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception:
        pass


def _sweep_partials(vid=""):
    """清掉半成品。留着只会占地方,而且下次看见会以为下好了。"""
    n = 0
    try:
        for f in os.listdir(TRIAL_MEDIA):
            if vid and not f.startswith(vid):
                continue
            if f.endswith((".part", ".ytdl", ".temp")) or ".part-Frag" in f:
                try:
                    os.remove(os.path.join(TRIAL_MEDIA, f))
                    n += 1
                except OSError:
                    pass
    except OSError:
        pass
    return n


def fetch(url, max_mb=500, timeout_s=HARD_TIMEOUT_S):
    """下载到隔离目录。返回 (本地路径, 信息) 或 (None, 错误原因)。

    信息里带 title / uploader / channel_id / duration —— `uploader` 和
    `channel_id` 是**同源限量**用的,别删。
    """
    try:
        import yt_dlp          # noqa: F401  只为确认装了
    except ImportError:
        return None, "没装 yt-dlp:pip install yt-dlp"

    vid = url.split("v=")[-1].split("&")[0] if "v=" in url else ""
    tmpl = _PRINT_SEP.join(["%(filepath)s", "%(title)s", "%(uploader)s",
                            "%(channel_id)s", "%(duration)s"])
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--quiet", "--no-warnings", "--no-progress", "--no-playlist",
        # 只取 720p 以内:质检看的是机位和人物占比,更高分辨率没有额外信息,
        # 却要多花几倍的下载和解码时间。
        "-f", "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
        "--merge-output-format", "mp4",
        # 这几条仍然留着 —— 它们能让**能正常失败**的情况快点失败,
        # 只是挡不住"一直慢"那种,所以外面还有硬超时兜底。
        "--socket-timeout", "30", "--retries", "3", "--fragment-retries", "3",
        "--max-filesize", "%dM" % max_mb,
        "-o", os.path.join(TRIAL_MEDIA, "%(id)s.%(ext)s"),
        "--print", "after_move:" + _PRINT_TAG + tmpl,
        # **第二个钩子,默认作用域。** `after_move` 只在"真的下载并落盘"时触发;
        # 文件**已经在盘上**时 yt-dlp 直接跳过,那个钩子一次都不响 ——
        # 第一版因此把"早就下好了"判成"下载没成功",任何重跑都会失败。
        # 默认作用域的 print 不管下没下都会输出,用它兜底拿元数据。
        "--print", _PRINT_META + _PRINT_SEP.join(
            ["%(id)s", "%(title)s", "%(uploader)s",
             "%(channel_id)s", "%(duration)s"]),
        url,
    ]
    kw = {"capture_output": True, "text": True, "encoding": "utf-8",
          "errors": "replace", "timeout": timeout_s}
    if sys.platform.startswith("win"):
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True,
                             encoding="utf-8", errors="replace",
                             **{k: v for k, v in kw.items()
                                if k in ("creationflags", "start_new_session")})
        try:
            so, se = p.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(p.pid)
            try:
                p.communicate(timeout=30)
            except Exception:
                pass
            n = _sweep_partials(vid)
            return None, ("下载超时(超过 %d 秒强杀,清掉 %d 个半成品)"
                          % (timeout_s, n))
    except Exception as e:
        return None, ("起子进程失败:" + str(e))[:200]

    def _fields(tag, n):
        for ln in (so or "").splitlines():
            if ln.startswith(tag):
                f = ln[len(tag):].split(_PRINT_SEP)
                return (f + [""] * n)[:n]
        return None

    moved = _fields(_PRINT_TAG, 5)      # 真下载了才有
    meta = _fields(_PRINT_META, 5)      # 不管下没下都有
    if not moved and not meta:
        err = (se or so or "").strip().replace("\n", " ")
        return None, (err or "没有输出,下载没成功")[:200]

    if moved:
        path, title, uploader, chan, dur = moved
    else:
        # 走到这里说明 yt-dlp 跳过了下载(文件早就在盘上)。
        # 按视频 id 在目录里找现成的文件 —— 半成品(.part)不算。
        vid2, title, uploader, chan, dur = meta
        path = ""
        for ext in (".mp4", ".mkv", ".webm"):
            cand = os.path.join(TRIAL_MEDIA, (vid2 or vid) + ext)
            if os.path.exists(cand):
                path = cand
                break
    if not path or not os.path.exists(path):
        # yt-dlp 偶尔报的扩展名和落盘的不一致,按同名找一遍
        base = os.path.splitext(path or "")[0]
        for ext in (".mp4", ".mkv", ".webm"):
            if base and os.path.exists(base + ext):
                path = base + ext
                break
    if not path or not os.path.exists(path):
        return None, "下载完成但找不到文件"
    try:
        dur = int(float(dur))
    except (TypeError, ValueError):
        dur = 0
    return path, {"title": title, "uploader": uploader,
                  "channel_id": chan, "duration": dur}


# --- 并行下载 ---------------------------------------------------------------
def fetch_many(con, urls, workers=4):
    """并行下载。**只并行下载,不并行质检** ——
    下载卡在网络上,并行有意义;质检和骨架都是纯 CPU,并行只会互相拖慢,
    而且机器上还有别的活在跑。
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    todo = []
    for u in urls:
        row = con.execute("SELECT * FROM candidates WHERE url=?", (u,)).fetchone()
        if row and row["stage"] in ("checked", "downloaded"):
            continue
        if not row:
            from urllib.parse import urlparse
            con.execute("INSERT INTO candidates(url,source,added_at,stage)"
                        " VALUES(?,?,?,'pending')",
                        (u, urlparse(u).netloc, now()))
        todo.append(u)
    con.commit()
    if not todo:
        print("没有需要下载的(都下过了)")
        return []
    print("并行下载 %d 个(%d 个线程)..." % (len(todo), workers), flush=True)
    got = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch, u): u for u in todo}
        for k, f in enumerate(as_completed(futs), 1):
            u = futs[f]
            try:
                path, info = f.result()
            except Exception as e:
                path, info = None, str(e)[:160]
            if path:
                con.execute("UPDATE candidates SET stage='downloaded', title=?,"
                            " local_path=? WHERE url=?",
                            ((info.get("title") or "")[:200], path, u))
                got.append((u, path))
                print("  [%d/%d] OK   %s" % (k, len(todo), (info.get("title") or u)[:56]), flush=True)
            else:
                con.execute("UPDATE candidates SET stage='download_failed',"
                            " reason=? WHERE url=?", (str(info)[:200], u))
                print("  [%d/%d] 失败 %s -> %s" % (k, len(todo), u[-16:], str(info)[:60]), flush=True)
            con.commit()
    return got


# --- 质检(复用正式通道的同一套判定) ----------------------------------------
def judge(con, cid, path):
    ok, why, checks, meta = intake.check(path)
    motion = None
    for c in checks:
        if "机位" in c["name"]:
            import re
            m = re.search(r"([\d.]+)%", c["detail"] or "")
            if m:
                motion = float(m.group(1)) / 100
    con.execute(
        "UPDATE candidates SET stage='checked', passed=?, reason=?,"
        " motion=?, checks_json=?, duration=? WHERE id=?",
        (1 if ok else 0, why, motion,
         json.dumps(checks, ensure_ascii=False), meta.get("duration"), cid))
    con.commit()
    return ok, why, motion


def add_and_run(con, url=None, local=None, keep=False):
    """加一个候选并立刻走完流程。"""
    key = url or ("file://" + os.path.abspath(local))
    row = con.execute("SELECT * FROM candidates WHERE url=?", (key,)).fetchone()
    if row and row["stage"] == "checked":
        print("  已测过,跳过:%s" % key[:70])
        return None
    if not row:
        src = ""
        if url:
            from urllib.parse import urlparse
            src = urlparse(url).netloc
        con.execute("INSERT INTO candidates(url,source,added_at,stage)"
                    " VALUES(?,?,?,'pending')", (key, src, now()))
        con.commit()
        row = con.execute("SELECT * FROM candidates WHERE url=?", (key,)).fetchone()

    if local:
        path = local
        if not os.path.exists(path):
            con.execute("UPDATE candidates SET stage='download_failed',"
                        " reason='本地文件不存在' WHERE id=?", (row["id"],))
            con.commit()
            print("  文件不存在:%s" % local)
            return None
    else:
        print("  下载中:%s" % url[:70], flush=True)
        path, info = fetch(url)
        if not path:
            con.execute("UPDATE candidates SET stage='download_failed',"
                        " reason=? WHERE id=?", (str(info)[:200], row["id"]))
            con.commit()
            print("  下载失败:%s" % str(info)[:90])
            return None
        con.execute("UPDATE candidates SET stage='downloaded', title=?,"
                    " local_path=? WHERE id=?",
                    (info.get("title", "")[:200], path, row["id"]))
        con.commit()

    print("  质检中...", flush=True)
    ok, why, motion = judge(con, row["id"], path)
    print("  %s  机位位移 %s  %s"
          % ("通过" if ok else "拒收",
             ("%.3f%%" % (motion * 100)) if motion is not None else "?",
             "" if ok else ("原因:" + str(why)[:60])))
    if not keep and not local and not ok:
        # 没通过的不留文件,免得试验目录越堆越大
        try:
            os.remove(path)
        except OSError:
            pass
    return ok


def report(con):
    rows = con.execute("SELECT * FROM candidates").fetchall()
    if not rows:
        print("还没有候选。用 --url 或 --file 加一些。")
        return
    checked = [r for r in rows if r["stage"] == "checked"]
    dl_fail = [r for r in rows if r["stage"] == "download_failed"]
    ok = [r for r in checked if r["passed"]]
    print("=" * 62)
    print("网络素材可行性 —— 累计结果(隔离试验台,未进主库)")
    print("=" * 62)
    print("候选总数    %d" % len(rows))
    print("下载失败    %d" % len(dl_fail))
    print("完成质检    %d" % len(checked))
    if checked:
        print("**通过率    %d/%d = %.0f%%**"
              % (len(ok), len(checked), 100 * len(ok) / len(checked)))
    print()
    if checked:
        by = {}
        for r in checked:
            by.setdefault(r["source"] or "本地文件", []).append(r)
        print("按来源:")
        for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
            n_ok = sum(1 for x in v if x["passed"])
            print("   %-28s %d/%d 通过" % (k, n_ok, len(v)))
        print()
        print("被拒的原因分布:")
        cause = {}
        for r in checked:
            if not r["passed"]:
                c = (r["reason"] or "?").split("(")[0][:28]
                cause[c] = cause.get(c, 0) + 1
        for k, v in sorted(cause.items(), key=lambda kv: -kv[1]):
            print("   %-30s %d" % (k, v))
        mv = [r["motion"] for r in checked if r["motion"] is not None]
        if mv:
            mv.sort()
            print()
            print("机位位移分布:最小 %.3f%%  中位 %.3f%%  最大 %.3f%%"
                  % (mv[0] * 100, mv[len(mv) // 2] * 100, mv[-1] * 100))
    print()
    if checked:
        rate = len(ok) / len(checked)
        if rate < 0.2:
            print("通过率低于 20% —— 这条路不值得继续投入。")
        elif rate < 0.5:
            print("通过率一般。值得筛选特定类型(固定机位练球/多球训练)再试。")
        else:
            print("通过率不错。可以考虑把通过的那些手动收进正式通道。")


def main():
    ap = argparse.ArgumentParser(
        description="网络素材可行性试验台(与主库完全隔离)")
    ap.add_argument("--url", action="append", help="视频地址,可重复")
    ap.add_argument("--file", help="文本文件,一行一个地址")
    ap.add_argument("--local", action="append", help="已下好的本地文件")
    ap.add_argument("--keep", action="store_true", help="被拒的也留着文件")
    ap.add_argument("--report", action="store_true", help="只看累计结果")
    ap.add_argument("--download-only", action="store_true",
                    help="只并行下载,不质检(质检吃 CPU,可以等空了再跑)")
    ap.add_argument("--workers", type=int, default=4, help="下载并发数")
    a = ap.parse_args()

    con = tdb()
    if a.report or not (a.url or a.file or a.local):
        report(con)
        return 0

    urls = list(a.url or [])
    if a.file:
        # 文件不存在时给条能照做的提示,而不是甩一堆堆栈
        if not os.path.exists(a.file):
            print("找不到文件:%s" % a.file)
            print()
            print("这个文件需要你自己建,一行写一个视频地址。")
            print("项目根目录下已经有一个模板 urls.txt,里面写了该找什么样的视频。")
            print("在它末尾贴上地址,然后:")
            print("    python backend/import_trial.py --file urls.txt")
            return 1
        with open(a.file, encoding="utf-8") as f:
            urls += [x.strip() for x in f
                     if x.strip() and not x.strip().startswith("#")]
        if not urls:
            print("%s 里还没有地址(只有注释)。" % a.file)
            print("在文件末尾一行一个贴上视频地址再运行。")
            return 1

    print("试验目录:", TRIAL_ROOT)
    print("(结果只写这里,主库不受影响)")
    print()
    if a.download_only:
        got = fetch_many(con, urls, workers=a.workers)
        print()
        print("下载完 %d 个。质检和剪辑另跑(它们吃 CPU):" % len(got))
        print("    python backend/import_trial.py --report")
        return 0
    for i, u in enumerate(urls, 1):
        print("[%d/%d]" % (i, len(urls)), flush=True)
        add_and_run(con, url=u, keep=a.keep)
    for i, p in enumerate(a.local or [], 1):
        print("[本地 %d]" % i, flush=True)
        add_and_run(con, local=p, keep=True)
    print()
    report(con)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
