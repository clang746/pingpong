# -*- coding: utf-8 -*-
"""任务-035 本机核对网页小程序（只听 127.0.0.1:8765）。

三个核对网页原来是 file:// 双击打开的，浏览器不允许网页自己写硬盘，
所以要有个本机小程序收：网页每点一下就把这一页的全部判断 POST 过来，
立刻写进文件。用户不用再点「导出」。

只用 Python 标准库。只绑 127.0.0.1，不经任何外网；端口 8765 被占就
打印中文提示退出，绝不换端口、绝不碰平台（8620）和真库。

环境变量（只有测试时才设，正式双击 bat 时都不设）：
  REVIEW35_DATA  数据根目录，默认 <DATA_ROOT>/
                 测试时指到自己的临时目录，就不会碰真实判断文件。
  REVIEW35_LOG   日志文件，默认 <数据根>/_wb_035/server.log

三个接口：
  GET  /                       中文首页，列三页链接 + 已判 X 条
  GET  /<页名>/<相对路径>       只发这三个目录里的文件，含 .. 一律拒绝
  GET  /api/load?page=<页名>   读这一页的判断
  POST /api/save?page=<页名>   存这一页的判断
"""
from __future__ import unicode_literals

import csv
import datetime
import glob
import io
import json
import os
import re
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse
from paths import DATA_ROOT

HOST = "127.0.0.1"
# 正式双击「核对网页.bat」时不设这个变量，固定 8765。
# 只有第 5 步的程序化测试才显式设 REVIEW35_PORT=8766，避免和用户正在用的小程序抢端口。
# 程序自己绝不换端口：被占就打印中文提示退出。
PORT = int(os.environ.get("REVIEW35_PORT", "8765"))

DATA = os.environ.get("REVIEW35_DATA", DATA_ROOT)
CSV_PATH = os.path.join(DATA, "骨架判断.csv")
WB035 = os.path.join(DATA, "_wb_035")
LOG_PATH = os.environ.get("REVIEW35_LOG", os.path.join(WB035, "server.log"))

# 页名 → 网页所在目录 / localStorage 存储键 / 默认网页 / 「已判」怎么算
# 以后加页只加一行。
PAGES = {
    "p025": dict(name="025 火柴人对比", dir=os.path.join(DATA, "_wb_025"),
                 key="pp025_cmp", html="对比.html", kind="sel"),
    "p027": dict(name="027 深度检查", dir=os.path.join(DATA, "_wb_027", "查看页"),
                 key="pp_depth27_judge", html="index.html", kind="tags"),
    "p028": dict(name="028 抠图检查", dir=os.path.join(DATA, "_wb_028"),
                 key="sam28_judge_v1", html="index.html", kind="tags"),
    # 任务-040：3D 人对比页。批注是「同一片段多帧多条」，一条一个 id，
    # 所以数据是 {id: {text, method, video_id, start, end, frame, ...}}，
    # 用新 kind="notes"；和平台的 hum32_notes 表没有任何关系。
    "p032": dict(name="040 3D 人对比（逐帧批注）",
                 dir=os.path.join(DATA, "_wb_040", "对比页"),
                 key="pp040_notes", html="compare.html", kind="notes"),
    # 任务-036 球台四角：两页在同一目录（11-08 值班合并 wb-036 时接进来）
    "p036": dict(name="036 球台四角提议", dir=os.path.join(DATA, "_wb_036", "核对页"),
                 key="pp036_table", html="index.html", kind="sel"),
    "p036r2": dict(name="036 第二轮", dir=os.path.join(DATA, "_wb_036", "核对页"),
                   key="pp036_r2", html="第二轮.html", kind="sel",
                   # 和 p036 同一个目录，存盘文件必须分开，否则两页互相覆盖
                   save_name="判断_第二轮_自动保存.json", rec_name="判断_第二轮_记录.jsonl"),
}

# ---- 任务-041：核对台登记的页面（只加，不改上面 PAGES 里任何一条）----
def _hub41_cfg():
    """读 analysis/hub41_pages.json。读不到就当没有，035 原有功能完全不受影响。"""
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hub41_pages.json")
        with io.open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


_hub41_added = set()


def _hub41_load():
    """把核对台登记的页并进 PAGES：已有条目（p025/p027/p028/p032/p036/p036r2）
    由 035/040/036 的会话维护，这里一个字都不碰；只补新页；
    清单里删掉的 hub 页（且是本函数此前加的）也跟着移除。"""
    cfg_ids = set()
    for it in _hub41_cfg().get("pages", []):
        pid = str(it.get("id") or "")
        cfg_ids.add(pid)
        if not pid or pid in PAGES:
            continue
        d = dict(name=it.get("name", pid),
                 dir=os.path.join(DATA, it.get("dir", "")),
                 key=it.get("key", ""), html=it.get("html", "index.html"),
                 kind=it.get("kind", "any"))
        for extra in ("save_name", "rec_name"):
            if it.get(extra):
                d[extra] = it[extra]
        PAGES[pid] = d
        _hub41_added.add(pid)
    for pid in list(_hub41_added):
        if pid not in cfg_ids:
            PAGES.pop(pid, None)
            _hub41_added.discard(pid)


_hub41_load()

_hub41_mtime = [0.0]


def _hub41_check():
    """清单 hub41_pages.json 一变就自动重载——新登记的页面无需重启服务。"""
    try:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "hub41_pages.json")
        mt = os.path.getmtime(p)
    except OSError:
        return
    if mt != _hub41_mtime[0]:
        _hub41_mtime[0] = mt
        _hub41_load()


# ---- 任务-044：点角页（人工点球台四角，供精化管线作最高优先候选）----
_CORNERS = os.path.join(DATA, "_wb_044", "diag", "click_corners.json")


def corners_load():
    try:
        with io.open(_CORNERS, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def corners_save(body):
    sk = str(body.get("sk") or "")
    frame = str(body.get("frame") or "")
    quad = body.get("quad")
    points = body.get("points")
    lines = body.get("lines")
    if not sk or not frame:
        return 400, dict(ok=False, error="缺 sk/frame")
    okq = isinstance(quad, list) and len(quad) == 4
    okp = isinstance(points, dict) and len(points) >= 3
    okl = isinstance(lines, list) and len(lines) >= 1
    if not (okq or okp or okl):
        return 400, dict(ok=False, error="需要 quad(4点) / points(≥3) / lines(≥1条边)")
    with _LOCK:
        d = corners_load()
        rec = dict(frame=frame,
                   at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        if okq:
            rec["quad"] = quad
        if okp:
            rec["points"] = points
        if okl:
            rec["lines"] = lines
        d.setdefault(sk, []).append(rec)
        os.makedirs(os.path.dirname(_CORNERS), exist_ok=True)
        with io.open(_CORNERS, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        return 200, dict(ok=True, n=len(d[sk]))

SAVE_NAME = "判断_自动保存.json"
REC_NAME = "判断_记录.jsonl"
CSV_COLS = ["category", "video_id", "frame", "t", "choice", "note"]

_LOCK = threading.Lock()
_LOG_LOCK = threading.Lock()


def log(msg):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg)
    try:
        d = os.path.dirname(LOG_PATH)
        if d and not os.path.isdir(d):
            os.makedirs(d)
        with _LOG_LOCK:
            with io.open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        pass
    try:
        print(line)
    except Exception:
        pass


def now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_path(page):
    return os.path.join(PAGES[page]["dir"], PAGES[page].get("save_name", SAVE_NAME))


def rec_path(page):
    return os.path.join(PAGES[page]["dir"], PAGES[page].get("rec_name", REC_NAME))


def atomic_write(path, text):
    """先写临时文件，再 os.replace 换名。写到一半断电也不会把文件写坏。"""
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    tmp = os.path.join(d, ".review35_%d_%d.tmp" % (os.getpid(), threading.get_ident()))
    with io.open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path):
    if not os.path.isfile(path):
        return {}
    try:
        with io.open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception as e:
        log("[警] 读 %s 失败：%r（当作空，不覆盖）" % (path, e))
        return {}


def load_data(page):
    return read_json(save_path(page))


def judged_keys(page, data):
    """这一页「已判」的行号集合。三页的数据长不一样，分别算。"""
    kind = PAGES[page]["kind"]
    out = set()
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        if not isinstance(v, dict):
            continue
        if kind == "sel":
            ok = bool(str(v.get("sel") or "").strip()) or bool(str(v.get("note") or "").strip())
        elif kind == "tags":
            # 028 从单选 tag 改成多选 tags；旧数据里的 tag 字符串仍算已判，避免「变少」误判
            ok = (bool(v.get("tags")) or bool(str(v.get("tag") or "").strip())
                  or bool(str(v.get("note") or "").strip()))
        elif kind == "notes":
            # 032/040 对比页：一条批注一个键，正文非空就算这一条已存在
            ok = bool(str(v.get("text") or "").strip())
        elif kind == "any":
            # 任务-041 新并进来的页：数据格式各不相同，只要这一行有任何非空字段
            # 就算已判。宁可多算「已判」也不能少算——少算会让「变少」保护失效。
            ok = any(vv not in (None, "", [], {}) and str(vv).strip()
                     for kk, vv in v.items() if not str(kk).startswith("_"))
        else:
            ok = bool(str(v.get("tag") or "").strip()) or bool(str(v.get("note") or "").strip())
        if ok:
            out.add(str(k))
    return out


def append_record(page, obj):
    """后悔药：每次保存追加一行（时间 + 这次的全部内容），只加不删。"""
    rec = dict(obj)
    rec.setdefault("at", now_str())
    rec.setdefault("page", page)
    p = rec_path(page)
    d = os.path.dirname(p)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with io.open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_csv_rows():
    if not os.path.isfile(CSV_PATH):
        return []
    with io.open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_row_index():
    """(video_id, frame) → 025 网页里的行号 i。解析网页里的 const R=[...]。
    解析不出来就退回 csv 行顺序（已核实两者逐行一致）。"""
    hp = os.path.join(PAGES["p025"]["dir"], "对比.html")
    try:
        with io.open(hp, encoding="utf-8") as f:
            h = f.read()
        m = re.search(r"const\s+R\s*=\s*(\[.*?\]);", h, re.S)
        if m:
            R = json.loads(m.group(1))
            return dict(((str(x["vid"]), str(x["frame"])), i) for i, x in enumerate(R))
    except Exception as e:
        log("[警] 解析 025 网页行号失败，改用 csv 行顺序：%r" % e)
    return {}


def ensure_csv_backup():
    """025 重写 csv 前先备份。只在第一次备份一次就够。"""
    if not os.path.isfile(CSV_PATH):
        return None
    old = glob.glob(os.path.join(DATA, "骨架判断_备份_*.csv"))
    if old:
        return old[0]
    dst = os.path.join(DATA, "骨架判断_备份_%s.csv" % datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    shutil.copy2(CSV_PATH, dst)
    log("已备份 骨架判断.csv → %s" % os.path.basename(dst))
    return dst


def build_csv_text(data, base_rows):
    """按 025 原导出格式（category,video_id,frame,t,choice,note）重写。
    base_rows 用现有 csv 的 82 行做骨架，绝不增行、绝不删行、绝不改前四列。"""
    lines = [",".join(CSV_COLS)]
    for i, r in enumerate(base_rows):
        v = data.get(str(i))
        if not isinstance(v, dict):
            v = {}
        choice = str(v.get("sel") or "")
        note = str(v.get("note") or "").replace(",", "，").replace("\r", " ").replace("\n", " ")
        lines.append(",".join([str(r.get(c, "") or "") for c in CSV_COLS[:4]]
                             + [choice, note]))
    return "\n".join(lines)


def import_csv_once():
    """第一次启动把 骨架判断.csv（034 在读的那份）导成 025 的判断_自动保存.json。
    只补不删：已有文件里缺的行补上，已有的判断绝不覆盖。"""
    page = "p025"
    p = save_path(page)
    cur = read_json(p)
    before = len(judged_keys(page, cur))
    rows = read_csv_rows()
    idx = build_row_index()
    for i, r in enumerate(rows):
        ch = str(r.get("choice") or "").strip()
        nt = str(r.get("note") or "").strip()
        if not ch and not nt:
            continue
        key = str(idx.get((str(r.get("video_id") or ""), str(r.get("frame") or "")), i))
        v = cur.get(key)
        if not isinstance(v, dict):
            v = {}
        if ch and not v.get("sel"):
            v["sel"] = ch
        if nt and not v.get("note"):
            v["note"] = nt
        cur[key] = v
    after = len(judged_keys(page, cur))
    if not os.path.isfile(p) or after > before:
        atomic_write(p, json.dumps(cur, ensure_ascii=False, indent=1))
        append_record(page, dict(action="import_csv", csv=os.path.basename(CSV_PATH),
                                 count=after, data=cur))
        log("首启导入 骨架判断.csv → p025：已判 %d 条（导入前 %d 条）" % (after, before))
    else:
        log("首启导入跳过：p025 已有 %d 条，csv 没带来新判断" % before)
    return after


def merge_data(page, old, incoming):
    """file:// 旧数据搬运：只增不减。
    同一行两边都有 → 以旧的（含 csv 导入的）为准，只把旧数据里空着的字段补上；
    只有一边有 → 保留。合并后一定 ≥ 每个来源。"""
    out = dict(old)
    added = 0
    if not isinstance(incoming, dict):
        return out, 0
    for k, v in incoming.items():
        k = str(k)
        if k not in out:
            out[k] = v
            if isinstance(v, dict) and (v.get("sel") or v.get("tag") or v.get("tags")
                                        or v.get("note") or v.get("text")):
                added += 1
            continue
        ov, nv = out[k], v
        if not isinstance(ov, dict) or not isinstance(nv, dict):
            continue
        m = dict(ov)
        for kk, vv in nv.items():
            if kk.startswith("_"):
                continue
            if not m.get(kk) and vv:
                m[kk] = vv
        out[k] = m
    return out, added


def do_save(page, body):
    """返回 (http_status, dict)。三条硬规矩都在这里。"""
    data = body.get("data")
    if not isinstance(data, dict):
        return 400, dict(ok=False, error="这次没存：内容格式不对，请刷新")
    clear = bool(body.get("clear"))
    merge = bool(body.get("merge"))

    with _LOCK:
        old = load_data(page)
        old_keys = judged_keys(page, old)

        if merge:
            new, added = merge_data(page, old, data)
            if added == 0 and json.dumps(new, ensure_ascii=False, sort_keys=True) == \
                    json.dumps(old, ensure_ascii=False, sort_keys=True):
                return 200, dict(ok=True, count=len(old_keys), merged=0,
                                 saved_at=now_str(), unchanged=True)
            action = "merge"
        else:
            new = data
            added = 0
            action = "clear" if clear else "save"

        new_keys = judged_keys(page, new)
        lost = old_keys - new_keys

        # 硬规矩 3：新内容比旧内容少了已判的行 → 不覆盖（除非用户明确点了清空）
        if lost and not clear and not merge:
            n = len(lost)
            log("[拒] %s 这次少了 %d 条已判的行，未覆盖" % (page, n))
            return 409, dict(ok=False, lost=n,
                             error="这次没存：比原来少了 %d 条，可能是数据没加载上，请刷新" % n)

        # 025 额外：csv 也不许比原来少已判的行
        base_rows = []
        if page == "p025":
            base_rows = read_csv_rows()
            if base_rows:
                old_csv_judged = sum(1 for r in base_rows if str(r.get("choice") or "").strip())
                new_csv_text = build_csv_text(new, base_rows)
                new_csv_judged = sum(1 for line in new_csv_text.split("\n")[1:]
                                     if line.split(",")[4:5] and line.split(",")[4].strip())
                if new_csv_judged < old_csv_judged and not clear and not merge:
                    log("[拒] p025 csv 会从 %d 条变成 %d 条，未覆盖" % (old_csv_judged, new_csv_judged))
                    return 409, dict(ok=False, lost=old_csv_judged - new_csv_judged,
                                     error="这次没存：比原来少了 %d 条，可能是数据没加载上，请刷新"
                                           % (old_csv_judged - new_csv_judged))

        # 硬规矩 1：先写临时文件再改名替换
        atomic_write(save_path(page), json.dumps(new, ensure_ascii=False, indent=1) + "\n")
        # 硬规矩 2：每次保存往 jsonl 追加一行（时间 + 这次的全部内容）
        append_record(page, dict(action=action, clear=clear, merge=merge,
                                 count=len(new_keys), merged=added, data=new))

        if page == "p025" and base_rows:
            ensure_csv_backup()
            atomic_write(CSV_PATH, build_csv_text(new, read_csv_rows()))

        log("存 %s：%s 已判 %d 条（原 %d，搬来 %d，清空=%s）"
            % (page, action, len(new_keys), len(old_keys), added, clear))
        return 200, dict(ok=True, count=len(new_keys), merged=added,
                         lost=0, saved_at=now_str())


_OK_HOSTS = {"127.0.0.1:%d" % PORT, "localhost:%d" % PORT}
_OK_ORIGINS = {"null", "http://127.0.0.1:%d" % PORT, "http://localhost:%d" % PORT}


class Handler(BaseHTTPRequestHandler):
    server_version = "Review35/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # 不往 stderr 刷屏，只记自己的日志文件
        try:
            log("HTTP " + (fmt % args))
        except Exception:
            pass

    def _cors(self):
        # 核对时(Claude 值班 11-06)收紧：原来对所有回应都发「Allow-Origin: *」，
        # 小程序开着时，浏览器里随便哪个外网网页都能读走学生画面的图。
        # 现在只有 /api/ 两个接口、且来源是 file://（null）或本机自己，才放行跨域；
        # 图片和网页一律不放行（从 127.0.0.1:8765 打开是同源，本来就不需要）。
        origin = self.headers.get("Origin")
        if urlparse(self.path).path.startswith("/api/") and origin in _OK_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            # Chrome 从 file:// 访问 127.0.0.1 会发 Private Network 预检，明确放行
            if self.headers.get("Access-Control-Request-Private-Network") == "true":
                self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Cache-Control", "no-store")

    def _host_ok(self):
        # 防「DNS 重绑定」：外网网页把自己的域名解析到 127.0.0.1 也能连进来，
        # 这时 Host 头是它的域名。只认本机地址。
        if (self.headers.get("Host") or "").lower() in _OK_HOSTS:
            return True
        self._text(403, "只接受本机地址 http://127.0.0.1:%d/" % PORT)
        return False

    def _json(self, status, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self._cors()
        self.end_headers()
        self.wfile.write(b)

    def _text(self, status, text, ctype="text/plain; charset=utf-8"):
        b = text.encode("utf-8") if isinstance(text, str) else text
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self._cors()
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        if not self._host_ok():
            return
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._cors()
        self.end_headers()

    def do_GET(self):
        if not self._host_ok():
            return
        u = urlparse(self.path)
        path = unquote(u.path)
        # 任务-041（只加，不改下面原来的首页）：核对台优先；测试数据根没有核对台
        # 时自动落回 035 原首页，老的测试一个都不受影响。
        if path in ("/", "/index.html", "/核对台.html"):
            h = _hub41_home_html()
            if h is not None:
                return self._text(200, h, "text/html; charset=utf-8")
        if path in ("/", "/index.html"):
            return self._text(200, home_html(), "text/html; charset=utf-8")
        if path == "/favicon.ico":
            return self._text(204, b"", "image/x-icon")
        if path.startswith("/api/"):
            return self.api_get(path, parse_qs(u.query))
        return self.serve_static(path)

    def do_POST(self):
        if not self._host_ok():
            return
        u = urlparse(self.path)
        if u.path == "/api/corners":
            try:
                n = int(self.headers.get("Content-Length") or "0")
                if n <= 0 or n > 1024 * 1024:
                    raise ValueError("长度不对 %d" % n)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception as e:
                return self._json(400, dict(ok=False, error="读不懂（%s）" % e))
            return self._json(*corners_save(body))
        if u.path != "/api/save":
            return self._json(404, dict(ok=False, error="没有这个接口"))
        try:
            n = int(self.headers.get("Content-Length") or "0")
            if n <= 0 or n > 20 * 1024 * 1024:
                raise ValueError("长度不对 %d" % n)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception as e:
            return self._json(400, dict(ok=False, error="这次没存：请求读不懂（%s）" % e))
        q = parse_qs(u.query)
        page = (q.get("page") or [""])[0] or body.get("page") or ""
        if page not in PAGES:
            return self._json(404, dict(ok=False, error="没有这一页：%s" % page))
        status, obj = do_save(page, body)
        return self._json(status, obj)

    def api_get(self, path, q):
        _hub41_check()                    # 清单变了自动重载
        # 任务-041：核对台标签的实时读数（只加，不改 /api/load）
        if path == "/api/hub41_status":
            return self._json(200, dict(ok=True, pages=hub41_status()))
        if path == "/api/corners":
            return self._json(200, dict(ok=True, data=corners_load()))
        if path != "/api/load":
            return self._json(404, dict(ok=False, error="没有这个接口"))
        page = (q.get("page") or [""])[0]
        if page not in PAGES:
            return self._json(404, dict(ok=False, error="没有这一页：%s" % page))
        d = load_data(page)
        return self._json(200, dict(ok=True, page=page, key=PAGES[page]["key"],
                                    count=len(judged_keys(page, d)), data=d))

    def serve_static(self, path):
        _hub41_check()                    # 清单变了自动重载（新页面免重启）
        # 只允许 /<页名>/... ，且必须落在该页目录里；含 .. 一律拒绝
        parts = [p for p in path.split("/") if p]
        if not parts or parts[0] not in PAGES:
            return self._text(403, "只允许打开这三个核对网页目录里的文件")
        if any(p == ".." or "\\" in p or "\x00" in p for p in parts):
            return self._text(403, "路径不合法（拒绝 ..）")
        cfg = PAGES[parts[0]]
        rel = os.path.join(*parts[1:]) if len(parts) > 1 else cfg["html"]
        root = os.path.realpath(cfg["dir"])
        full = os.path.realpath(os.path.join(root, rel))
        if full != root and not full.startswith(root + os.sep):
            return self._text(403, "路径不合法（不在网页目录里）")
        if os.path.isdir(full):
            full = os.path.join(full, "index.html")
        if not os.path.isfile(full):
            return self._text(404, "没有这个文件：%s" % path)
        ext = os.path.splitext(full)[1].lower()
        ctype = {
            ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
            ".csv": "text/csv; charset=utf-8", ".png": "image/png",
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
            ".svg": "image/svg+xml", ".ico": "image/x-icon",
            ".webp": "image/webp", ".npz": "application/octet-stream",
        }.get(ext, "application/octet-stream")
        try:
            with open(full, "rb") as f:
                b = f.read()
        except Exception as e:
            return self._text(500, "读取失败：%r" % e)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self._cors()
        self.end_headers()
        self.wfile.write(b)


def hub41_status():
    """任务-041：核对台顶上标签的实时读数（已判条数 / 最后判断时间 / 总数）。"""
    out = {}
    for it in _hub41_cfg().get("pages", []):
        pid = str(it.get("id") or "")
        if not pid or pid not in PAGES:
            continue
        n = len(judged_keys(pid, load_data(pid)))
        last = ""
        try:
            rp = rec_path(pid)
            if os.path.isfile(rp):
                with io.open(rp, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            last = str(json.loads(line).get("at") or "") or last
                        except Exception:
                            pass
        except Exception:
            pass
        out[pid] = dict(count=n, total=it.get("total"), last=last,
                        status=it.get("status", "active"),
                        name=it.get("name", pid), topic=it.get("topic", ""),
                        task=it.get("task", ""))
    return out


def _hub41_home_html():
    """核对台首页（单文件、内嵌全部 CSS/JS，无外链）。读不到就返回 None，
    035 的测试实例（数据根在临时目录）会照旧落回原来的 home_html()。"""
    try:
        p = os.path.join(DATA, "_wb_041", "核对台.html")
        with io.open(p, encoding="utf-8") as f:
            return f.read()
    except Exception:
        return None


def home_html():
    rows = []
    for page, cfg in PAGES.items():
        n = len(judged_keys(page, load_data(page)))
        link = "/%s/%s" % (page, quote(cfg["html"]))
        rows.append(
            '<li><a href="%s" style="font-size:17px;font-weight:600">%s</a>'
            '<span style="color:#0a7a3d;margin-left:12px">已判 %d 条</span>'
            '<div style="color:#666;font-size:13px">%s</div></li>'
            % (link, cfg["name"], n, cfg["dir"]))
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>核对网页（勾选即存）</title><style>
body{font-family:"Microsoft YaHei",system-ui,sans-serif;background:#f6f7f9;color:#222;
margin:0;padding:24px;max-width:860px}
h1{font-size:22px;margin:0 0 6px}
.tip{background:#fff8dc;border:1px solid #e8d68a;border-radius:8px;padding:12px 14px;
margin:14px 0;font-size:14px;line-height:1.8}
ul{list-style:none;padding:0}
li{background:#fff;border:1px solid #e3e5e8;border-radius:8px;padding:14px 16px;margin:10px 0}
a{color:#1668dc}
.f{color:#777;font-size:12px;margin-top:18px;line-height:1.7}
</style></head><body>
<h1>核对网页 · 一勾选就存进文件</h1>
<div class="tip"><b>点任意一页，像以前一样点按钮或写备注就行，不用再点「导出」。</b><br>
每点一下，右上角出现绿字「已存 ✓」就是写进硬盘了；判断在文件里，关掉浏览器再开还在。<br>
这个小程序只听本机 127.0.0.1:8765，外面连不上，画面不会出门。</div>
<ul>%s</ul>
<div class="f">判断文件：每页目录下的 <code>判断_自动保存.json</code>（每次存都原子替换）；
<code>判断_记录.jsonl</code> 只加不删，是后悔药。<br>
025 的判断同时按原格式写回 <code>骨架判断.csv</code>（任务-034 在读的那份），
第一次重写前已自动备份；已判的行只增不减。<br>
原来的「导出」按钮都留着，想导出照样能导。</div>
</body></html>""" % "".join(rows)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # 不许两个进程同时绑同一个端口：被占就报错退出，不换端口
    allow_reuse_address = False


def main():
    try:
        os.makedirs(WB035, exist_ok=True)
    except Exception:
        pass
    log("启动：数据根=%s  端口=%s:%d" % (DATA, HOST, PORT))
    for _page, _cfg in PAGES.items():
        try:
            os.makedirs(_cfg["dir"], exist_ok=True)
        except Exception as e:
            log("[警] 建目录失败 %s：%r" % (_cfg["dir"], e))
    import_csv_once()
    for page in PAGES:
        log("  %s：已判 %d 条，目录=%s" % (page, len(judged_keys(page, load_data(page))),
                                     PAGES[page]["dir"]))
    try:
        httpd = Server((HOST, PORT), Handler)
    except OSError as e:
        # pythonw 没有控制台，sys.stdout 可能是 None；中文提示一律走 log() 写文件
        log("【核对网页】%d 端口已经被占用了：%r" % (PORT, e))
        log("多半是小程序已经在跑：请直接用浏览器打开 http://127.0.0.1:%d/ ，"
            "不要重复双击「核对网页.bat」。" % PORT)
        log("如果确实不是，请关掉占端口的程序再试。")
        try:
            print("【核对网页】%d 端口已经被占用了。多半是小程序已经在跑，"
                  "直接用浏览器打开 http://127.0.0.1:%d/ 即可。" % (PORT, PORT))
        except Exception:
            pass
        sys.exit(1)
    log("已就绪：http://127.0.0.1:8765/  （只绑本机）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("收到停止信号，退出")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
