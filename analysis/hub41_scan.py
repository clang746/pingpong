# -*- coding: utf-8 -*-
"""任务-041 第 0 步：盘点所有给用户判的核对页（只读文本，不打开任何图片）。

产出：
  _wb_041\\页面清单.md   人看的清单
  _wb_041\\盘点.json     程序用的结构化结果
  --check-pages          核对 hub41_pages.json 是否把所有页面都登记了

顺带探测每页：localStorage 键、有没有引用 review35_autosave.js、有没有
「导出」按钮、判断文件在哪、判了几条、最后判断时间。
"""
from __future__ import unicode_literals

import datetime
import io
import json
import os
import re
import sys
import time

DATA = os.environ.get("HUB41_DATA", r"E:\pingpong_data")
OUT = os.path.join(DATA, "_wb_041")
HERE = os.path.dirname(os.path.abspath(__file__))
PAGES_JSON = os.path.join(HERE, "hub41_pages.json")

# 不是给用户判的页面：测试假页面、第三方包、通知文档、模板、测试页、空文件
SKIP_DIR = ("test_data", "venv", "node_modules", "site-packages", "__pycache__",
            os.path.join("_wb_038", "tmp"), os.path.join("_wb_023", "publish"),
            os.path.join("_wb_023", "通知文档旧版归档"))
SKIP_FILE = ("_notice_latest", "_player_template", "_viewer_template", "formatted-",
             "review35_fake.html", "label_dom.html", "hub41_all.html", "核对台.html")
SKIP_EXACT_DIR = ("_wb_023",)

TASK_OF = {
    "_wb_011": "011", "_wb_012": "012", "_wb_018": "018",
    "_wb_025": "025", "_wb_027": "027", "_wb_028": "028",
    "_wb_029": "029", "_wb_032": "032", "_wb_034": "034",
    "_wb_036": "036", "_wb_038": "038", "_wb_040": "040（3D 人对比）",
    "_堵塞点图集": "堵塞点图集（第一轮）",
    "_堵塞点图集_第二轮": "堵塞点图集（第二轮）",
}

STATUS = {
    "_wb_011": "已被 038 合成页替代（留着倒回去看）",
    "_wb_012": "已被 038 合成页替代（留着倒回去看）",
    "_wb_018": "已被 038 合成页替代（留着倒回去看）",
}

TOPIC = {
    "_wb_011": "3D 火柴人（旧）",
    "_wb_012": "3D 火柴人（旧）", "_wb_018": "3D 火柴人（旧）",
    "_wb_025": "骨架对比", "_wb_027": "深度", "_wb_028": "抠图",
    "_wb_029": "人体（029）", "_wb_032": "3D 人对比",
    "_wb_034": "判图（034）", "_wb_036": "球台四角",
    "_wb_038": "3D 火柴人", "_wb_040": "3D 人对比",
    "_堵塞点图集": "堵塞点图集", "_堵塞点图集_第二轮": "堵塞点图集",
}

RE_KEY = re.compile(
    r"localStorage\.(?:getItem|setItem|removeItem)\(\s*['\"]([^'\"]+)['\"]"
    r"|['\"](pp\d+[A-Za-z0-9_]*|sam\d+[A-Za-z0-9_]*)['\"]")
RE_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)


def skip(path):
    p = os.path.normpath(path)
    rel = os.path.relpath(p, DATA)
    parts = rel.split(os.sep)
    for d in SKIP_DIR:
        if os.sep in d:
            if d in rel:
                return True
        elif d in parts:
            return True
    if parts and parts[0] in SKIP_EXACT_DIR:
        return True
    name = os.path.basename(p)
    if any(name.startswith(s) for s in SKIP_FILE):
        return True
    try:
        if os.path.getsize(p) == 0:
            return True
    except OSError:
        return True
    return False


def top_dir(rel):
    parts = rel.split(os.sep)
    return parts[0] if parts else ""


def read_text(path):
    for enc in ("utf-8", "gbk", "utf-8-sig"):
        try:
            with io.open(path, encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue
    with io.open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def judge_files_in(d):
    out = []
    if not os.path.isdir(d):
        return out
    for n in sorted(os.listdir(d)):
        low = n.lower()
        if (("判断" in n or "批注" in n or "notes" in low or "judge" in low)
                and low.endswith((".json", ".jsonl", ".csv"))):
            out.append(os.path.join(d, n))
    return out


def count_in(path):
    try:
        if path.lower().endswith(".jsonl"):
            with io.open(path, encoding="utf-8") as f:
                return sum(1 for x in f if x.strip())
        if path.lower().endswith(".json"):
            with io.open(path, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                return 0
            return sum(1 for v in d.values() if isinstance(v, dict) and any(
                str(v.get(k) or "").strip() or v.get(k)
                for k in ("sel", "tags", "tag", "note", "text", "choice")))
        if path.lower().endswith(".csv"):
            import csv
            with io.open(path, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                return 0
            keys = [k for k in rows[0] if k and k.lower() in
                    ("choice", "sel", "判断", "judge", "tag", "note", "text", "label")]
            return sum(1 for r in rows if any(str(r.get(k) or "").strip() for k in keys))
    except Exception:
        return -1
    return -1


def last_time(path):
    try:
        if path.lower().endswith(".jsonl"):
            last = ""
            with io.open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        last = line
            if last:
                return str(json.loads(last).get("at") or "")
    except Exception:
        pass
    try:
        return datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime(
            "%Y-%m-%d %H:%M:%S")
    except Exception:
        return ""


def guess_total(text):
    """数页面里条目数组的长度（数不出返回 None）。"""
    for pat in (r"const\s+R\s*=\s*(\[.*?\]);", r"const\s+ROWS\s*=\s*(\[.*?\]);",
                r"const\s+D\s*=\s*(\[.*?\]);", r"var\s+R\s*=\s*(\[.*?\]);"):
        m = re.search(pat, text, re.S)
        if m:
            try:
                return len(json.loads(m.group(1)))
            except Exception:
                pass
    return None


def page_cfg_map():
    """登记表里「页面相对路径 → 配置」。用来精确找到每页自己的存档文件，
    不然同一目录下两页（025 对比 / 挑画面、034 补判 / 待复核）会串条数。"""
    try:
        with io.open(PAGES_JSON, encoding="utf-8") as f:
            return dict((os.path.normcase(os.path.normpath(p["rel"])), p)
                        for p in json.load(f)["pages"])
    except Exception:
        return {}


def scan():
    pmap = page_cfg_map()
    htmls = []
    for root, dirs, files in os.walk(DATA):
        dirs[:] = [d for d in dirs if d not in ("venv", "node_modules",
                                                "site-packages", "__pycache__",
                                                "_wb_041", "frames", "data")]
        for f in files:
            if f.lower().endswith((".html", ".htm")):
                htmls.append(os.path.join(root, f))
    rows = []
    for p in sorted(htmls):
        if skip(p):
            continue
        rel = os.path.relpath(p, DATA)
        t = read_text(p)
        title = ""
        m = RE_TITLE.search(t)
        if m:
            title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", m.group(1))).strip()
        keys = []
        for a, b in RE_KEY.findall(t):
            k = a or b
            if k and k not in keys:
                keys.append(k)
        td = top_dir(rel)
        jfs = judge_files_in(os.path.dirname(p))
        judged = 0
        last = ""
        cp = pmap.get(os.path.normcase(os.path.normpath(rel)))
        own = (os.path.join(DATA, cp["dir"], cp.get("save_name", "判断_自动保存.json"))
               if cp else None)
        if own and os.path.isfile(own):
            judged = count_in(own)
            last = last_time(own)
            jfs = [own] + [x for x in jfs if os.path.normcase(x) != os.path.normcase(own)]
        elif cp is None:
            for jf in jfs:        # 没登记的历史页，退回目录里数
                if jf.lower().endswith(".jsonl"):
                    continue      # 后悔药只加不删，不代表已判条数
                judged = max(judged, count_in(jf))
                lt = last_time(jf)
                if lt > last:
                    last = lt
        total = (cp.get("total") if cp else None)
        if total is None:
            total = guess_total(t)
        rows.append(dict(
            rel=rel, path=p, dir=os.path.dirname(p),
            title=title[:60], task=TASK_OF.get(td, td), topic=TOPIC.get(td, td),
            status=STATUS.get(td, "还在用 / 待确认"),
            ls_keys=keys[:8], autosave=("review35_autosave.js" in t),
            export=("导出" in t or "下载" in t and "csv" in t.lower()),
            judge_files=[os.path.relpath(x, DATA) for x in jfs],
            judged=judged, total=total, last=last,
            size=os.path.getsize(p),
            mtime=time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(p))),
        ))
    return rows


def write_report(rows):
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    with io.open(os.path.join(OUT, "盘点.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(scanned_at=datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"), count=len(rows), pages=rows),
            ensure_ascii=False, indent=1))
    lines = [
        "# 任务-041 第 0 步：核对页盘点",
        "",
        "扫描 `E:\\pingpong_data\\` 下所有给用户看、让用户判的 html（排除测试假页面、"
        "第三方包、通知文档、模板、0 字节文件）。只读文本，不打开任何图片。",
        "共 **%d** 个页面。判断条数用程序数，没有读进对话。" % len(rows),
        "",
        "| 页面 | 来自 | 看什么 | 判断存在哪 | 判了 / 共 | 最后判断时间 | 自动存 | 状态 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        store = ", ".join(r["judge_files"][:2]) or (
            "localStorage: " + ", ".join(r["ls_keys"][:2]) if r["ls_keys"] else "（页面里找不到存档）")
        tot = r["total"] if r["total"] is not None else "?"
        lines.append("| `%s` | %s | %s | %s | %s / %s | %s | %s | %s |" % (
            r["rel"], r["task"], r["title"] or r["topic"], store,
            r["judged"], tot, r["last"] or "—",
            "已接" if r["autosave"] else "**未接**", r["status"]))
    lines += [
        "",
        "## 自动存盘情况（用户 11-09 补充的硬要求）",
        "",
        "有判断控件的页面一律接上 `review35_autosave.js` + 在登记表登记，点一下就存进文件。",
        "下面这些没接的，都是**页面里本来就没有判断控件**（纯展示 / 已被 038 替代），",
        "或者会主动连 8620 平台的旧版页（`standalone`），按 `交接/核对台接入规范.md` 不接：",
        "没有判断可存，也就不存在「手动导出」。旧页一律留着，放在「全部历史」里。",
        "",
    ]
    for r in rows:
        if not r["autosave"]:
            lines.append("- `%s`（键：%s；导出按钮：%s；判断文件：%s）" % (
                r["rel"], ", ".join(r["ls_keys"]) or "没找到",
                "有" if r["export"] else "没看到",
                ", ".join(r["judge_files"]) or "无"))
    with io.open(os.path.join(OUT, "页面清单.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("盘点 %d 个页面 → %s" % (len(rows), os.path.join(OUT, "页面清单.md")))
    for r in rows:
        print("  %-58s 键=%-24s 自动存=%-5s 判=%-4s 共=%-5s 导出=%s" % (
            r["rel"][:58], ",".join(r["ls_keys"][:2])[:24],
            "是" if r["autosave"] else "否", r["judged"],
            r["total"] if r["total"] is not None else "?", "有" if r["export"] else "无"))


def check_pages():
    """硬规矩：以后新出的核对页必须登记进 hub41_pages.json。"""
    rows = scan()
    with io.open(PAGES_JSON, encoding="utf-8") as f:
        cfg = json.load(f)
    registered = set()
    for p in cfg.get("pages", []):
        registered.add(os.path.normcase(os.path.normpath(p["rel"])))
    missing = [r["rel"] for r in rows
               if os.path.normcase(os.path.normpath(r["rel"])) not in registered]
    print("页面 %d 个，已登记 %d 个，未登记 %d 个" %
          (len(rows), len(registered), len(missing)))
    for m in missing:
        print("  [未登记] " + m)
    return 1 if missing else 0


if __name__ == "__main__":
    if "--check-pages" in sys.argv:
        sys.exit(check_pages())
    write_report(scan())
