# -*- coding: utf-8 -*-
"""任务-041：开工前把所有用户判断文件整目录备份；收工 --check 逐个核对。

用法：
  python analysis/hub41_backup.py           开工：备份到 _wb_041\\backup_<时间>\\
  python analysis/hub41_backup.py --check  收工：按 manifest 重算 md5 / 条数

只复制「含有用户判断文件的目录」里的文本类小文件（html/json/jsonl/csv/js/md/txt），
不复制图片、视频、npz、frames 等大媒体。绝不改动源文件，只用 shutil.copy2 读。
"""
from __future__ import unicode_literals

import datetime
import hashlib
import io
import json
import os
import shutil
import sys
from paths import DATA_ROOT

DATA = DATA_ROOT
OUT = os.path.join(DATA, "_wb_041")
MANIFEST = os.path.join(OUT, "backup_manifest.json")

TEXT_EXT = {".html", ".htm", ".json", ".jsonl", ".csv", ".js", ".md", ".txt", ".bak"}
SKIP_PARTS = {"_wb_041", "test_data", "venv", "node_modules", "__pycache__"}
MAX_COPY = 25 * 1024 * 1024


def is_judgment(name):
    """用户判断 / 批注 / 后悔药文件。宁可多备份，不可漏。"""
    low = name.lower()
    if not low.endswith((".json", ".jsonl", ".csv", ".txt")):
        return False
    if "判断" in name or "批注" in name or "notes" in low or "judge" in low:
        return True
    return False


def in_skip(path):
    parts = set(os.path.normpath(path).split(os.sep))
    return bool(parts & SKIP_PARTS)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def count_judged(path):
    """判断条数：json 数有内容的键；jsonl 数行；csv 数有 choice/已判列的行。"""
    try:
        if path.lower().endswith(".jsonl"):
            with io.open(path, encoding="utf-8") as f:
                return sum(1 for x in f if x.strip())
        if path.lower().endswith(".json"):
            with io.open(path, encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                return 0
            return sum(1 for v in d.values()
                       if isinstance(v, dict) and any(
                           str(v.get(k) or "").strip() or v.get(k)
                           for k in ("sel", "tags", "tag", "note", "text", "choice")))
        if path.lower().endswith(".csv"):
            import csv
            with io.open(path, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            keys = ("choice", "sel", "判断", "judge", "tag", "note", "text")
            return sum(1 for r in rows
                       if any(str(r.get(k) or "").strip() for k in keys if k in r))
    except Exception:
        return -1
    return -1


def last_time(path):
    """jsonl 取最后一行的 at；其它取文件修改时间。"""
    try:
        if path.lower().endswith(".jsonl"):
            last = ""
            with io.open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        last = line
            if last:
                d = json.loads(last)
                return str(d.get("at") or "")
    except Exception:
        pass
    try:
        return datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime(
            "%Y-%m-%d %H:%M:%S")
    except Exception:
        return ""


def judgment_files():
    out = []
    for root, dirs, files in os.walk(DATA):
        dirs[:] = [d for d in dirs if d not in SKIP_PARTS]
        if in_skip(root):
            continue
        for f in files:
            if is_judgment(f):
                out.append(os.path.join(root, f))
    return sorted(out)


def backup():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dst_root = os.path.join(OUT, "backup_" + stamp)
    jfs = judgment_files()
    dirs = sorted(set(os.path.dirname(p) for p in jfs))
    entries = []
    for d in dirs:
        rel_dir = os.path.relpath(d, DATA)
        out_dir = os.path.join(dst_root, rel_dir)
        if not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        for name in sorted(os.listdir(d)):
            src = os.path.join(d, name)
            if not os.path.isfile(src):
                continue
            if os.path.splitext(name)[1].lower() not in TEXT_EXT:
                continue
            try:
                if os.path.getsize(src) > MAX_COPY:
                    continue
            except OSError:
                continue
            rel = os.path.relpath(src, DATA)
            shutil.copy2(src, os.path.join(dst_root, rel))
            entries.append(dict(rel=rel, size=os.path.getsize(src), md5=md5(src),
                                judgment=is_judgment(name),
                                count=count_judged(src) if is_judgment(name) else None,
                                last=last_time(src) if is_judgment(name) else None))
    manifest = dict(created=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    backup_dir=dst_root, data_root=DATA,
                    judgment_files=[os.path.relpath(p, DATA) for p in jfs],
                    entries=entries)
    with io.open(MANIFEST, "w", encoding="utf-8") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=1))
    with io.open(os.path.join(dst_root, "manifest.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(manifest, ensure_ascii=False, indent=1))
    print("备份目录：%s" % dst_root)
    print("判断文件 %d 个，连同所在目录的文本文件共复制 %d 个" % (len(jfs), len(entries)))
    for e in entries:
        if e["judgment"]:
            print("  %-64s 条数=%-6s 最后=%s" % (e["rel"], e["count"], e["last"]))
    print("清单：%s" % MANIFEST)
    return 0


def check():
    with io.open(MANIFEST, encoding="utf-8") as f:
        man = json.load(f)
    bad = []
    rows = []
    for e in man["entries"]:
        src = os.path.join(DATA, e["rel"])
        if not os.path.isfile(src):
            bad.append("文件不见了：" + e["rel"])
            continue
        m = md5(src)
        c = count_judged(src) if e["judgment"] else None
        same = (m == e["md5"]) and (c == e["count"] if e["judgment"] else True)
        rows.append((e["rel"], e["md5"], m, e["count"], c, same, e["judgment"]))
        # 只有用户判断文件要求「一个字不变」。页面 html 本来就要插一行共用脚本，
        # 变了是预期内的，单独报出来不算失败。
        if not same and e["judgment"]:
            bad.append("判断文件变了：%s（md5 %s→%s，条数 %s→%s）"
                       % (e["rel"], e["md5"], m, e["count"], c))
    changed_pages = [r[0] for r in rows if not r[6] and not r[5]]
    print("对账：判断文件 %d 个（%d 一致，%d 不一致）；页面文件预期改动 %d 个" %
          (sum(1 for r in rows if r[6]),
           sum(1 for r in rows if r[6] and r[5]),
           len(bad), len(changed_pages)))
    for r in rows:
        if r[4] is not None:
            print("  %s  条数 %s→%s  md5 %s" %
                  ("一致" if r[5] else "变了", r[3], r[4], r[2][:8]))
    if changed_pages:
        print("  页面改动（插了共用脚本，预期内）：%d 个" % len(changed_pages))
    for b in bad:
        print("  [败] " + b)
    out = os.path.join(OUT, "对账结果.json")
    with io.open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(checked_at=datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"), total=len(rows),
            same=sum(1 for r in rows if r[5]), bad=bad,
            rows=[dict(rel=r[0], md5_before=r[1], md5_after=r[2],
                       count_before=r[3], count_after=r[4], same=r[5],
                       judgment=r[6]) for r in rows],
            changed_pages=changed_pages),
            ensure_ascii=False, indent=1))
    print("写出 " + out)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(check() if "--check" in sys.argv else backup())
