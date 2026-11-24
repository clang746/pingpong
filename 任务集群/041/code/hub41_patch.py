# -*- coding: utf-8 -*-
"""任务-041：给登记为「自动存盘」的核对页接上共用脚本（只加一行，先备份）。

对 hub41_pages.json 里 autosave=true 的每个页面：
  1. 原 html 备份成 *.html.bak41（已存在就不重复备份，绝不覆盖备份）；
  2. 页面 <head> 最前面插/更新一行
     <script charset="utf-8" src="review35_autosave.js?hub41=<页名>&hub41_key=<键>"></script>
     （027 之类没有 <head> 的，插在 <html ...> 开标签后）；
  3. 把本副本里改过的共用脚本拷到页面同目录，旧副本备份成 *.js.bak41。

参数带在 script 的 src 上，是为了从 file:// 双击打开旧页时也认得出页名和键，
浏览器里过去存的判断还能自动搬进文件；核对台 iframe 也会在 URL 上带同样的参数。

用法：python analysis/hub41_patch.py [--dry]
"""
from __future__ import unicode_literals

import io
import json
import os
import re
import shutil
import sys
from urllib.parse import quote
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = DATA_ROOT
CFG = os.path.join(HERE, "hub41_pages.json")
JS = os.path.join(HERE, "review35_autosave.js")

SCRIPT_RE = re.compile(
    r'<script[^>]*\bsrc\s*=\s*["\'][^"\']*review35_autosave\.js[^"\']*["\'][^>]*>\s*</script>',
    re.I)


def read(p):
    with io.open(p, encoding="utf-8") as f:
        return f.read()


def insert_script(html, tag):
    if re.search(r"<head[^>]*>", html, re.I):
        return re.sub(r"(<head[^>]*>)", r"\1\n" + tag, html, count=1, flags=re.I)
    m = re.search(r"<html[^>]*>", html, re.I)
    if m:
        return html[:m.end()] + "\n" + tag + html[m.end():]
    return tag + "\n" + html


def main():
    dry = "--dry" in sys.argv
    with io.open(CFG, encoding="utf-8") as f:
        pages = json.load(f)["pages"]
    js_text = read(JS)
    changed, skipped = [], []
    for it in pages:
        if not it.get("autosave"):
            skipped.append((it["id"], "没有判断控件/旧版只读，不接"))
            continue
        rel = it["rel"]
        path = os.path.join(DATA, rel)
        if not os.path.isfile(path):
            skipped.append((it["id"], "页面不存在：" + rel))
            continue
        html = read(path)
        q = "hub41=%s&hub41_key=%s" % (it["id"], quote(it.get("key", ""), safe=""))
        tag = ('<script charset="utf-8" src="review35_autosave.js?%s"></script>' % q)
        m = SCRIPT_RE.search(html)
        want = "hub41=%s&hub41_key=%s" % (it["id"], quote(it.get("key", ""), safe=""))
        if m and want in m.group(0):
            new = html
            action = "参数已是最新，跳过"
        elif m:
            # 键改过（例如 028 p1 拆开独立键）也要跟着更新，否则页面读的和存的不是一个键
            new = html[:m.start()] + tag + html[m.end():]
            action = "更新 script 的页名/键参数"
        else:
            new = insert_script(html, tag)
            action = "插一行共用脚本"
        if new != html and not dry:
            bak = path + ".bak41"
            if not os.path.isfile(bak):
                shutil.copy2(path, bak)
            with io.open(path, "w", encoding="utf-8", newline="") as f:
                f.write(new)
        # 共用脚本副本：只拷贝，旧的先备份
        dst_js = os.path.join(os.path.dirname(path), "review35_autosave.js")
        if not dry:
            if os.path.isfile(dst_js) and read(dst_js) != js_text:
                jbak = dst_js + ".bak41"
                if not os.path.isfile(jbak):
                    shutil.copy2(dst_js, jbak)
            with io.open(dst_js, "w", encoding="utf-8", newline="") as f:
                f.write(js_text)
        changed.append((it["id"], action, rel))
    print("接好自动存盘 %d 页，跳过 %d 页%s" %
          (len(changed), len(skipped), "（--dry 只预演）" if dry else ""))
    for c in changed:
        print("  [接] %-10s %-28s %s" % c)
    for s in skipped:
        print("  [跳过] %-10s %s" % s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
