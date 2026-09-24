#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标注台冒烟测试:一条命令查三类"界面看着正常、其实点不动"的坑。

    python analysis/check_label_ui.py            # 查当前版本
    python analysis/check_label_ui.py --self-test  # 顺带验证"测试本身抓不抓得住"

## 为什么要有它

`webapp/label_ui.html` 被改坏过三次,**三次都是人工发现的**:

1. confirm 字符串跨行没闭合 -> 整个 `<script>` 块语法错误,全页脚本不执行
2. JS 里的 `\\n` 被写成了真换行 -> 同上
3. 函数 `prog` 被嵌套定义在 `renderList` 里,而 `showVideoTag` 在外面调它

第 3 个最阴:链路是 `bumpLabeled -> setLabeled -> showVideoTag -> prog`,
而 `bumpLabeled` 在**接口返回之后**才跑 —— 所以**标注已经存进库了**,
然后才 ReferenceError,界面不刷新。组员以为没存上,重复点。

前两类静态查语法就能抓。**第 3 类只有真的调一次才暴露** ——
所以这里不是扫代码,是把页面脚本在 node 的 vm 里真跑起来、真调一遍。

## 和 webapp/ui_smoke.js 的分工

那个是**浏览器控制台**工具:要真开浏览器、手动粘贴,查的是横向溢出、
触摸目标大小、竖排文字这些**渲染出来才看得见**的问题。
这个不开浏览器、可以在命令行里跑,查的是**脚本能不能跑**。两者互补。

## 不装新包

只用 node 自带的 `vm` 和现有 Python。jsdom / playwright / selenium 都没装,
也不为这个装 —— 假 DOM 用 Proxy 手搭,够覆盖这三类坑。
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UI = os.path.join(ROOT, "webapp", "label_ui.html")
HARNESS = os.path.join(HERE, "label_ui_smoke", "harness.js")

# 页面里 `<script src=...>` 引的本地脚本,要按同样的顺序先跑
# (skel.js 靠 `window.SKEL = {...}` 暴露,页内脚本直接用裸的 SKEL)
EXTERNALS = ["topbar.js", "skel.js"]

# 顶层必须存在的函数。**少一个就说明它被嵌进别的函数里了** —— 第 3 类坑的形态。
REQUIRED = [
    "q", "esc", "prog", "renderList", "fillList", "showVideoTag",
    "bumpLabeled", "setLabeled", "save", "del", "render", "flash",
    "batchStart", "batchStop", "batchApply", "toast", "seek",
]


def script_blocks(html):
    """→ [(起始行号, 代码, src属性)]。

    **不用贪婪正则整体匹配。** 之前那么写过,`<script>[\\s\\S]*</script>`
    会把第一个开标签一直吃到最后一个闭标签,中间所有块并成一块,
    报出来的行号全是错的 —— 照着行号去看,看到的是不相干的代码。
    这里逐个开标签找它自己的闭标签。
    """
    out = []
    for m in re.finditer(r"<script\b([^>]*)>", html, re.I):
        attrs = m.group(1)
        body_start = m.end()
        close = html.find("</script", body_start)
        if close < 0:                      # 没闭合本身就是错,交给调用方报
            close = len(html)
        src = re.search(r"""\bsrc\s*=\s*["']([^"']+)["']""", attrs)
        line = html.count("\n", 0, body_start) + 1
        out.append((line, html[body_start:close], src.group(1) if src else None))
    return out


def node_check(code, start_line, tmpdir, tag):
    """node --check 一个块。→ (通过吗, 报错文本)

    **用空行把代码顶到它在 html 里的行号上**,这样 node 报的行号
    直接就是 html 的行号,不用再做偏移换算(换算写错过一次,差一行)。
    """
    p = os.path.join(tmpdir, "blk_%s.js" % tag)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n" * (start_line - 1))
        f.write(code)
    r = subprocess.run(["node", "--check", p], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode == 0:
        return True, ""
    msg = (r.stderr or r.stdout or "").strip()
    # node 会把临时路径印出来,换成 html 的名字,免得看的人去找那个临时文件
    msg = msg.replace(p, "webapp/label_ui.html")
    return False, msg


def run_harness(ui_path, tmpdir):
    """在 vm 里真跑一遍页面脚本并真调关键函数。→ 结果 dict"""
    with open(ui_path, encoding="utf-8") as f:
        html = f.read()
    blocks = [(ln, code) for ln, code, src in script_blocks(html) if not src]
    if not blocks:
        return {"ok": False, "stage": "取脚本块", "errors": [
            {"where": ui_path, "msg": "页面里没有页内 <script> 块"}], "probes": []}
    # 页内块拼起来(浏览器里它们共享同一个全局),各自顶到自己的行号
    merged, cur = [], 1
    for ln, code in blocks:
        merged.append("\n" * max(0, ln - cur))
        merged.append(code)
        cur = ln + code.count("\n")
    inline = os.path.join(tmpdir, "inline.js")
    with open(inline, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(merged))
    cfg = {
        "inline": inline,
        "externals": [os.path.join(ROOT, "webapp", e) for e in EXTERNALS
                      if os.path.exists(os.path.join(ROOT, "webapp", e))],
        "required": REQUIRED,
        "htmlName": os.path.basename(ui_path),
    }
    cfg_p = os.path.join(tmpdir, "cfg.json")
    with open(cfg_p, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)
    r = subprocess.run(["node", HARNESS, cfg_p], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    raw = (r.stdout or "").strip().splitlines()
    for line in reversed(raw):              # 结果是最后一行 JSON
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return {"ok": False, "stage": "执行器", "probes": [], "errors": [
        {"where": "harness.js",
         "msg": ((r.stderr or "") + "\n" + (r.stdout or "")).strip()[:600]}]}


def check(ui_path, quiet=False):
    """→ (通过吗, 问题列表)"""
    problems = []
    with open(ui_path, encoding="utf-8") as f:
        html = f.read()

    # 第一关:每个页内块单独查语法
    tmpdir = tempfile.mkdtemp(prefix="label_ui_smoke_")
    try:
        blocks = script_blocks(html)
        inline = [(ln, c) for ln, c, src in blocks if not src]
        if not quiet:
            print("== 1/3 语法(%d 个页内 script 块) ==" % len(inline))
        for i, (ln, code) in enumerate(inline):
            ok, msg = node_check(code, ln, tmpdir, str(i))
            if ok:
                if not quiet:
                    print("   块 %d (第 %d 行起)  通过" % (i + 1, ln))
            else:
                problems.append("语法错误(块 %d,第 %d 行起):\n%s" % (i + 1, ln, msg))
                if not quiet:
                    print("   块 %d (第 %d 行起)  **语法错误**" % (i + 1, ln))
        if problems:
            # 语法就过不了的话,后面跑不起来,直接返回 —— 报一堆连带错误
            # 只会盖住真正的原因
            if not quiet:
                print("   语法没过,跳过后面两关(跑不起来,报了也是连带错误)")
            return False, problems

        # 第二、三关:真跑 + 真调
        if not quiet:
            print("== 2/3 作用域(顶层函数是不是真在顶层) ==")
        res = run_harness(ui_path, tmpdir)
        for e in res.get("errors", []):
            problems.append("%s:%s" % (e.get("where", "?"), e.get("msg", "")))
            if not quiet:
                print("   **%s** — %s" % (e.get("where", "?"), e.get("msg", "")[:100]))
        if not res.get("errors") and not quiet:
            print("   %d 个必需的顶层函数都在" % len(REQUIRED))

        if not quiet:
            print("== 3/3 真调一次(第 3 类坑只有这样才暴露) ==")
        for p in res.get("probes", []):
            if p.get("ok"):
                if not quiet:
                    print("   %-24s 通过" % p["name"])
            else:
                problems.append("调用 %s 出错:%s\n    %s"
                                % (p["name"], p.get("msg", ""), p.get("stack", "")))
                if not quiet:
                    print("   %-24s **出错** %s" % (p["name"], p.get("msg", "")[:70]))
        if res.get("unrouted") and not quiet:
            print("   (提示:测试桩没配的接口 %s —— 新接口记得补桩,"
                  "不然这条路径其实没测到)" % "、".join(res["unrouted"][:3]))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return not problems, problems


# ---- 自检:造三个坏版本,验证这个测试确实抓得住 ------------------------------
#
# **抓不住的测试等于没有。** 三个坏版本各对应一类历史事故。

def _break_syntax(html):
    """第 1 类:字符串跨行没闭合。"""
    m = re.search(r"^function esc\(s\)", html, re.M)
    i = m.start()
    return html[:i] + "var 故意坏掉 = '这个字符串没有闭合\n" + html[i:]


def _break_newline(html):
    """第 2 类:JS 字符串里出现真换行。"""
    m = re.search(r"^function prog\(v\)", html, re.M)
    i = m.start()
    return html[:i] + "var 也坏掉 = \"第一行\n第二行\";\n" + html[i:]


def _break_scope(html):
    """第 3 类:把 prog 嵌进 renderList 里面 —— 和当初那次一模一样。"""
    m = re.search(r"^function prog\(v\)\{.*?^\}\n", html, re.M | re.S)
    if not m:
        return None
    body = m.group(0)
    html2 = html[:m.start()] + html[m.end():]
    m2 = re.search(r"^function renderList\(todo, done\)\{\n", html2, re.M)
    if not m2:
        return None
    return html2[:m2.end()] + "  " + body.replace("\n", "\n  ") + "\n" + html2[m2.end():]


def self_test():
    """→ 退出码。三个坏版本必须都被抓住。"""
    with open(UI, encoding="utf-8") as f:
        good = f.read()
    # 第三项要求**必须由"真调用"抓到**,不能只靠顶层函数清单。
    # 清单是弱机制:它只认 REQUIRED 里列着的名字,将来嵌套的是别的函数就漏了。
    # 真调用才是通用的 —— 所以自检时把 prog 从清单里摘掉,逼它走真调用那条路。
    # (实测有效:摘掉之后报的是
    #  「调用 bumpLabeled(真实链路) 出错:prog is not defined
    #    at showVideoTag」—— 正是当初那条链路。)
    cases = [("① 字符串跨行没闭合", _break_syntax, False),
             ("② JS 里出现真换行", _break_newline, False),
             ("③ prog 被嵌进 renderList", _break_scope, True)]
    tmpdir = tempfile.mkdtemp(prefix="label_ui_selftest_")
    bad = 0
    try:
        print("== 自检:造坏版本,看测试抓不抓得住 ==")
        for name, fn, need_probe in cases:
            broken = fn(good)
            if broken is None:
                print("   %-22s **造不出来**(页面结构变了,自检失效,去改 %s)"
                      % (name, os.path.basename(__file__)))
                bad += 1
                continue
            p = os.path.join(tmpdir, "broken.html")
            with open(p, "w", encoding="utf-8", newline="") as f:
                f.write(broken)
            saved = list(REQUIRED)
            if need_probe:
                REQUIRED[:] = [x for x in REQUIRED if x != "prog"]
            try:
                ok, probs = check(p, quiet=True)
            finally:
                REQUIRED[:] = saved
            if ok:
                print("   %-22s **没抓住** —— 这个测试对这类坑是瞎的" % name)
                bad += 1
                continue
            first = probs[0].split("\n")[0][:72]
            if need_probe and not any(x.startswith("调用 ") for x in probs):
                print("   %-22s **只被清单抓到,真调用没抓住** —— 清单换个函数名"
                      "就漏了,这条不算过" % name)
                bad += 1
                continue
            print("   %-22s 抓住了:%s" % (name, first))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    print()
    if bad:
        print("**自检没过:%d 个坏版本没被抓住。** 测试本身不可信,先修测试。" % bad)
        return 1
    print("自检通过:三类坑都抓得住。")
    return 0


def main():
    ap = argparse.ArgumentParser(description="标注台冒烟测试")
    ap.add_argument("--file", default=UI, help="要查的 html(默认标注台)")
    ap.add_argument("--self-test", action="store_true",
                    help="顺带造三个坏版本,验证这个测试确实抓得住")
    a = ap.parse_args()

    if not shutil.which("node"):
        print("找不到 node。这个测试靠 node 自带的 vm 跑页面脚本。")
        return 2
    print("查 %s" % os.path.relpath(a.file, ROOT))
    print()
    ok, problems = check(a.file)
    print()
    print("=" * 66)
    if ok:
        print("通过:语法、作用域、真调用三关都过了。")
    else:
        print("**没过,%d 个问题:**" % len(problems))
        for i, p in enumerate(problems, 1):
            print()
            print("[%d] %s" % (i, p))
    rc = 0 if ok else 1
    if a.self_test:
        print()
        rc = self_test() or rc
    return rc


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
