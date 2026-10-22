#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""核对设计变量：全站只有纸张皮（宣纸米黄）一套，样式表加没加载上都是同一个外观。

    python analysis/check_tokens.py                  # 核对（默认查 8620 端口的服务）
    python analysis/check_tokens.py --port 8621      # 查另一个端口（测试实例）
    python analysis/check_tokens.py --skip-serving   # 服务没在跑时用（会如实说没查）
    python analysis/check_tokens.py --paper-fallbacks account_ui.html
                                                     # 这一页的回退值一次性改成纸张皮的值（会写文件）

## 查什么

1. **tokens.css 本身**：有 `:root[data-skin="paper"]{}` 变量块，里面只写字面值、没有重复定义；
   文件里别处用到的 `var(--x)` 都在这块里有定义；没有不带 data-skin 的 `:root{}`。
2. **8 个页面**（PAGES，2026-10-21 补上了以前漏掉的标注台 label_ui.html）：
   - `<html data-skin="paper">` 写在 topbar.js 的 `<script>` 之前；
   - 引用了 /ui/tokens.css，并且引用写在页面自己的第一个 `<style>` 之前
     （tokens.css 里的 pp- 组件要被页面自己的同名类规则盖住，靠的就是这个先后）；
   - 每处 `var(--X, 回退值)`：`--X` 纸张皮里有定义，回退值 = 定义值。
   另外扫一遍 webapp/*.html：引了 /topbar.js 或 /ui/tokens.css 却不在 PAGES 里的，算漏核对，报出来。
3. **topbar.js**：每处 `var()` 的回退值 = 纸张皮定义值。
4. **服务**：`--port` 那个端口确实在提供 /ui/tokens.css，而且和本地这份逐字节相同。

## 为什么回退值必须等于定义值

页面里写的是 `var(--text, #2a2419)`。tokens.css 要靠 server.py 的一条路由提供，
而 server 没有热加载 —— 路由写错、服务没重启，样式表就是 404。回退值等于定义值，
最坏情况也只是「变量没生效、外观一模一样」，不会白屏、不会半截变色。
代价是 404 被悄悄吞掉，所以第 4 条要显式查。

## 退役了什么（2026-10-21）

老平台的深色 `:root{}`（58 个变量）和顶栏的深色分支已经没有页面在用，一起删了。
这里原来那套深色基线核对 —— 钉死的基线提交、和 token_map.py 逐字节比、
「还原回字面值后和基线逐字节相同」、`--apply` / `--write-css` 重写深色块 —— 也跟着删了：
它证明的是「抽变量前后深色外观零变化」，深色没了，这件事就没有意义了。
token_map.py、css_inventory.py 搬进了 _已废弃/analysis/。
"""

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEBAPP = os.path.join(ROOT, "webapp")
CSS_OUT = os.path.join(WEBAPP, "ui", "tokens.css")
TOPBAR = os.path.join(WEBAPP, "topbar.js")

# 页面文件 -> 地址。**新加页面要登记在这里**，不登记的话下面的「漏核对」扫描会报出来。
PAGES = [("home_ui.html", "/"), ("upload_ui.html", "/upload"),
         ("account_ui.html", "/account"), ("label_ui.html", "/label"),
         ("growth_ui.html", "/growth"), ("my_video.html", "/myvideo"),
         ("table_ui.html", "/table"), ("admin_ui.html", "/admin")]
PAGE_FILES = [p for p, _ in PAGES]

LINK = '<link rel="stylesheet" href="/ui/tokens.css">'
TOPBAR_TAG = '<script src="/topbar.js">'

RE_SKIN = re.compile(r"""<html\b[^>]*\bdata-skin\s*=\s*["']?paper\b""", re.I)
RE_PAPER_BLOCK = re.compile(r':root\[data-skin="paper"\]\s*\{([^{}]*)\}')
RE_DEF = re.compile(r"(--[a-zA-Z0-9-]+)\s*:\s*([^;]+);")
RE_BARE_ROOT = re.compile(r":root\s*\{")
# 带回退值的 var(--x, 值)。回退值里不能有括号（所以 tokens.css 里半透明写 8 位十六进制）
RE_VAR = re.compile(r"var\((--[a-zA-Z0-9-]+),\s*([^)]+)\)")
# 任意 var(--x…)，只取变量名
RE_VAR_NAME = re.compile(r"var\(\s*(--[a-zA-Z0-9-]+)")


def is_skinned(html):
    return RE_SKIN.search(html) is not None


def strip_comments(css):
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def check_css():
    """核对 tokens.css 本身。返回（纸张皮的变量表，问题列表，一句话说明）。"""
    problems = []
    with open(CSS_OUT, encoding="utf-8") as f:
        text = f.read()
    plain = strip_comments(text)
    if RE_BARE_ROOT.search(plain):
        problems.append("tokens.css：有不带 data-skin 的 :root{} —— 全站只有纸张皮，"
                        "老深色皮 2026-10-21 删了，别再加回来（变量一律写进纸张皮那一块）")
    m = RE_PAPER_BLOCK.search(plain)
    paper = {}
    if not m:
        problems.append('tokens.css：找不到 :root[data-skin="paper"]{} 纸张皮变量块')
        return paper, problems, "没有纸张皮"
    for name, val in RE_DEF.findall(m.group(1)):
        val = val.strip()
        if name in paper:
            problems.append("tokens.css：纸张皮里 %s 定义了两次" % name)
        if "var(" in val:
            problems.append("tokens.css：纸张皮的 %s 写成了 %s —— 请写字面值，"
                            "引用别的变量就没法核对页面回退值" % (name, val))
        paper[name] = val
    # 基础样式和 pp- 组件里用到的变量（不带回退值），必须都有定义
    rest = plain[:m.start()] + plain[m.end():]
    undefined = sorted(set(n for n in RE_VAR_NAME.findall(rest) if n not in paper))
    if undefined:
        problems.append("tokens.css：基础样式 / 组件里用了纸张皮没定义的变量 %s"
                        % "、".join(undefined))
    n_used = len(set(RE_VAR_NAME.findall(rest)))
    return paper, problems, ("纸张皮 %d 个变量，都是字面值；基础样式和组件用到 %d 个，都有定义"
                             % (len(paper), n_used))


def check_fallbacks(text, rel, paper):
    """text 里每处 var(--x, 回退值)：--x 纸张皮里有，回退值等于定义值。返回（几处，问题列表）。"""
    problems = []
    n = 0
    for m in RE_VAR.finditer(text):
        n += 1
        name, fallback = m.group(1), m.group(2).strip()
        want = paper.get(name)
        if want is None:
            problems.append("%s：用了纸张皮没定义的变量 %s" % (rel, name))
        elif want != fallback:
            problems.append("%s:%s 纸张皮定义是 %s，回退值写成了 %s —— "
                            "样式表加载与否会出现两种外观（用 --paper-fallbacks 一次改完）"
                            % (rel, name, want, fallback))
    return n, problems


def verify(path, rel, paper):
    """核对这一页。返回（问题列表，几处变量）。"""
    with open(path, encoding="utf-8") as f:
        now = f.read()
    problems = []
    k = RE_SKIN.search(now)
    if not k:
        problems.append("%s：<html> 上没有 data-skin=\"paper\" —— tokens.css 的变量和基础样式"
                        "都限定在 [data-skin=\"paper\"] 里，这一页一条都碰不到" % rel)
    else:
        t = now.find(TOPBAR_TAG)
        if t >= 0 and k.start() > t:
            problems.append("%s:data-skin 写在了 %s 后面 —— 把 <html data-skin=\"paper\"> "
                            "挪到 <!doctype html> 下一行" % (rel, TOPBAR_TAG))
    i = now.find(LINK)
    if i < 0:
        problems.append("%s：没有引用 /ui/tokens.css（%s）—— 纸张皮变量全在里面" % (rel, LINK))
    else:
        s = now.lower().find("<style")
        if 0 <= s < i:
            problems.append("%s：tokens.css 的引用写在了页面第一个 <style> 后面 —— "
                            "pp- 组件会反过来盖掉页面自己的同名类规则" % rel)
    n, probs = check_fallbacks(now, rel, paper)
    return problems + probs, n


def unlisted_pages():
    """webapp/*.html 里引了顶栏或 tokens.css、却不在 PAGES 里的 → 这些页没被核对。"""
    out = []
    for name in sorted(os.listdir(WEBAPP)):
        if not name.endswith(".html") or name in PAGE_FILES:
            continue
        with open(os.path.join(WEBAPP, name), encoding="utf-8", errors="replace") as f:
            s = f.read()
        if TOPBAR_TAG in s or "/ui/tokens.css" in s:
            out.append(name)
    return out


def paper_fallbacks(path, paper):
    """把这一页每处 var(--x, 回退值) 的回退值改成纸张皮的定义值。返回（改了几处，纸张皮里没有的变量）。

    **别手改** —— 一页几十处，手改必漏，漏掉的那处 tokens.css 一没加载上就露出别的颜色。
    只改回退值，变量名和其他字一个不动；读写都用 newline="" 保住原有行尾。
    """
    with open(path, encoding="utf-8", newline="") as f:
        html = f.read()
    if not is_skinned(html):
        raise SystemExit("%s 的 <html> 上没有 data-skin=\"paper\"，先加上再改回退值。"
                         % os.path.basename(path))
    n = [0]
    missing = []

    def sub(m):
        name, fallback = m.group(1), m.group(2).strip()
        want = paper.get(name)
        if want is None:
            missing.append(name)
            return m.group(0)
        if fallback == want:
            return m.group(0)
        n[0] += 1
        return "var(%s, %s)" % (name, want)
    out = RE_VAR.sub(sub, html)
    if out != html:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(out)
    return n[0], missing


def serving_check(port=8620, want=None):
    """服务到底有没有在提供 /ui/tokens.css?→ (生效了吗, 一句话)。status.py 也用它。

    **这是回退值的代价,必须显式查。**
    每个 `var()` 都带回退值,好处是样式表 404 也不会白屏;坏处是
    **404 被悄悄吞掉** —— 页面看着正常,没人知道样式表压根没加载上,
    改了 tokens.css 全站没变化而且查不出为什么。所以没生效就说没生效,**不许报通过**。

    want：本地 tokens.css 的内容。给了就再比一次服务到的是不是这一份
    （服务读的是它自己目录下的文件，从副本里跑核对、却查真服务的端口，就会对不上）。
    """
    import urllib.error
    import urllib.request
    url = "http://127.0.0.1:%d/ui/tokens.css" % port
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            ct = r.headers.get("content-type", "")
            body = r.read().decode("utf-8", "replace")
            if r.status != 200:
                return False, "HTTP %d" % r.status
            if "css" not in ct:
                return False, "拿到了,但 Content-Type 是 %s,浏览器不会当样式表用" % ct
            # **数声明行,别数 `--` 出现几次。** 注释里也有 `--`,数 `--` 会数错 ——
            # 一个没人会去核对的小数字,错了也不会被发现,但它就是错的。
            m = RE_PAPER_BLOCK.search(strip_comments(body))
            n_paper = len(RE_DEF.findall(m.group(1))) if m else 0
            if want is not None and body != want:
                return False, ("服务到的 tokens.css（%d 字节）和本地这份（%d 字节）不一样 —— "
                               "%d 端口的服务读的是另一个目录？" % (len(body), len(want), port))
            return True, "已生效（%d 字节，纸张皮 %d 个变量%s）" % (
                len(body), n_paper, "，和本地这份逐字节相同" if want is not None else "")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False, ("**路由还没生效** —— server.py 里已经加了这条路由,"
                           "但**服务没重启**(server 没有热加载)。\n"
                           "      现在页面走的是 var() 的回退值,外观不变、不会白屏;"
                           "但改 tokens.css 不会有任何效果。\n"
                           "      重启后这一关才会变绿。")
        return False, "HTTP %d" % e.code
    except Exception as e:
        return None, "连不上 %d 端口(%s)—— 服务没在跑,这一关没查成" % (
            port, type(e).__name__)


def main():
    ap = argparse.ArgumentParser(description="核对设计变量（全站纸张皮）")
    ap.add_argument("--port", type=int, default=8620,
                    help="查哪个端口的服务有没有在提供 tokens.css（默认 8620）")
    ap.add_argument("--skip-serving", action="store_true",
                    help="跳过'样式表有没有被服务到'那一关(服务没在跑时用)")
    ap.add_argument("--paper-fallbacks", metavar="页面.html",
                    help="把这一页的回退值一次性改成纸张皮的值（会写文件），然后照常核对")
    a = ap.parse_args()

    if a.paper_fallbacks:
        name = os.path.basename(a.paper_fallbacks)
        if name not in PAGE_FILES:
            print("%s 不在核对的 %d 页里（%s）" % (name, len(PAGES), "、".join(PAGE_FILES)))
            return 1
        paper, css_probs, _ = check_css()
        if css_probs:
            print("tokens.css 自己有问题，先修它：")
            for b in css_probs:
                print("   " + b)
            return 1
        n, missing = paper_fallbacks(os.path.join(WEBAPP, name), paper)
        print("%s：改了 %d 处回退值" % (name, n))
        if missing:
            print("   这些变量纸张皮里没有，没改：%s" % "、".join(sorted(set(missing))))
        print()

    bad = []
    paper, css_probs, css_note = check_css()
    bad += css_probs
    print("   tokens.css：%s" % ("**%d 个问题**" % len(css_probs) if css_probs else css_note))
    print()

    for name, url in PAGES:
        probs, n_var = verify(os.path.join(WEBAPP, name), name, paper)
        bad += probs
        print("   %-9s %-16s %3d 处变量  %s" % (
            url, name, n_var,
            "**%d 个问题**" % len(probs) if probs
            else "data-skin 在顶栏脚本前、引了 tokens.css、回退值都等于纸张皮定义值"))
    missed = unlisted_pages()
    for name in missed:
        bad.append("%s 引了顶栏 / tokens.css，但不在 check_tokens.py 的 PAGES 里，没核对 —— "
                   "登记进去" % name)
    if missed:
        print("   **没登记、没核对的页面：%s**" % "、".join(missed))

    with open(TOPBAR, encoding="utf-8") as f:
        n_tb, tb_probs = check_fallbacks(f.read(), "topbar.js", paper)
    bad += tb_probs
    print("   %-26s %3d 处变量  %s" % (
        "topbar.js", n_tb,
        "**%d 个问题**" % len(tb_probs) if tb_probs else "回退值都等于纸张皮定义值"))

    # 样式表到底有没有被服务到
    if not a.skip_serving:
        print()
        with open(CSS_OUT, encoding="utf-8") as f:
            local = f.read()
        live, why = serving_check(a.port, want=local)
        print("   样式表（%d 端口）：%s" % (a.port, why))
        if live is None:
            bad.append("样式表这一关没查成：" + why)
        elif not live:
            bad.append("样式表没被服务到：" + why.split("\n")[0])

    print()
    print("=" * 68)
    if bad:
        print("**%d 个问题：**" % len(bad))
        for b in bad[:15]:
            print("   " + b)
        if len(bad) > 15:
            print("   ……还有 %d 个" % (len(bad) - 15))
        return 1
    # **跳过不等于通过。** 加了 --skip-serving 还宣布"样式表被服务到了",
    # 就是拿一句没做过的检查去让人放心 —— 和"空报告比报错更危险"是同一类。
    tail = ("样式表也确实被服务到了（%d 端口）。" % a.port if not a.skip_serving
            else "**样式表那一关跳过了，没查**（去掉 --skip-serving 才查）。")
    print("%d 页 + 顶栏：每处回退值都等于纸张皮定义值，tokens.css 加没加载上都是同一个外观；%s"
          % (len(PAGES), tail))
    print("（这只证明变量没写错；外观对不对还是要靠截图看。）")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
