#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""抽设计变量:把页面里的字面值换成 var(--…),**外观零变化**。

    python analysis/check_tokens.py --write-css   # 只生成 webapp/ui/tokens.css
    python analysis/check_tokens.py --apply       # 替换 7 个页面里的字面值
    python analysis/check_tokens.py               # 核对:外观到底变没变
    python analysis/check_tokens.py --paper-fallbacks account_ui.html
                                                  # 换了皮的页面：回退值一次性改成纸张皮的值

## 怎么保证"外观零变化"

没有无头浏览器,截图比对做不了。用**构造上的保证**代替,两条同时成立:

1. **每处 `var(--X, 字面值)` 里,`--X` 的定义值和这个字面值完全相同。**
   所以无论样式表加没加载上,浏览器解析出来都是同一个值。
2. **把所有 `var(--X, 字面值)` 还原回字面值之后,和改动前的文件逐字节相同。**
   原文从 git 取（`git show 基线:webapp/xxx.html`，基线见下面的 BASELINE），
   不另存一份副本 —— 副本会和真实历史脱节，而 git 里的就是上一个已知好的状态。

## 换了纸张皮的页面

`<html data-skin="paper">` 的页面不比基线（换皮本来就要变外观），输出里写「已换皮，不比基线」；
第 1 条照查，比的是 tokens.css 里纸张皮的定义值。另外核对 tokens.css 本身
（深色 :root 一个字没动、纸张皮 58 个变量都重新赋了值）和 topbar.js 纸张分支的回退值。

第 2 条比第 1 条强:它证明**除了插入 var() 之外什么都没动**,
连空格和顺序都没动。一条不等就报,不给"应该没问题"留余地。

## 为什么每个 var() 都带回退值

`var(--text, #eee)` 里的 `#eee` 是回退。带上它的原因是**部署顺序**:
tokens.css 要靠 server.py 的一条路由提供,而 server 没有热加载 ——
路由加了没重启、或者路由写错,样式表就是 404。那时候如果 var() 没有回退,
7 个页面会**同时失去全部配色**。带了回退,最坏情况也只是"变量没生效、
外观和原来一模一样"。

## 近似值这轮不合并

`#2c2c2c` 和 `#2b2b2b` 差 1 个色阶,几乎肯定是同一个意思 —— 但合并就是改外观,
这轮不做。它们各占一个变量名,名字上能看出同族(见 token_map.py 的说明)。
"""

import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEBAPP = os.path.join(ROOT, "webapp")
CSS_OUT = os.path.join(WEBAPP, "ui", "tokens.css")

sys.path.insert(0, os.path.join(HERE, "label_ui_smoke"))
import token_map as TM                                  # noqa: E402

PAGES = ["home_ui.html", "upload_ui.html", "account_ui.html",
         "admin_ui.html", "my_video.html", "growth_ui.html",
         "table_ui.html"]

RE_STYLE = re.compile(r"(<style\b[^>]*>)(.*?)(</style>)", re.I | re.S)
RE_COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)")
# 只在"属性: 值"里替换。选择器里的 #id 长得像颜色,绝不能碰。
RE_DECL = re.compile(r"([-a-zA-Z]+)(\s*:\s*)([^;{}]+)")

# 这些属性的值整体换成变量(不是找颜色)
WHOLE_VALUE = {"border-radius": ["--radius-s", "--radius-m",
                                 "--radius-l", "--radius-pill"],
               "font-size": ["--fs-xs", "--fs-s", "--fs-m", "--fs-l"]}

LINK = '<link rel="stylesheet" href="/ui/tokens.css">'


# **基线必须钉死在"抽变量之前的最后一个提交",不能用 HEAD。**
#
# 第一版用的是 `git show HEAD:`。提交**前**跑,HEAD 还是替换前的版本,所以是绿的;
# 一旦提交,HEAD 就变成这一轮自己的产出(已经带着 tokens.css 那行 link),
# 还原时去掉了 link,反而和 HEAD 对不上 —— **主干上永远是红的**。
#
# 后果比"数错字号种数"那次更坏:一个长期红着的检查,下一个人要么学会无视红色
# (以后真出问题也会被无视),要么以为是自己改坏了跑去回退。
#
# cc289a5 = 「界面冒烟测试扩到全部 8 页」，是 686afd4（抽变量）的父提交，
# 也就是**7 个页面最后一次还全是字面值**的状态。
#
# 2026-10-20 从 f3d3fc2 换成 cc289a5。**这不是「把基线挪到新提交」**，是同一个状态换了名字：
#   - 仓库历史被改写过，原来写的 f3d3fc2（和注释里的 b4e22fe）在仓库里已经不存在
#     （git cat-file -t f3d3fc2 报 Not a valid object name），7 页全报「取不到基线」、退出码 1。
#   - 改写后的历史里，抽变量那个提交叫 686afd4，它的父提交
#     （git log -1 --format=%P 686afd4）就是 cc289a5，提交说明和原来的 f3d3fc2 一样。
#   - 核对过：主会话用 cc289a5 逐页还原，7 页逐字节相同；换皮阶段 1 改完这个常量又跑了一遍，
#     7 页还是逐字节相同。内容没变，所以这条检查证明的东西也没变。
# 以后再动这些页面,基线**不要跟着往前挪** —— 这条检查的意义就是
# "和引入变量之前比,外观一模一样";挪了基线就什么都证明不了了。
# 换皮的页面不靠挪基线过关，靠下面的 is_skinned()：已换皮的页面不比基线，并且如实报出来。
BASELINE = "cc289a5"

# ---- 已换皮的页面 ----
#
# <html> 上带 data-skin="paper" 的页面已经换成纸张皮。换皮本来就要改外观，
# 「还原后和基线逐字节相同」那一关对它没有意义，**跳过，并在输出里如实写「已换皮，不比基线」**，
# 不算通过也不算失败。
# 「回退值等于定义值」那一关照查，只是比的是**纸张皮的定义值**
# （tokens.css 里 :root[data-skin="paper"]{} 那一块）：页面上实际生效的是纸张皮，
# 回退值也得是纸张皮的值，样式表加没加载上才是同一个外观。
RE_SKIN = re.compile(r"""<html\b[^>]*\bdata-skin\s*=\s*["']?paper\b""", re.I)
TOPBAR = os.path.join(WEBAPP, "topbar.js")
TOPBAR_TAG = '<script src="/topbar.js">'


def is_skinned(html):
    return RE_SKIN.search(html) is not None


def git_show(relpath, rev=BASELINE):
    """→ 这个文件在基线提交里的内容。取不到返回 None。"""
    r = subprocess.run(["git", "show", "%s:%s" % (rev, relpath.replace("\\", "/"))],
                       cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        return None
    return r.stdout.decode("utf-8")


def write_css():
    """重新生成 tokens.css 开头的深色 :root{}。

    **它后面的东西（纸张皮那一整段）原样保留。** 第一版是整个文件重写，
    tokens.css 里加了纸张皮之后，随手跑一次 --write-css 就会把纸张皮整段抹掉，
    换了皮的页面当场退回各自的回退值。
    """
    os.makedirs(os.path.dirname(CSS_OUT), exist_ok=True)
    head = dark_css_text()
    tail = ""
    if os.path.exists(CSS_OUT):
        with open(CSS_OUT, encoding="utf-8") as f:
            old = f.read()
        i = old.find(":root{")
        j = old.find("\n}\n", i) if i >= 0 else -1
        if j >= 0:
            tail = old[j + 3:]
    with open(CSS_OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + tail)
    return CSS_OUT


def dark_css_text():
    """→ tokens.css 开头那段（说明 + 深色 :root{}），完全由 token_map.py 生成。"""
    lines = [
        "/* 设计变量。**这一版的值全部等于各页面原来在用的值** —— 抽变量这一步",
        " * 不改任何外观,只是把散在 7 个页面里的字面值集中到一处。",
        " *",
        " * 怎么来的:`python analysis/css_inventory.py` 盘点出每个值用在什么属性上,",
        " * 按实际用法命名(`#eee` 全站 14 次都在 color,所以叫 --text;",
        " * `#2a2a2a` 12 次里 9 次在 border,所以叫 --border)。",
        " *",
        " * 名字里带序号的(--surface-2 / --muted-3 ……)是**同一族里差几个色阶的近似值**。",
        " * 它们几乎肯定该合并,但合并就是改外观,所以这轮原样保留,换装时一起定。",
        " *",
        " * 页面里写的是 `var(--text, #eee)` —— 带回退值。tokens.css 万一没加载上",
        " * (路由没加、服务没重启),外观也和原来一模一样。",
        " *",
        " * 改这里的值 = 改全站外观。改完跑:python analysis/check_tokens.py",
        " */",
        ":root{",
    ]
    for name, val, why in TM.TOKENS:
        lines.append("  %-16s %-10s /* %s */" % (name + ":", val + ";", why))
    lines.append("}")
    return "\n".join(lines) + "\n"


RE_PAPER_BLOCK = re.compile(r':root\[data-skin="paper"\]\s*\{([^{}]*)\}')
RE_DEF = re.compile(r"(--[a-zA-Z0-9-]+)\s*:\s*([^;]+);")


def check_css():
    """核对 tokens.css 本身。返回（纸张皮的变量表，问题列表，一句话说明）。

    1. 深色 :root{} 必须和 token_map.py 生成的逐字节相同 —— 没换皮的页面全靠它，
       外观零变化的前提。纸张皮只能往后加，不能动它。
    2. 纸张皮必须给 58 个变量全部重新赋值 —— 漏一个，换皮页面上就漏出一个深色值。
    3. 纸张皮里只写字面值 —— 写成 var() 引用，页面回退值就没法逐字比了。
    """
    problems = []
    with open(CSS_OUT, encoding="utf-8") as f:
        text = f.read()
    if not text.startswith(dark_css_text()):
        problems.append("tokens.css：开头的深色 :root{} 和 token_map.py 生成的不一样 —— "
                        "没换皮的页面靠它，必须一个字都不动")
    plain = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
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
    missing = [n for n in TM.VALUE_OF if n not in paper]
    if missing:
        problems.append("tokens.css：纸张皮没有重新赋值 %s —— 换皮页面上会漏出深色值"
                        % "、".join(missing))
    extra = len([n for n in paper if n not in TM.VALUE_OF])
    return paper, problems, ("深色 :root 和 token_map.py 逐字节相同；纸张皮给 %d/%d 个变量重新赋值，"
                             "另有 %d 个纸张皮专用变量" % (len(TM.VALUE_OF) - len(missing),
                                                      len(TM.VALUE_OF), extra))


def check_topbar(paper):
    """topbar.js 里的 var() 只出现在纸张分支，回退值必须等于纸张皮的定义值。返回（几处，问题列表）。

    深色那一支全是写死的字面值，不用变量 —— 它不在 7 页的基线核对里，
    外观零变化靠的是「非纸张分支的代码一个字没动」。
    """
    with open(TOPBAR, encoding="utf-8") as f:
        s = f.read()
    problems = []
    n = 0
    for m in RE_VAR.finditer(s):
        n += 1
        name, fallback = m.group(1), m.group(2).strip()
        want = paper.get(name)
        if want is None:
            problems.append("topbar.js：用了纸张皮没定义的变量 %s" % name)
        elif want != fallback:
            problems.append("topbar.js:%s 纸张皮定义是 %s，回退值写成了 %s" % (name, want, fallback))
    return n, problems


def tokenize_value(prop, value):
    """把一个声明的值里的字面量换成 var(…)。→ 新值"""
    prop = prop.lower()
    v = value
    # 整值替换(圆角、字号):只认完全相等,不做单位换算
    if prop in WHOLE_VALUE:
        key = v.strip()
        name = TM.BY_VALUE.get(key)
        if name and name in WHOLE_VALUE[prop]:
            return v.replace(key, "var(%s, %s)" % (name, key))
    # 颜色:任何属性里都可能出现
    def sub(m):
        lit = m.group(0)
        name = TM.BY_VALUE.get(lit)
        return "var(%s, %s)" % (name, lit) if name else lit
    return RE_COLOR.sub(sub, v)


def tokenize_css(css):
    """→ (新 css, 替换了几处)"""
    n = [0]

    def do_decl(m):
        prop, sep, val = m.group(1), m.group(2), m.group(3)
        if "var(" in val:
            return m.group(0)          # 已经换过了,别套娃
        new = tokenize_value(prop, val)
        if new != val:
            n[0] += new.count("var(")
        return prop + sep + new
    return RE_DECL.sub(do_decl, css), n[0]


def apply_to(path):
    """→ 替换了几处"""
    with open(path, encoding="utf-8") as f:
        html = f.read()
    total = [0]

    def do_style(m):
        css, k = tokenize_css(m.group(2))
        total[0] += k
        return m.group(1) + css + m.group(3)
    out = RE_STYLE.sub(do_style, html)
    # 加样式表引用。放在第一个 <style> 前面 —— 变量要先定义,页内样式才用得上
    if LINK not in out:
        i = out.lower().find("<style")
        if i >= 0:
            out = out[:i] + LINK + "\n" + out[i:]
    if out != html:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(out)
    return total[0]


RE_VAR = re.compile(r"var\((--[a-zA-Z0-9-]+),\s*([^)]+)\)")


def verify(path, rel, paper=None):
    """核对这一页。返回（问题列表，换皮了没有）。

    paper：纸张皮的变量表（变量名 → 值）。页面换了皮，回退值就拿它比。
    """
    problems = []
    with open(path, encoding="utf-8") as f:
        now = f.read()
    skinned = is_skinned(now)

    # 关卡一:每处 var 的回退值,必须等于变量的定义值
    # （没换皮的页面比深色 :root，换了皮的比纸张皮 —— 都是「页面上实际生效的那个值」）
    want_of = (paper or {}) if skinned else TM.VALUE_OF
    for m in RE_VAR.finditer(now):
        name, fallback = m.group(1), m.group(2).strip()
        want = want_of.get(name)
        if want is None:
            if skinned and name in TM.VALUE_OF:
                problems.append("%s：已换皮，但纸张皮没定义 %s" % (rel, name))
            elif not skinned and paper and name in paper:
                problems.append("%s:%s 是纸张皮专用变量，没换皮的页面用不上它"
                                "（深色皮里没有，只会走回退值）" % (rel, name))
            else:
                problems.append("%s：用了没定义的变量 %s" % (rel, name))
        elif want != fallback:
            problems.append(
                "%s:%s %s定义是 %s，但这里的回退值写成了 %s —— "
                "样式表加载与否会出现两种外观"
                % (rel, name, "纸张皮" if skinned else "", want, fallback))

    if skinned:
        # 关卡二对换皮页面不适用（换皮本来就会变），跳过 —— main() 里如实报「不比基线」。
        # 但两件事照查：样式表引用还在；data-skin 写在顶栏脚本前面（顶栏是边解析边执行的，
        # 写在后面它就读不到，顶栏会是深色的）。
        if LINK not in now:
            problems.append("%s：已换皮，但没有引用 /ui/tokens.css —— 纸张皮变量全在里面" % rel)
        k, t = RE_SKIN.search(now).start(), now.find(TOPBAR_TAG)
        if t >= 0 and k > t:
            problems.append("%s:data-skin 写在了 %s 后面，顶栏读不到，会是深色的 —— "
                            "把 <html data-skin=\"paper\"> 挪到 <!doctype html> 下一行"
                            % (rel, TOPBAR_TAG))
        return problems, True

    # 关卡二:还原回字面值后,必须和**基线提交**里的原文逐字节相同
    before = git_show("webapp/" + rel)
    if before is None:
        # **取不到基线要当失败,不能当通过。** 悄悄跳过等于这条检查没跑,
        # 而报告还是绿的 —— 那比没有检查更糟。
        problems.append(
            "%s:取不到基线 %s 里的这个文件,**这一页没核对成**。\n"
            "      (仓库是浅克隆、或者基线提交被改写了?"
            "别把基线挪到新提交 —— 挪了就什么都证明不了。)" % (rel, BASELINE))
        return problems, False
    restored = RE_VAR.sub(lambda m: m.group(2).strip(), now).replace(LINK + "\n", "")
    if restored != before:
        # 指出第一处不同,方便查
        i = 0
        while i < min(len(restored), len(before)) and restored[i] == before[i]:
            i += 1
        ln = before.count("\n", 0, i) + 1
        problems.append(
            "%s:**还原后和原文不一样**(第 %d 行附近)。\n"
            "      原文:%r\n"
            "      还原:%r\n"
            "      说明除了插 var() 之外还动了别的东西。"
            % (rel, ln, before[i:i + 60], restored[i:i + 60]))
    return problems, False


def paper_fallbacks(path, paper):
    """换了皮的页面：把每处 var(--x, 回退值) 的回退值改成纸张皮的定义值。返回（改了几处，纸张皮里没有的变量）。

    页面一换皮，原来的深色回退值就全都和纸张皮对不上（关卡一会一条条报出来）。
    **别手改** —— 一页几十处，手改必漏，漏掉的那处 tokens.css 一没加载上就露出深色。
    只改回退值，变量名和其他字一个不动；读写都用 newline="" 保住原有行尾。
    """
    with open(path, encoding="utf-8", newline="") as f:
        html = f.read()
    if not is_skinned(html):
        raise SystemExit("%s 还没换皮（<html> 上没有 data-skin=\"paper\"），不改。"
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


def serving_check(port=8620):
    """正式服务到底有没有在提供 /ui/tokens.css?→ (生效了吗, 一句话)

    **这是回退值的代价,必须显式查。**
    每个 `var()` 都带回退值,好处是样式表 404 也不会白屏;坏处是
    **404 被悄悄吞掉** —— 页面看着正常,没人知道样式表压根没加载上。
    平时无害,**换装那天就是"改了 tokens.css 全站没变化"而且查不出为什么**。

    所以这一关如实报:没生效就说没生效,**不许报通过**。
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
            # **数声明行,别数 `--` 出现几次。** 第一版用 `body.count("--") // 2`,
            # 而注释里也有 `--`,结果 58 个变量报成"约 37 个" ——
            # 一个没人会去核对的小数字,错了也不会被发现,但它就是错的。
            # 加了纸张皮之后整份文件里的声明行是两套加起来的，所以分开数：
            # 深色 :root{} 里几个、纸张皮里几个。
            i = body.find(":root{")
            j = body.find("\n}\n", i) if i >= 0 else -1
            dark = body[i:j] if j >= 0 else ""
            n = sum(1 for ln in dark.split("\n") if ln.strip().startswith("--"))
            m = RE_PAPER_BLOCK.search(re.sub(r"/\*.*?\*/", "", body, flags=re.S))
            n_paper = len(RE_DEF.findall(m.group(1))) if m else 0
            return True, "已生效（%d 字节，深色 %d 个变量，纸张皮 %d 个）" % (len(body), n, n_paper)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False, ("**路由还没生效** —— server.py 里已经加了这条路由,"
                           "但**服务没重启**(server 没有热加载)。\n"
                           "      现在页面走的是 var() 的回退值,外观和原来一样、"
                           "不会白屏;但改 tokens.css 不会有任何效果。\n"
                           "      重启后这一关才会变绿。")
        return False, "HTTP %d" % e.code
    except Exception as e:
        return None, "连不上 %d 端口(%s)—— 服务没在跑,这一关没查成" % (
            port, type(e).__name__)


def main():
    ap = argparse.ArgumentParser(description="抽设计变量,外观零变化")
    ap.add_argument("--write-css", action="store_true", help="只生成 tokens.css")
    ap.add_argument("--apply", action="store_true", help="替换页面里的字面值")
    ap.add_argument("--port", type=int, default=8620,
                    help="查哪个端口的服务有没有在提供 tokens.css")
    ap.add_argument("--skip-serving", action="store_true",
                    help="跳过'样式表有没有被服务到'那一关(服务没在跑时用)")
    ap.add_argument("--paper-fallbacks", metavar="页面.html",
                    help="换了皮的页面：把回退值一次性改成纸张皮的值（会写文件），然后照常核对")
    a = ap.parse_args()

    if a.paper_fallbacks:
        name = os.path.basename(a.paper_fallbacks)
        if name not in PAGES:
            print("%s 不在核对的 7 页里（%s）" % (name, "、".join(PAGES)))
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

    if a.write_css or a.apply:
        p = write_css()
        print("写出 %s(%d 个变量)" % (os.path.relpath(p, ROOT), len(TM.TOKENS)))
    if a.apply:
        print()
        for name in PAGES:
            p = os.path.join(WEBAPP, name)
            with open(p, encoding="utf-8") as f:
                if is_skinned(f.read()):
                    # --apply 只认深色字面值、写出深色回退值；在换皮页面上跑，
                    # 会把剩下的深色字面值换成 var(--x, 深色值)，回退值和纸张皮对不上
                    print("   %-18s 已换皮，跳过" % name)
                    continue
            n = apply_to(p)
            print("   %-18s 换了 %3d 处" % (name, n))
        print()
        print("换完了。现在核对外观有没有变:")
        print()

    if not a.write_css or a.apply:
        bad = []
        paper, css_probs, css_note = check_css()
        n_plain = n_skin = 0
        for name in PAGES:
            probs, skinned = verify(os.path.join(WEBAPP, name), name, paper)
            n_var = len(RE_VAR.findall(
                open(os.path.join(WEBAPP, name), encoding="utf-8").read()))
            if skinned:
                n_skin += 1
            else:
                n_plain += 1
            if probs:
                bad += probs
                print("   %-18s %3d 处变量  %s**%d 个问题**"
                      % (name, n_var, "已换皮，不比基线；" if skinned else "", len(probs)))
            elif skinned:
                print("   %-18s %3d 处变量  已换皮，不比基线（回退值都等于纸张皮定义值）"
                      % (name, n_var))
            else:
                print("   %-18s %3d 处变量  还原后和原文逐字节相同" % (name, n_var))
        print()
        print("   基线：%s（抽变量之前的最后一个提交）" % BASELINE)

        # tokens.css 本身：深色那块一个字没动、纸张皮 58 个都赋了值
        bad += css_probs
        print("   tokens.css：%s" % ("**%d 个问题**" % len(css_probs) if css_probs else css_note))
        # 顶栏的纸张分支
        n_tb, tb_probs = check_topbar(paper)
        bad += tb_probs
        if tb_probs:
            print("   topbar.js：纸张分支 %d 处变量，**%d 个问题**" % (n_tb, len(tb_probs)))
        else:
            print("   topbar.js：纸张分支 %d 处变量，回退值都等于纸张皮定义值"
                  "（深色分支不用变量，不在这里核对）" % n_tb)

        # 第二关:样式表到底有没有被服务到
        if not a.skip_serving:
            print()
            live, why = serving_check(a.port)
            if live:
                print("   样式表（%d 端口）：%s" % (a.port, why))
            elif live is None:
                print("   样式表（%d 端口）：%s" % (a.port, why))
                bad.append("样式表这一关没查成：" + why)
            else:
                print("   样式表（%d 端口）：%s" % (a.port, why))
                bad.append("样式表没被服务到：" + why.split("\n")[0])

        print()
        print("=" * 68)
        if bad:
            print("**%d 个问题：**" % len(bad))
            for b in bad[:10]:
                print("   " + b)
            return 1
        # **跳过不等于通过。** 加了 --skip-serving 还宣布"样式表被服务到了",
        # 就是拿一句没做过的检查去让人放心 —— 和"空报告比报错更危险"是同一类。
        tail = ("样式表也确实被服务到了。" if not a.skip_serving
                else "**样式表那一关跳过了，没查**（去掉 --skip-serving 才查）。")
        if n_skin == 0:
            print("外观零变化：每处回退值都等于变量定义值，还原后和基线逐字节相同；" + tail)
        else:
            # **换皮的页面没比基线，不能说成「外观零变化」。** 如实分开报。
            print("没换皮的 %d 页外观零变化：每处回退值都等于变量定义值，还原后和基线逐字节相同。"
                  % n_plain)
            print("已换皮的 %d 页**没比基线**（换皮本来就会变），只核对了回退值都等于纸张皮定义值；"
                  "外观要靠截图看。" % n_skin)
            print(tail)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
