#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""界面冒烟测试:一条命令查全部 8 个页面能不能用。

    python analysis/check_ui.py                  # 查全部
    python analysis/check_ui.py --page 标注台     # 只查一页
    python analysis/check_ui.py --self-test      # 顺带验证测试本身抓得住

## 为什么要有它

`webapp/label_ui.html` 被改坏过三次,**三次都是人工发现的**,而且三次都是
**界面看着正常、其实什么都点不动**:

1. confirm 字符串跨行没闭合 -> 整个 `<script>` 块语法错误,全页脚本不执行
2. JS 里的 `\\n` 被写成了真换行 -> 同上
3. 函数 `prog` 被嵌套定义在 `renderList` 里,而 `showVideoTag` 在外面调它

第 3 个最阴:链路是 `bumpLabeled -> setLabeled -> showVideoTag -> prog`,
而 `bumpLabeled` 在**接口返回之后**才跑 —— 所以**标注已经存进库了**,
然后才 ReferenceError,界面不刷新。组员以为没存上,重复点。

前两类静态查语法就能抓。**第 3 类只有真的调一次才暴露** ——
所以这里不是扫代码,是把每个页面的脚本在 node 的 vm 里真跑起来、真调一遍。

## 三关

    1 语法     每个页内 script 块单独 node --check(行号直接对到 html)
    2 作用域   页面脚本真跑一遍,该在顶层的函数必须真在顶层
    3 真调用   按页调它自己的关键入口(写库的路径优先)

另外每次开跑前先做一次**桩过期检查**:比对夹具的字段和 server.py 里
`return {...}` 的字段,对不上直接报,**不在旧形状上假装通过**。

## 和 webapp/ui_smoke.js 的分工

那个是**浏览器控制台**工具:要真开浏览器、手动粘贴,查横向溢出、触摸目标
大小、竖排文字这些**渲染出来才看得见**的问题。
这个不开浏览器、命令行能跑,查**脚本能不能跑**。两者互补,都要。

## 不装新包

只用 node 自带的 `vm` 和现有 Python。jsdom / playwright / selenium 都没装,
也不为这个装 —— 假 DOM 用 Proxy 手搭,够覆盖这几类坑。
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
SMOKE = os.path.join(HERE, "label_ui_smoke")
HARNESS = os.path.join(SMOKE, "harness.js")
FIXTURES = os.path.join(SMOKE, "fixtures.json")
WEBAPP = os.path.join(ROOT, "webapp")
SERVER_PY = os.path.join(ROOT, "backend", "server.py")

sys.path.insert(0, SMOKE)
import pages as P                                    # noqa: E402


# ---- 取 script 块 -----------------------------------------------------------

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
        if close < 0:
            close = len(html)
        src = re.search(r"""\bsrc\s*=\s*["']([^"']+)["']""", attrs)
        line = html.count("\n", 0, body_start) + 1
        out.append((line, html[body_start:close], src.group(1) if src else None))
    return out


def node_check(code, start_line, tmpdir, tag, shown_name):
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
    msg = (r.stderr or r.stdout or "").strip().replace(p, shown_name)
    return False, msg


# ---- 桩过期检查 -------------------------------------------------------------
#
# 夹具是从真服务抓的,但抓完之后 server.py 还会改(此刻就有别的会话在改)。
# **桩一旦过期,测试就在旧形状上假过** —— 那比没有测试更糟:它会让人放心。
#
# 这里静态读 server.py 里每个接口的 `return {...}`,把顶层键名和夹具比。
# 局限说清楚:字典推导、条件加字段、返回列表的接口静态看不全,
# 所以只报"服务端有、夹具没有"这种**确定的**漂移,不做双向严格比对。

def server_return_keys():
    """→ {接口路径: set(顶层键名)}。看不懂的接口不进这个表。"""
    try:
        with open(SERVER_PY, encoding="utf-8") as f:
            src = f.read()
    except OSError:
        return {}
    out = {}
    for m in re.finditer(r'@app\.(get|post)\("(/api/[^"]+)"', src):
        # **按 方法+路径 分开存。** 同一个路径 GET 和 POST 返回完全不同
        # (/api/persons/{vid}:GET 回 {has, reason},POST 回 {ok, chosen,
        # me_excluded})。混在一起会把 POST 的字段算到 GET 的夹具头上,
        # 报一个根本不存在的"桩过期" —— 第一版就是这么假报的。
        path = (m.group(1).upper(), m.group(2))
        seg = src[m.end(): m.end() + 6000]
        nxt = re.search(r'\n@app\.', seg)
        if nxt:
            seg = seg[:nxt.start()]
        keys = set()
        for rm in re.finditer(r'return \{', seg):
            # 只取这个 return 字典的**顶层**键:按括号深度数
            i, depth, buf = rm.end(), 1, []
            while i < len(seg) and depth:
                ch = seg[i]
                if ch in "{[(":
                    depth += 1
                elif ch in "}])":
                    depth -= 1
                    if depth == 0:
                        break
                elif depth == 1:
                    buf.append(ch)
                i += 1
            for km in re.finditer(r'"([A-Za-z_][\w]*)"\s*:', "".join(buf)):
                keys.add(km.group(1))
        if keys:
            out[path] = keys
    return out


def fixture_drift():
    """→ [问题文本]。夹具和 server.py 对不上就报。"""
    if not os.path.exists(FIXTURES):
        return ["还没有夹具。先跑:python analysis/label_ui_smoke/capture_fixtures.py"]
    with open(FIXTURES, encoding="utf-8") as f:
        fx = json.load(f)
    srv = server_return_keys()
    problems = []
    for r in fx.get("routes", []):
        ep, body = r.get("endpoint", ""), r.get("body")
        want = srv.get((r.get("method", "GET").upper(), ep))
        if not want or not isinstance(body, dict):
            continue           # 返回列表的、或静态读不出来的,不硬判
        missing = want - set(body.keys())
        # `error` / `message` 之类是失败分支才有的,不算漂移
        missing -= {"error", "message", "reason", "why", "detail"}
        if missing:
            problems.append(
                "夹具过期:%s %s 的返回里 server.py 现在有 %s,夹具没有。\n"
                "    重抓:python analysis/label_ui_smoke/capture_fixtures.py"
                % (r.get("method", "GET"), ep, "、".join(sorted(missing))))
    return problems


# ---- 跑一个页面 -------------------------------------------------------------

def _fixture_vid():
    try:
        with open(FIXTURES, encoding="utf-8") as f:
            return str(json.load(f).get("用的视频id") or "1")
    except Exception:
        return "1"


def run_page(spec, html_path, tmpdir):
    """→ 执行器返回的 dict"""
    with open(html_path, encoding="utf-8") as f:
        html = f.read()
    blocks = [(ln, code) for ln, code, src in script_blocks(html) if not src]
    if not blocks:
        return {"ok": True, "stage": "没有页内脚本", "probes": [], "errors": []}
    merged, cur = [], 1
    for ln, code in blocks:
        merged.append("\n" * max(0, ln - cur))
        merged.append(code)
        cur = ln + code.count("\n")
    inline = os.path.join(tmpdir, "inline_%s.js" % spec["file"].replace(".", "_"))
    with open(inline, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(merged))
    exts = [os.path.join(WEBAPP, e)
            for e in (P.COMMON_EXTERNALS + spec.get("externals", []))]
    cfg = {
        "pageName": os.path.basename(html_path),
        "inline": inline,
        "externals": [e for e in exts if os.path.exists(e)],
        "required": spec.get("required", []),
        "seed": spec.get("seed", ""),
        "probes": spec.get("probes", []),
        "fixturesFile": FIXTURES if os.path.exists(FIXTURES) else "",
        # 夹具是在哪段视频上抓的,seed 要用同一个 id —— 用别的 id 会让
        # 「name === q('vid').value」这类判断不成立,链路就走不到出事故那步
        "smokeVid": _fixture_vid(),
    }
    cfg_p = os.path.join(tmpdir, "cfg_%s.json" % spec["file"].replace(".", "_"))
    with open(cfg_p, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False)
    r = subprocess.run(["node", HARNESS, cfg_p], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    for line in reversed((r.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                pass
    return {"ok": False, "stage": "执行器", "probes": [], "errors": [
        {"where": "harness.js",
         "msg": ((r.stderr or "") + "\n" + (r.stdout or "")).strip()[:600]}]}


def check_one(spec, html_path=None, quiet=False):
    """查一个页面。→ (通过吗, [问题])"""
    html_path = html_path or os.path.join(WEBAPP, spec["file"])
    try:
        shown = os.path.relpath(html_path, ROOT)
    except ValueError:
        # 自检时坏版本写在临时目录,可能在别的盘符上(项目在 E:,临时在 C:),
        # relpath 跨盘符直接抛 ValueError
        shown = os.path.basename(html_path)
    problems = []
    with open(html_path, encoding="utf-8") as f:
        html = f.read()
    tmpdir = tempfile.mkdtemp(prefix="ui_smoke_")
    try:
        inline = [(ln, c) for ln, c, src in script_blocks(html) if not src]
        for i, (ln, code) in enumerate(inline):
            ok, msg = node_check(code, ln, tmpdir, "%s_%d" % (spec["file"], i), shown)
            if not ok:
                problems.append("语法错误(%s 第 %d 行起):\n%s" % (shown, ln, msg))
        if problems:
            # 语法就过不了的话后面跑不起来,直接返回 —— 报一堆连带错误
            # 只会盖住真正的原因
            if not quiet:
                print("   语法 **没过**(后两关跳过:跑不起来,报了也是连带错误)")
            return False, problems

        res = run_page(spec, html_path, tmpdir)
        for e in res.get("errors", []):
            problems.append("%s:%s" % (e.get("where", "?"), e.get("msg", "")))
        for p in res.get("probes", []):
            if not p.get("ok"):
                problems.append("调用 %s 出错:%s\n    %s"
                                % (p["name"], p.get("msg", ""), p.get("stack", "")))
        if not quiet:
            n_fn = len(spec.get("required", []))
            n_pb = len(res.get("probes", []))
            n_bad = sum(1 for p in res.get("probes", []) if not p.get("ok"))
            print("   语法 %d 块通过 | 顶层函数 %d 个 | 真调用 %d 个%s"
                  % (len(inline), n_fn, n_pb,
                     ("**出错 %d 个**" % n_bad) if n_bad else "全通过"))
            for p in res.get("probes", []):
                if not p.get("ok"):
                    print("      %-22s %s" % (p["name"], p.get("msg", "")[:64]))
            for e in res.get("errors", []):
                print("      **%s** %s" % (e.get("where", "?"), e.get("msg", "")[:64]))
            if res.get("unrouted"):
                print("      (夹具里没有:%s —— 新接口记得重抓夹具,"
                      "不然这条路径其实没测到)"
                      % "、".join(res["unrouted"][:2]))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return not problems, problems


# ---- 自检:造坏版本,验证测试确实抓得住 ---------------------------------------
#
# **抓不住的测试等于没有。**

def _break_syntax(html, spec):
    """第 1 类:字符串跨行没闭合。插在第一个顶层函数前面。"""
    m = re.search(r"^(?:async )?function [a-zA-Z_$]", html, re.M)
    if not m:
        return None
    return html[:m.start()] + "var 故意坏掉 = \'这个字符串没有闭合\n" + html[m.start():]


def _fn_span(html, name):
    """→ (起, 止) 这个顶层函数在 html 里的范围,**按括号配平找**。

    函数体的边界**不能用正则找**。第一版用 `^function name\\b.*?^\\}`,
    而 `function q(s){ return x; }` 是单行、没有行首的 `}` ——
    正则就一路吃到**下一个函数**的闭括号,把旁边那个函数也卷进去。
    造出来的坏版本和真事故不是一回事,报出来的名字也是错的
    (自检说"esc 没了",其实我动的是 q)。
    """
    m = re.search(r"^((?:async )?function %s\b[^\n]*?\{)" % re.escape(name),
                  html, re.M)
    if not m:
        return None
    i, depth = m.end() - 1, 0
    while i < len(html):
        if html[i] == "{":
            depth += 1
        elif html[i] == "}":
            depth -= 1
            if depth == 0:
                return m.start(), i + 1
        i += 1
    return None


def _nest_candidates(html, spec):
    """→ [(被嵌套的, 塞进谁)]。挑**被别的函数调用**的,才和当初那次同形。

    当初那次是:`prog` 被嵌进 `renderList`,而 `showVideoTag` 在外面调它 ——
    关键在"跨作用域调用",不是"函数不见了"。
    直接被探针调的函数也能抓到,但那和顶层函数清单是同一层保护,
    证明不了"真调用"这条路管用。
    """
    req = spec.get("required", [])
    bodies = {}
    for fn in req:
        sp = _fn_span(html, fn)
        if sp:
            bodies[fn] = html[sp[0]:sp[1]]
    out = []
    for fn in req:
        if fn not in bodies:
            continue
        callers = [h for h in req if h != fn and h in bodies
                   and re.search(r"\b%s\s*\(" % re.escape(fn), bodies[h])]
        if callers:
            out.append((fn, callers[0]))
    return out


def _make_nested(html, victim, host):
    """把 victim 整个搬进 host 里面。→ 坏掉的 html,或 None"""
    vs = _fn_span(html, victim)
    if not vs:
        return None
    body = html[vs[0]:vs[1]]
    rest = html[:vs[0]] + html[vs[1]:]
    hs = _fn_span(rest, host)
    if not hs:
        return None
    m = re.search(r"\{", rest[hs[0]:hs[1]])
    if not m:
        return None
    at = hs[0] + m.end()
    return rest[:at] + "\n  " + body.replace("\n", "\n  ") + "\n" + rest[at:]


def _try_broken(spec, broken_html, tmpdir, drop_from_required):
    """把坏版本写盘跑一遍。→ (通过吗, [问题])

    `drop_from_required` 不为空时,把这个名字从顶层函数清单里摘掉 ——
    逼这一项只能靠"真调用"抓到。清单是弱机制,不摘掉的话它会抢先报,
    掩盖掉"真调用其实没抓住"这件事。
    """
    p = os.path.join(tmpdir, "broken.html")
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(broken_html)
    saved = list(spec.get("required", []))
    if drop_from_required:
        spec["required"] = [x for x in saved if x != drop_from_required]
    try:
        return check_one(spec, p, quiet=True)
    finally:
        spec["required"] = saved


def self_test(specs):
    """→ 坏版本没被抓住的个数。"""
    tmpdir = tempfile.mkdtemp(prefix="ui_selftest_")
    bad = 0
    try:
        print("== 自检:每页造坏版本,看测试抓不抓得住 ==")
        print("   (抓不住的测试等于没有)")
        print()
        for spec in specs:
            src = os.path.join(WEBAPP, spec["file"])
            with open(src, encoding="utf-8") as f:
                good = f.read()

            # ① 语法:整块 script 不执行
            b1 = _break_syntax(good, spec)
            if b1 is None:
                print("   %-10s %-18s 造不出坏版本" % (spec["title"], "语法"))
                bad += 1
            else:
                ok, probs = _try_broken(spec, b1, tmpdir, None)
                if ok:
                    print("   %-10s %-18s **没抓住**" % (spec["title"], "语法"))
                    bad += 1
                else:
                    print("   %-10s %-18s 抓住了:%s"
                          % (spec["title"], "语法", probs[0].split("\n")[0][:44]))

            # ③ 嵌套:和当初那次同形(A 被嵌进 B,C 在外面调 A)。
            # **候选逐个试,要的是"探针真的红了"** —— 只被顶层函数清单抓到
            # 不算数:清单只认列着的名字,换个函数嵌套就漏。
            cands = _nest_candidates(good, spec)
            if not cands:
                # 页面只有一个函数(比如首页只有 esc)时,这类坑在形式上不成立。
                # 如实说"不适用",不当成测试失败 —— 但也别假装测过了。
                print("   %-10s %-18s 不适用(这一页没有互相调用的顶层函数)"
                      % (spec["title"], "嵌套"))
                continue
            hit = None
            for victim, host in cands:
                broken = _make_nested(good, victim, host)
                if broken is None:
                    continue
                # 从清单里摘掉它,逼这一项走"真调用"那条路
                ok, probs = _try_broken(spec, broken, tmpdir, victim)
                if not ok and any(x.startswith("调用 ") for x in probs):
                    hit = (victim, host, probs)
                    break
            if hit:
                victim, host, probs = hit
                first = [x for x in probs if x.startswith("调用 ")][0]
                print("   %-10s %-18s 抓住了:%s"
                      % (spec["title"], "嵌套 %s→%s" % (victim, host),
                         first.split("\n")[0][:44]))
            else:
                print("   %-10s %-18s **真调用没抓住**(试了 %d 个候选)"
                      % (spec["title"], "嵌套", len(cands)))
                bad += 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return bad


def main():
    ap = argparse.ArgumentParser(description="界面冒烟测试(全部页面)")
    ap.add_argument("--page", default="", help="只查这一页(中文名或文件名)")
    ap.add_argument("--self-test", action="store_true",
                    help="顺带造坏版本,验证测试确实抓得住")
    ap.add_argument("--skip-drift", action="store_true",
                    help="跳过桩过期检查(夹具刚抓完时用)")
    a = ap.parse_args()

    if not shutil.which("node"):
        print("找不到 node。这个测试靠 node 自带的 vm 跑页面脚本。")
        return 2

    specs = P.PAGES
    if a.page:
        specs = [s for s in P.PAGES if a.page in (s["title"], s["file"])]
        if not specs:
            print("没有这一页:%s。有的是:%s"
                  % (a.page, "、".join(s["title"] for s in P.PAGES)))
            return 2

    rc = 0
    if not a.skip_drift:
        drift = fixture_drift()
        if drift:
            print("== 桩过期检查 ==")
            for d in drift:
                print("   **%s**" % d)
            print()
            rc = 1
        else:
            print("桩过期检查:夹具和 server.py 的返回字段对得上")
            print()

    print("== 逐页检查(%d 页) ==" % len(specs))
    failed = []
    for spec in specs:
        path = os.path.join(WEBAPP, spec["file"])
        if not os.path.exists(path):
            print("%-10s %-18s **文件不在**" % (spec["title"], spec["file"]))
            failed.append((spec["title"], ["文件不在:" + path]))
            continue
        print("%-10s %s" % (spec["title"], spec["file"]))
        ok, probs = check_one(spec)
        if not ok:
            failed.append((spec["title"], probs))
    print()
    print("=" * 70)
    if failed:
        print("**%d/%d 页没过:**" % (len(failed), len(specs)))
        for title, probs in failed:
            print()
            print("-- %s --" % title)
            for p in probs[:6]:
                print("   " + p.replace("\n", "\n   "))
            if len(probs) > 6:
                print("   (还有 %d 条)" % (len(probs) - 6))
        rc = 1
    else:
        print("全部 %d 页通过:语法、作用域、真调用三关都过了。" % len(specs))

    if a.self_test:
        print()
        if self_test(specs):
            rc = 1
            print()
            print("**自检没过:有坏版本没被抓住。测试本身不可信,先修测试。**")
        else:
            print()
            print("自检通过:每页的坏版本都被抓住了。")
    return rc


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
