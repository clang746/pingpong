#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""盘点各页面 CSS 里的字面值:有多少种颜色/字号/圆角/阴影/时长,各用在哪。

    python analysis/css_inventory.py              # 看报告
    python analysis/css_inventory.py --json 路径   # 顺带存一份机读的

## 为什么先盘点再动手

视觉升级要统一 7 个页面的外观,但**现在每页各写各的**。不先数清楚"到底有多少种
灰、多少种圆角",换装时就只能凭感觉挑 —— 而凭感觉挑出来的一套,
换上去才发现哪一页没覆盖到。

这份盘点也是**给用户挑风格用的依据**:知道"灰色一共 23 种、其中 11 种只差一两个
色阶",才谈得上"要不要合并"。

## 这轮不合并

近似值(`#8a8a8a` 和 `#888`)看着像同一个意思,但**合并就是改外观**。
这轮只抽变量、值保持原样,近似的列成"统一候选"清单,等换装时一起定。
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEBAPP = os.path.join(ROOT, "webapp")

# 标注台这轮不动(排在阶段 4),但盘点时**照样统计** ——
# 不统计的话"全站一共多少种灰"这个数就是错的,用户拿着错的数挑风格。
PAGES_THIS_ROUND = ["home_ui.html", "upload_ui.html", "account_ui.html",
                    "admin_ui.html", "my_video.html", "growth_ui.html",
                    "table_ui.html"]
PAGES_LATER = ["label_ui.html"]

# 取值的正则。只在 <style> 块里找 —— HTML 里的 style="" 内联样式量很少,
# 而且改内联要动结构,这轮不碰。
RE_STYLE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.I | re.S)
RE_DECL = re.compile(r"([-a-zA-Z]+)\s*:\s*([^;{}]+)\s*(?:;|\})")

PATTERNS = {
    "颜色": re.compile(
        r"#[0-9a-fA-F]{3,8}\b|rgba?\([^)]*\)|hsla?\([^)]*\)"),
    "字号": re.compile(r"\bfont-size\s*:\s*([^;}]+)"),
    "字重": re.compile(r"\bfont-weight\s*:\s*([^;}]+)"),
    "圆角": re.compile(r"\bborder-radius\s*:\s*([^;}]+)"),
    "阴影": re.compile(r"\bbox-shadow\s*:\s*([^;}]+)"),
    "动画时长": re.compile(r"\b(?:transition|animation)(?:-duration)?\s*:\s*([^;}]+)"),
    "字体族": re.compile(r"\bfont-family\s*:\s*([^;}]+)"),
}


# 抽过变量之后,页面里写的是 `var(--fs-xs, 12px)`。盘点要数的是**实际生效的值**,
# 所以先把 var() 还原回回退值再数 —— 不还原的话 `var(--fs-xs, 12px)` 会被当成
# 一种新字号,字号种数从 13 变成 16,拿着这个数去挑风格就是错的。
# (这个错第一次生成报告时真的出了。)
RE_VAR_FALLBACK = re.compile(r"var\(--[a-zA-Z0-9-]+,\s*([^)]+)\)")


def styles_of(path):
    with open(path, encoding="utf-8") as f:
        html = f.read()
    css = "\n".join(RE_STYLE.findall(html))
    return RE_VAR_FALLBACK.sub(lambda m: m.group(1).strip(), css)


def collect(pages):
    """→ {类别: {值: Counter(页面 -> 次数)}}"""
    out = defaultdict(lambda: defaultdict(Counter))
    for p in pages:
        full = os.path.join(WEBAPP, p)
        if not os.path.exists(full):
            continue
        css = styles_of(full)
        # 颜色单独处理:它出现在任何属性里(color / background / border / shadow)
        for m in PATTERNS["颜色"].finditer(css):
            out["颜色"][m.group(0).strip()][p] += 1
        for cat, rx in PATTERNS.items():
            if cat == "颜色":
                continue
            for m in rx.finditer(css):
                val = m.group(1).strip()
                # 阴影和 transition 里常含颜色,颜色已单独统计,这里保留整条
                out[cat][val][p] += 1
    return out


def norm_color(c):
    """把颜色归一成 8 位小写 rgba,好比较"近似"。看不懂的原样返回。"""
    c = c.strip().lower()
    m = re.fullmatch(r"#([0-9a-f]{3})", c)
    if m:
        r, g, b = m.group(1)
        return (int(r * 2, 16), int(g * 2, 16), int(b * 2, 16), 255)
    m = re.fullmatch(r"#([0-9a-f]{4})", c)
    if m:
        r, g, b, a = m.group(1)
        return (int(r * 2, 16), int(g * 2, 16), int(b * 2, 16), int(a * 2, 16))
    m = re.fullmatch(r"#([0-9a-f]{6})", c)
    if m:
        v = m.group(1)
        return (int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), 255)
    m = re.fullmatch(r"#([0-9a-f]{8})", c)
    if m:
        v = m.group(1)
        return (int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16), int(v[6:8], 16))
    m = re.fullmatch(r"rgba?\(([^)]*)\)", c)
    if m:
        parts = [x.strip() for x in m.group(1).replace("/", ",").split(",")]
        try:
            r, g, b = (int(float(parts[i])) for i in range(3))
            a = 255
            if len(parts) > 3:
                a = int(float(parts[3]) * 255) if float(parts[3]) <= 1 else int(float(parts[3]))
            return (r, g, b, a)
        except (ValueError, IndexError):
            return c
    return c


def near_pairs(colors, tol=12):
    """→ [(甲, 乙, 差多少)]。只列**候选**,这轮不合并。"""
    vals = []
    for c in colors:
        n = norm_color(c)
        if isinstance(n, tuple):
            vals.append((c, n))
    out = []
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            a, na = vals[i]
            b, nb = vals[j]
            if na == nb:
                out.append((a, b, 0))
                continue
            if na[3] != nb[3]:
                continue                     # 透明度不同不算近似
            d = max(abs(na[k] - nb[k]) for k in range(3))
            if d <= tol:
                out.append((a, b, d))
    return sorted(out, key=lambda x: x[2])


def main():
    ap = argparse.ArgumentParser(description="盘点页面 CSS 里的字面值")
    ap.add_argument("--json", default="", help="顺带存一份机读的")
    ap.add_argument("--all", action="store_true",
                    help="连标注台一起(默认也统计,这个开关只影响明细打印)")
    a = ap.parse_args()

    all_pages = PAGES_THIS_ROUND + PAGES_LATER
    inv = collect(all_pages)
    inv_now = collect(PAGES_THIS_ROUND)

    print("=" * 74)
    print("  页面 CSS 字面值盘点")
    print("=" * 74)
    print("这轮要改的 7 页:%s" % "、".join(PAGES_THIS_ROUND))
    print("这轮不动(阶段 4):%s —— 但下面的总数把它算进去了,"
          % "、".join(PAGES_LATER))
    print("因为「全站一共多少种」要算全,不然拿着错的数挑风格。")
    print()

    print("%-10s %8s %8s   %s" % ("类别", "全站种数", "这7页", "最常用的几个"))
    print("-" * 74)
    for cat in ["颜色", "字号", "字重", "圆角", "阴影", "动画时长", "字体族"]:
        vals = inv.get(cat, {})
        now = inv_now.get(cat, {})
        top = sorted(vals.items(), key=lambda kv: -sum(kv[1].values()))[:4]
        print("%-10s %8d %8d   %s"
              % (cat, len(vals), len(now),
                 "、".join("%s(%d)" % (k, sum(v.values())) for k, v in top)))
    print()

    # 颜色明细:按用量排,标出只用一两次的(最可能是随手写的)
    cols = inv.get("颜色", {})
    once = [c for c, pg in cols.items() if sum(pg.values()) == 1]
    print("颜色一共 %d 种,其中 **%d 种全站只出现 1 次**" % (len(cols), len(once)))
    print("(只用一次的多半是随手写的,换装时最该被统一)")
    print()

    pairs = near_pairs(cols)
    same = [(x, y) for x, y, d in pairs if d == 0]
    near = [(x, y, d) for x, y, d in pairs if d > 0]
    print("**统一候选**(这轮不合并,只列出来):")
    print("  完全相同、只是写法不同:%d 对" % len(same))
    for x, y in same[:10]:
        print("     %-10s = %-10s" % (x, y))
    print("  肉眼几乎分不出(最大色阶差 <=12):%d 对" % len(near))
    for x, y, d in near[:12]:
        print("     %-10s ~ %-10s  差 %d" % (x, y, d))
    print()

    print("各页各有多少种颜色:")
    for p in all_pages:
        n = sum(1 for c, pg in cols.items() if p in pg)
        mark = "" if p in PAGES_THIS_ROUND else "   (这轮不动)"
        print("   %-18s %3d 种%s" % (p, n, mark))

    if a.json:
        data = {cat: {v: dict(pg) for v, pg in vals.items()}
                for cat, vals in inv.items()}
        data["_统一候选_相同写法不同"] = [[x, y] for x, y in same]
        data["_统一候选_近似"] = [[x, y, d] for x, y, d in near]
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print()
        print("机读版写到 %s" % a.json)
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
