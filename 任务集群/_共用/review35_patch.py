# -*- coding: utf-8 -*-
"""任务-035 第 2 步：给三个现成网页打补丁 + 给三个生成脚本各加一行。

只做两件事，别的一律不动：
  1) 三个现成 html 的 <head> 最前面插一行 <script src="review35_autosave.js">
     （027 没有 <head> 标签，就插在 <html ...> 开标签之后，效果一样）
     并把 review35_autosave.js 拷到每个网页目录；改 html 前备份 *.html.bak35。
  2) 三个生成脚本的 html 模板里同样加这一行，以后重新生成网页不会丢。

插过就不再插；备份已存在就不覆盖；判断文件已存在就不清空。
用法：
  python analysis/review35_patch.py
  python analysis/review35_patch.py --data-root <测试数据根> --no-scripts
"""
from __future__ import unicode_literals

import argparse
import io
import json
import os
import re
import shutil
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
JS = os.path.join(HERE, "review35_autosave.js")
# 外部脚本显式声明编码：插在 <meta charset> 之前也不会让中文乱码
TAG = '<script charset="utf-8" src="review35_autosave.js"></script>'
MARK = "review35_autosave.js"

# 页名 → (数据根下的相对目录, 网页文件名)
HTMLS = [
    ("p025", os.path.join("_wb_025"), "对比.html"),
    ("p027", os.path.join("_wb_027", "查看页"), "index.html"),
    ("p028", os.path.join("_wb_028"), "index.html"),
]
# 生成脚本（相对项目 analysis 目录）
SCRIPTS = ["pose25_compare.py", "depth27_page.py", "sam28_page.py"]


def inject(text):
    """在 <head> 开标签之后插一行；没有 <head> 就插在 <html ...> 之后。
    返回 (新文本, 是否插了)。已插过就原样返回。"""
    if MARK in text:
        return text, False
    m = re.search(r"<head[^>]*>", text, re.I)
    if not m:
        m = re.search(r"<!doctype[^>]*>\s*<html[^>]*>", text, re.I)
    if not m:
        return text, False
    return text[:m.end()] + "\n" + TAG + text[m.end():], True


def read(p):
    with io.open(p, encoding="utf-8", newline="") as f:
        return f.read()


def write(p, t):
    with io.open(p, "w", encoding="utf-8", newline="") as f:
        f.write(t)


def patch_one_html(path):
    """→ (动作, 备份文件)"""
    text = read(path)
    bak = path + ".bak35"
    if not os.path.isfile(bak):
        shutil.copy2(path, bak)
        bak_msg = "已备份 " + os.path.basename(bak)
    else:
        bak_msg = "备份已存在，不覆盖 " + os.path.basename(bak)
    new, changed = inject(text)
    if changed:
        write(path, new)
        return ("插入 1 行", bak_msg)
    return ("已插过，跳过", bak_msg)


def ensure_judgement_files(d):
    """做完的标准：每页目录都有 判断_自动保存.json / 判断_记录.jsonl。
    绝不覆盖已有内容（用户已勾的判断一条都不能丢）。"""
    made = []
    j = os.path.join(d, "判断_自动保存.json")
    if not os.path.isfile(j):
        write(j, "{}\n")
        made.append("判断_自动保存.json")
    r = os.path.join(d, "判断_记录.jsonl")
    if not os.path.isfile(r):
        write(r, "")
        made.append("判断_记录.jsonl")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--scripts-root", default=HERE)
    ap.add_argument("--no-scripts", action="store_true", help="只改网页，不改生成脚本（测试用）")
    a = ap.parse_args()

    print("任务-035 补丁：数据根 = %s" % a.data_root)
    if not os.path.isfile(JS):
        raise SystemExit("[错] 找不到 %s" % JS)

    # --- 1) 三个现成网页 ---
    for page, rel, name in HTMLS:
        d = os.path.join(a.data_root, rel)
        p = os.path.join(d, name)
        print("\n[%s] %s" % (page, p))
        if not os.path.isfile(p):
            print("  [跳] 网页不存在")
            continue
        act, bak = patch_one_html(p)
        shutil.copy2(JS, os.path.join(d, "review35_autosave.js"))
        made = ensure_judgement_files(d)
        print("  html: %s；%s" % (act, bak))
        print("  已拷 review35_autosave.js；新建文件：%s" % ("、".join(made) or "无（已存在）"))
        t = read(p)
        print("  自检：script 出现 %d 次（应为 1），bak35=%s，js=%s"
              % (t.count(MARK), os.path.isfile(p + ".bak35"),
                 os.path.isfile(os.path.join(d, "review35_autosave.js"))))

    # --- 2) 三个生成脚本：只加这一行，别的不动 ---
    if not a.no_scripts:
        print("\n生成脚本（各加一行）：")
        for fn in SCRIPTS:
            p = os.path.join(a.scripts_root, fn)
            if not os.path.isfile(p):
                print("  [跳] %s 不存在" % fn)
                continue
            t = read(p)
            if MARK in t:
                print("  %s：已插过，跳过" % fn)
                continue
            new, changed = inject(t)
            if not changed:
                print("  [警] %s：没找到 <head> 或 <html> 开标签，未改" % fn)
                continue
            # 只加这一行：确认改动量恰好就是多出 TAG 加一个换行
            assert new.replace(TAG + "\n", "", 1).replace("\n" + TAG, "", 1) == t, \
                "%s 改动不止一行，已中止" % fn
            write(p, new)
            print("  %s：加了一行 %s" % (fn, TAG))
    else:
        print("\n--no-scripts：跳过生成脚本")

    print("\n补丁完成。")


if __name__ == "__main__":
    main()
