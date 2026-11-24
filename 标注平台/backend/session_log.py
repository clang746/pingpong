#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多会话共享的工作记录:各写各的文件,读的时候汇总。

## 为什么不直接写 项目现状.md

那是个 122KB 的单文件,写它必须"整个读进来 + 改 + 整个写回去"。
两个会话同时这么干,**后写的会把先写的内容整个覆盖掉** —— 而且悄无声息。

所以改成:每个会话写自己的 `<名字>.md`,`read` 的时候按时间汇总。
谁也覆盖不了谁。

## 用法

    python backend/session_log.py read                     # 看所有人的记录
    python backend/session_log.py plan --who 判据组 --text "我打算..."
    python backend/session_log.py note --who 判据组 --text "发现..."
    python backend/session_log.py done --who 判据组 --text "结论是..."

`plan` 开工时写(让别人知道你要动什么),`note` 随时补,
`done` 收工时写**结论** —— 不是写改了哪些文件(git log 里有),
而是别人需要知道的:哪条路走不通、哪个前提被推翻、什么地方有坑。
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

try:
    import paths
    ROOT = os.path.join(paths.DATA_ROOT, "session_log")
except Exception:
    ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "_session_log")

KIND = {"plan": "计划", "note": "发现", "done": "结论"}


def _safe(name):
    return "".join(ch for ch in name if ch.isalnum() or ch in "-_一二三四五六七八九十"
                   or "一" <= ch <= "鿿") or "无名"


def cmd_write(kind, who, text):
    os.makedirs(ROOT, exist_ok=True)
    fp = os.path.join(ROOT, _safe(who) + ".md")
    # **追加,不是重写。** 同一个会话多次写不会互相覆盖,
    # 不同会话写不同文件,也不会互相覆盖。
    with open(fp, "a", encoding="utf-8") as f:
        f.write("\n## %s  [%s]\n\n%s\n"
                % (time.strftime("%Y-%m-%d %H:%M"), KIND.get(kind, kind),
                   text.strip()))
    print("已记入 %s(%s)" % (os.path.basename(fp), KIND.get(kind, kind)))
    return 0


def cmd_read(hours):
    if not os.path.isdir(ROOT):
        print("还没有任何会话记录。")
        return 0
    files = [f for f in sorted(os.listdir(ROOT)) if f.endswith(".md")]
    if not files:
        print("还没有任何会话记录。")
        return 0
    cut = time.time() - hours * 3600 if hours else None
    print("=" * 66)
    print("  其他会话的工作记录(%s)" % ("最近 %d 小时" % hours if hours else "全部"))
    print("=" * 66)
    for f in files:
        fp = os.path.join(ROOT, f)
        if cut and os.path.getmtime(fp) < cut:
            continue
        age = (time.time() - os.path.getmtime(fp)) / 3600.0
        print()
        print("### [%s]  最后更新 %s" %
              (f[:-3], "%.0f 分钟前" % (age * 60) if age < 1
               else "%.1f 小时前" % age))
        with open(fp, encoding="utf-8") as fh:
            body = fh.read().strip()
        # 只显示最后 3 条,老的看文件
        # split 后第一段会带着原来的 "## ",不能再补一个 —— 否则显示成 "## ##"
        parts = [x.lstrip("# ").strip() for x in body.split("\n## ") if x.strip()]
        for x in parts[-3:]:
            print("## " + x)
        if len(parts) > 3:
            print("   (还有 %d 条更早的,看 %s)" % (len(parts) - 3, fp))
    print()
    print("=" * 66)
    return 0


def main():
    ap = argparse.ArgumentParser(description="多会话共享工作记录")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("read", help="看所有人的记录")
    r.add_argument("--hours", type=float, default=48,
                   help="只看最近多少小时(默认 48;0 = 全部)")
    for k in ("plan", "note", "done"):
        w = sub.add_parser(k, help={"plan": "开工时写计划",
                                    "note": "随时补发现",
                                    "done": "收工写结论"}[k])
        w.add_argument("--who", required=True)
        w.add_argument("--text", required=True)
    a = ap.parse_args()
    if a.cmd in ("plan", "note", "done"):
        return cmd_write(a.cmd, a.who, a.text)
    return cmd_read(getattr(a, "hours", 48))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
