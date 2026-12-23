#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标注台冒烟测试(单页入口)。

    python analysis/check_label_ui.py              # 只查标注台
    python analysis/check_label_ui.py --self-test  # 顺带验证测试本身抓得住

## 这个文件只是个壳

真正的实现在 `analysis/check_ui.py` —— 那边一条命令查全部 8 个页面。
这里保留一个单页入口,是因为改标注台的人多，只关心这一页时不用等另外 7 页。

**不要在这里复制一份实现。** 原来这里确实是独立的一份,后来扩到 8 页时
如果留着两份,阈值、假 DOM、夹具就会各自漂移 —— 到时候两边结论不一样,
谁也不知道该信哪个。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import check_ui                                       # noqa: E402


def main():
    argv = sys.argv[1:]
    if not any(a.startswith("--page") for a in argv):
        argv += ["--page", "标注台"]
    sys.argv = [sys.argv[0]] + argv
    return check_ui.main()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
