# -*- coding: utf-8 -*-
"""给 batch58_h.py 加分片参数：--skip / --limit（058 并行跑 H 用）。"""
import io

p = "/gemini/code/zoo/rv58/code/batch58_h.py"
s = io.open(p, encoding="utf-8").read()
a = """    if a.one:
        files = [p for p in files if a.one in os.path.basename(p)]"""
b = """    if a.one:
        files = [p for p in files if a.one in os.path.basename(p)]
    # 058：分片并行（H 单进程只用 ~1 核，48 核机器可以多批同时跑）
    files = files[a.skip:]
    if a.limit:
        files = files[:a.limit]"""
assert a in s
s = s.replace(a, b, 1)
c = '    ap.add_argument("--one", default="", help="只处理名字里含这个串的片段（逐段独立进程，省内存）")'
d = (c + '\n    ap.add_argument("--skip", type=int, default=0)\n'
     '    ap.add_argument("--limit", type=int, default=0)')
assert c in s
s = s.replace(c, d, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("patched batch58_h")
