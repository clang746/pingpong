# -*- coding: utf-8 -*-
"""batch58_h 分片补丁 v2：只用原文件已有的 --limit，另加 --skip。"""
import io

src = "/gemini/code/zoo/rv58/code/hum40_batch_h.py"
dst = "/gemini/code/zoo/rv58/code/batch58_h.py"
import shutil
shutil.copy2(src, dst)
s = io.open(dst, encoding="utf-8").read()

a = '''    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--one", default="", help="只处理名字里含这个串的片段（逐段独立进程，省内存）")'''
b = '''    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="058：分片并行，跳过前 N 段")
    ap.add_argument("--one", default="", help="只处理名字里含这个串的片段（逐段独立进程，省内存）")'''
assert a in s
s = s.replace(a, b, 1)

c = """    if a.one:
        files = [p for p in files if a.one in os.path.basename(p)]"""
d = """    if a.one:
        files = [p for p in files if a.one in os.path.basename(p)]
    if a.skip:
        files = files[a.skip:]"""
assert c in s
s = s.replace(c, d, 1)
io.open(dst, "w", encoding="utf-8").write(s)
print("patched h v2 ok")
