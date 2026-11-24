# -*- coding: utf-8 -*-
"""修 tbl50_lineeval.py 里被写坏的 base_key（\n 变成字面量）。"""
import io

p = "/gemini/code/zoo/tbl50/tbl50_lineeval.py"
s = io.open(p, encoding="utf-8").read()
bad = '    if not sk:/n        return ""'
good = "    if not sk:\n        return \"\""
if bad in s:
    s = s.replace(bad, good, 1)
    io.open(p, "w", encoding="utf-8").write(s)
    print("已修复坏行")
elif good in s:
    print("已经是好的")
else:
    print("没找到坏行，看前 40 行：")
    for i, l in enumerate(s.split("\n")[:40], 1):
        print(i, repr(l))
