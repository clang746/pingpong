# -*- coding: utf-8 -*-
"""给 batch58.py 打补丁：加 --no-lock（058 并行多进程时绕过全局 GPU 锁）。"""
import io

p = "/gemini/code/zoo/rv58/code/batch58.py"
s = io.open(p, encoding="utf-8").read()
a = '    ap.add_argument("--lock-wait", type=int, default=600)'
b = ('    ap.add_argument("--lock-wait", type=int, default=600)\n'
     '    ap.add_argument("--no-lock", action="store_true", help="058 并行：多进程共享 GPU，不拿全局锁")')
assert a in s
s = s.replace(a, b, 1)
c = "    fd, waited = run_mod.acquire_lock(args.lock_wait)"
d = "    fd, waited = (None, 0.0) if args.no_lock else run_mod.acquire_lock(args.lock_wait)"
assert c in s
s = s.replace(c, d, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("patched ok")
