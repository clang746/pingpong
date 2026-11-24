# -*- coding: utf-8 -*-
"""batch58.py 补丁 v2：--no-lock 时 fd=None 不能被当成等锁超时。"""
import io

p = "/gemini/code/zoo/rv58/code/batch58.py"
s = io.open(p, encoding="utf-8").read()
a = """    fd, waited = (None, 0.0) if args.no_lock else run_mod.acquire_lock(args.lock_wait)
    if fd is None:
        log("=== LOCK_TIMEOUT 等锁 %.0fs，先做不用显卡的步骤，过一会儿再试 ===" % waited)
        return 2
    log("拿到共用锁（等 %.1fs）" % waited)"""
b = """    fd, waited = (None, 0.0) if args.no_lock else run_mod.acquire_lock(args.lock_wait)
    if fd is None and not args.no_lock:
        log("=== LOCK_TIMEOUT 等锁 %.0fs，先做不用显卡的步骤，过一会儿再试 ===" % waited)
        return 2
    log("拿到共用锁（等 %.1fs）" % waited if not args.no_lock else "--no-lock：不拿共用锁（058 并行）")"""
assert a in s
s = s.replace(a, b, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("patched v2")
