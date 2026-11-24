# -*- coding: utf-8 -*-
"""run_hamer.py 补丁：加 --skip/--limit（分片并行）+ --no-lock（多进程共享 GPU）。
只改副本 /gemini/code/zoo/hamer/out/run_hamer58.py，不动生产脚本。
"""
import io

src = "/gemini/code/zoo/hamer/out/run_hamer.py"
dst = "/gemini/code/zoo/hamer/out/run_hamer58.py"
s = io.open(src, encoding="utf-8").read()

a = """    ap.add_argument("--batch", type=int, default=48)"""
b = """    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-lock", action="store_true")"""
assert a in s
s = s.replace(a, b, 1)

c = "    lock = acquire_lock()"
d = """    if a.no_lock:
        class _L:
            def close(self):
                pass
        lock = _L()
    else:
        lock = acquire_lock()"""
assert c in s
s = s.replace(c, d, 1)

e = """        segs = sorted(glob.glob(os.path.join(a.crops, "H_hum40_*")))"""
f = """        segs = sorted(glob.glob(os.path.join(a.crops, "H_hum40_*")))
        if a.skip:
            segs = segs[a.skip:]
        if a.limit:
            segs = segs[:a.limit]
        print("本次处理 %d 段（skip=%d limit=%d，no_lock=%s）" % (len(segs), a.skip, a.limit, a.no_lock), flush=True)"""
assert e in s
s = s.replace(e, f, 1)

# finally 里 unlock 时 lock 可能没有 fileno
g = """        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        except Exception:
            pass"""
h = """        try:
            if not a.no_lock:
                fcntl.flock(lock, fcntl.LOCK_UN)
        except Exception:
            pass"""
assert g in s
s = s.replace(g, h, 1)
io.open(dst, "w", encoding="utf-8").write(s)
print("patched run_hamer58")
