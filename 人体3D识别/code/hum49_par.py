# -*- coding: utf-8 -*-
"""任务-049：把 56 段切成 N 份并行跑，**整批只占一把共用锁**（锁买的是"这段显卡时间是我的"）。

为什么这么写：项目规矩是"吃 GPU 的活必须拿锁"，但 56 段互相独立、A40 显存足够。
让每个子进程各拿一把锁会互相串行；正确做法是**父进程拿一次锁**，子进程用 --no-lock 跑。

用法：
  python hum49_par.py --jobs /gemini/code/zoo/rv49/out/jobs_r2.json --n 2
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, "/gemini/code/zoo/hum32/code")
import hum32_batch as B                     # noqa: E402

HERE = "/gemini/code/zoo/rv49/code"
OUT = "/gemini/code/zoo/rv49/out/gvhmr"      # 可用 --out 覆盖
PY = "/gemini/code/envs/hum32_gvhmr/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="/gemini/code/zoo/rv49/out/jobs_r2.json")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--lock-wait", type=int, default=900)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    jobs = json.load(open(a.jobs, encoding="utf-8"))
    # 交错切分：保证每份都覆盖各技术类型
    parts = [jobs[i::a.n] for i in range(a.n)]
    print("[par] %d 段切成 %d 份：%s" % (len(jobs), a.n, [len(p) for p in parts]), flush=True)

    run_mod = B.run_module()
    fd, waited = run_mod.acquire_lock(a.lock_wait)
    if fd is None:
        print("[par] LOCK_TIMEOUT 等锁 %.0fs" % waited)
        return 2
    print("[par] 拿到共用锁（等 %.1fs），开始并行" % waited, flush=True)

    procs = []
    t0 = time.time()
    try:
        for i, part in enumerate(parts):
            jf = "/gemini/code/zoo/rv49/out/jobs_part%d.json" % i
            json.dump(part, open(jf, "w"), ensure_ascii=False)
            log = open("/gemini/code/zoo/rv49/out/par%d.log" % i, "a")
            p = subprocess.Popen([PY, "-u", os.path.join(HERE, "hum49_gvhmr_opentt.py"),
                                  "--jobs", jf, "--out", a.out, "--no-lock"],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
            procs.append((p, log))
            print("[par] 启动 worker %d（%d 段）pid=%d" % (i, len(part), p.pid), flush=True)
        for p, log in procs:
            rc = p.wait()
            log.close()
            print("[par] worker 退出 rc=%d" % rc, flush=True)
    finally:
        os.close(fd) if isinstance(fd, int) else fd.close()
        print("[par] 释放共用锁，总用时 %.1f 分钟" % ((time.time() - t0) / 60), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
