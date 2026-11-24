# -*- coding: utf-8 -*-
"""探测 Google Drive 文件大小 + 速度：下载 40 秒就停，打印 gdown 报告的总大小和已下字节。"""
import os
import sys
import threading
import time
from paths import DATA_ROOT

sys.path.insert(0, DATA_ROOT + "/_wb_054/pylibs")
import gdown  # noqa: E402

ID = sys.argv[1] if len(sys.argv) > 1 else "1xnQDxvTjS9D9eYJMWsizbsfHSvxTnCxp"
OUT = sys.argv[2] if len(sys.argv) > 2 else "probe.bin"


def main():
    t0 = time.time()
    th = threading.Thread(target=lambda: gdown.download(id=ID, output=OUT, quiet=False), daemon=True)
    th.start()
    th.join(45)
    sz = os.path.getsize(OUT) if os.path.exists(OUT) else 0
    print("\n[probe] 45 秒下了 %.1f MB（%.2f MB/s），文件现在 %.1f MB" % (
        sz / 1e6, sz / 1e6 / max(time.time() - t0, 1), sz / 1e6))
    if sz:
        os.remove(OUT)


if __name__ == "__main__":
    main()
