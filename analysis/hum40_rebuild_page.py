# -*- coding: utf-8 -*-
"""任务-040 · 核对台页面一键重建+校验（交接工具，新会话用这条，不要手拼长命令）。

用法：
    python analysis/hum40_rebuild_page.py            # 重建+I档兜底注入+e2e+8765 校验
    python analysis/hum40_rebuild_page.py --no-e2e   # 只重建+注入
    python analysis/hum40_rebuild_page.py --e2e-only # 只跑 e2e+8765 校验（不动页面）

它做的事：
1. 按当前 compare.html 里的 item 名单（94 项 = 平台 77 + FlowHMR I 档 17），从
   _wb_032/npz 与 _wb_040/npz 找 npz，喂给 hum40_view.py 重建页面；
2. 跑 hum40_inject_flowhmr.py（幂等兜底：若重建名单里漏了 I 档会补注入，不重复）；
3. 跑 hum40_page_e2e.js（当前应为 41/41，含力矩 3 + 锚腕/对比度 2 + 不是木板/三轴对齐 2 + 手性/左手原始/白点透明度/缩放 4 条守卫）；
4. 取回 http://127.0.0.1:8765/p032/compare.html 与磁盘比对字节数。

规矩：重建页面【之前】先备份 compare.html 到同目录 .bak_<本次后缀>；
重建【之后】判断_自动保存.json 的 md5 必须与重建前一致（批注不能丢）。
"""
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

WB040 = r"E:\乒乓球动作识别-WB-040"
# 11-14 负责人加：REBUILD_SRC=main 时用主目录（本脚本所在的 analysis）的 hum40_view.py、页面模板、e2e，
# 不设时照旧用 WB-040 工作副本——主目录已合并、WB 副本还没同步的改动（比如图例文字）才能真正上页面。
SRC_ROOT = (os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if os.environ.get("REBUILD_SRC") == "main" else WB040)
PAGE = r"E:\pingpong_data\_wb_040\对比页\compare.html"
JUDGE = r"E:\pingpong_data\_wb_040\对比页\判断_自动保存.json"
NPZ_DIRS = (r"E:\pingpong_data\_wb_032\npz", r"E:\pingpong_data\_wb_040\npz")
VIDEOS = r"E:\pingpong_data\_wb_032\clips\web"
HANDS = r"E:\pingpong_data\_wb_040\hands"
URL_8765 = "http://127.0.0.1:8765/p032/compare.html"


def sh(cmd, timeout=None):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       timeout=timeout, shell=True)
    return r.returncode, r.stdout.decode("utf-8", "replace")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()[:10]


def names_of_page():
    s = io.open(PAGE, encoding="utf-8").read()
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', s, re.S)
    return [it["name"] for it in json.loads(m.group(1))["items"]]


def resolve_files(names):
    files = []
    for n in names:
        hit = [os.path.join(d, n + ".npz") for d in NPZ_DIRS
               if os.path.exists(os.path.join(d, n + ".npz"))]
        if not hit:
            raise SystemExit("缺 npz：%s（两处目录都没有）" % n)
        files.append(hit[0])
    return files


def rebuild(tag):
    names = names_of_page()
    files = resolve_files(names)
    bak = PAGE.replace(".html", ".bak_%s.html" % tag)
    shutil.copy2(PAGE, bak)
    md5_before = md5(JUDGE)
    print("备份 %s" % bak)
    print("重建 %d 项（判断文件重建前 md5=%s）…" % (len(files), md5_before))

    sys.path.insert(0, os.path.join(SRC_ROOT, "analysis"))
    print("页面代码来自 %s" % SRC_ROOT)
    import hum40_view as V
    sys.argv = ["hum40_view.py", "--npz"] + files + [
        "--videos", VIDEOS, "--hands", HANDS, "--out", PAGE]
    rc = V.main()
    if rc:
        raise SystemExit("hum40_view.py 退出码 %s" % rc)

    # I 档兜底注入（幂等：已在则跳过）
    # 2026-11-18 修：以前这里写死 "python"，落到系统 python（没装 numpy）直接 ModuleNotFoundError，
    # 注入没跑却只在日志里留一行；用当前解释器（跑本脚本的那个环境）才和重建同一套依赖。
    rc, out = sh('"%s" "%s\\analysis\\hum40_inject_flowhmr.py"' %
                 (sys.executable, r"E:\乒乓球动作识别"), timeout=300)
    tail = "\n".join(out.splitlines()[-2:])
    print("注入核对：%s" % (tail or out[-200:]))

    md5_after = md5(JUDGE)
    print("判断文件 md5 重建后=%s  %s" % (md5_after,
          "一致 ✓" if md5_before == md5_after else "★ 不一致——批注丢了，立即回滚备份！"))


def run_e2e():
    rc, out = sh('node "%s\\analysis\\hum40_page_e2e.js" "%s" "%s"'
                 % (SRC_ROOT, PAGE, JUDGE), timeout=300)
    print(out[-800:])
    if "FAIL" in out or rc != 0:
        raise SystemExit("e2e 未全过")


def check_8765():
    try:
        with urllib.request.urlopen(URL_8765, timeout=10) as r:
            data = r.read()
    except Exception as e:
        print("8765 取回失败（服务没开？不影响磁盘产物）：%s" % e)
        return
    disk = os.path.getsize(PAGE)
    print("8765 取回 %d 字节 / 磁盘 %d 字节  %s"
          % (len(data), disk, "一致 ✓" if len(data) == disk else "★ 不一致——等几秒重试或检查服务缓存"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--e2e-only", action="store_true")
    a = ap.parse_args()
    tag = time.strftime("%Y%m%d_%H%M%S")
    if not a.e2e_only:
        rebuild(tag)
    if not a.no_e2e:
        run_e2e()
    check_8765()
    print("REBUILD_OK")


if __name__ == "__main__":
    main()
