# -*- coding: utf-8 -*-
"""把项目里已经做过的东西脱敏复制进任务包的 `项目资料/`，让组员不从零开始。

负责人 2026-11-03：「其他我们已经涉及到的方向也告诉组员，不让从空白开始。
只要不涉及到我个人隐私，组员都应该可以看到。」

复制范围（只读源文件，源文件一个不改）：
  analysis/*.py、backend/*.py、交接/*.md、项目现状.md、任务清单.md、组员拍摄规范.md
复制时替换（不是拦下，是换成占位符）：
  学号/账号数字 → <学号>；个人服务器地址 → <个人服务器地址>；外网通道地址 → <平台外网地址>；
  密码赋值 → <已脱敏>；真名（名单文件 + 原始视频文件夹名里带人名的）→ <人名>
复制完必须再跑 tools/脱敏检查.py 项目资料 —— 零命中才算完。

用法（负责人电脑上，项目根目录）：python 发布工具/打包项目资料.py
这个脚本本身含平台域名等替换规则，**不放进任务包**。
"""
import glob
import os
import re
import shutil
import sys

PKG = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "组员任务包"))
SRC = os.path.abspath(os.path.join(PKG, ".."))          # 项目根目录
OUT = os.path.join(PKG, "项目资料")
sys.path.insert(0, os.path.join(PKG, "tools"))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("chk", os.path.join(PKG, "tools", "脱敏检查.py"))
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)

GLOBS = ["analysis/*.py", "analysis/*.html", "backend/*.py", "交接/*.md",
         "项目现状.md", "任务清单.md", "组员拍摄规范.md"]

SUBS = [
    (r"[\w.\-]+@root@ssh-[\w\-]+(\.default)?(@[\w.\-]+)?", "<个人服务器地址>"),
    (r"ssh-\d{3,}", "<个人服务器地址>"),
    (r"(?<!\d)20\d{8}(?!\d)", "<学号>"),
    (r"https?://[\w.\-]*(ngrok-free\.dev|trycloudflare\.com|pingponglable\.xyz)[^\s)`'\"]*",
     "<平台外网地址>"),
    (r"[\w.\-]*(ngrok-free\.dev|pingponglable\.xyz)", "<平台外网地址>"),
    (r"(?i)((?:password|passwd|pwd|密码)\s*[=:：]\s*['\"]?)[A-Za-z0-9!@#$%^&*_+.\-]{6,}",
     r"\1<已脱敏>"),
    (r"(?i)cloudflared-[0-9a-f\-]{8,}", "cloudflared-<已脱敏>"),
    (r"(?i)E:[\\/]+pingpong_data[\\/]+platform[\\/]+pingpong\.db", "<平台数据库(组员没有)>"),
    (r"(?i)trycloudflare", "<临时外网域名>"),
    (r"(?i)(TunnelSecret|AccountTag|authtoken)\S*", r"\1<已脱敏>"),
]


def redact(text, names):
    for pat, rep in SUBS:
        text = re.sub(pat, rep, text)
    for nm in names:
        text = text.replace(nm, "<人名>")
    return text


def main():
    names = chk.collect_names()
    if not names:
        print("没有读到人名清单（不在负责人电脑上？），停止。")
        return 1
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    n = 0
    for g in GLOBS:
        for p in sorted(glob.glob(os.path.join(SRC, g))):
            rel = os.path.relpath(p, SRC)
            if os.path.basename(p).startswith("_tmp"):      # 临时草稿脚本不给
                continue
            try:
                t = open(p, encoding="utf-8").read()
            except UnicodeDecodeError:
                print("跳过（不是 UTF-8）:", rel)
                continue
            dst = os.path.join(OUT, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, "w", encoding="utf-8", newline="\n").write(redact(t, names))
            n += 1
    print("复制并脱敏 %d 个文件 → %s" % (n, OUT))
    print("下一步：python tools/脱敏检查.py 项目资料（必须零命中）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
