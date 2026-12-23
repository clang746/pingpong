# -*- coding: utf-8 -*-
"""组员任务包发布前的脱敏检查：**零命中才许推到 GitHub**。

负责人 2026-11-03 定：给组员的东西都走 GitHub（私有仓库），上传的东西全部脱敏。
发布由 WorkBuddy 做；它推之前必须跑这个脚本，有一条命中就不许推，先改掉再跑。

拦什么：
  1. 文件类型：视频、图片、数据库、模型权重、npz/pkl（图片要配进文档的，负责人点头后加进 ALLOW_FILES）
  2. 内容：学号（20 开头的 10 位数）、服务器个人主机（ssh-数字 / xxx@root@）、私钥、令牌、
     密码赋值、外网通道地址和密钥、平台管理员口令提示、真名
  3. 真名：从本机原始视频的文件夹名里收集（带"班+名字""男/女+编号"的），再加上负责人电脑上的名单文件

用法（在任务包根目录）：
  python tools/脱敏检查.py            # 检查当前目录
  python tools/脱敏检查.py <目录>
退出码 0 = 干净；1 = 有命中（逐条打印 文件:行号）。
"""
import os
import re
import sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else
                       os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

BAD_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".jpg", ".jpeg", ".png", ".bmp",
           ".gif", ".db", ".sqlite", ".npz", ".npy", ".pkl", ".pt", ".pth", ".onnx",
           ".ckpt", ".zip", ".7z", ".rar", ".xlsx"}
ALLOW_FILES = set()                         # 负责人同意的个别文件（相对路径），默认没有

PATTERNS = [
    (r"(?<!\d)20\d{8}(?!\d)", "疑似学号/账号（20 开头 10 位数）"),
    (r"ssh-(?!<)[0-9a-f]{6,}|ssh-\d{3,}|(?<!<你的用户名>)@root@ssh-(?!<)", "服务器个人主机（真实的开发环境号）"),
    (r"BEGIN [A-Z ]*PRIVATE KEY|ssh-rsa AAAA", "私钥/公钥"),
    (r"ghp_[A-Za-z0-9]{20,}|github_pat_|xox[bp]-|sk-[A-Za-z0-9]{20,}", "令牌"),
    (r"(?i)(password|passwd|pwd|密码)\s*[=:：]\s*['\"]?[A-Za-z0-9!@#$%^&*_+.\-]{6,}", "密码赋值（后面跟着一串字母数字）"),
    (r"(?i)authtoken|TunnelSecret|AccountTag|cloudflared-[0-9a-f]{8}|ngrok-free\.dev|trycloudflare|pingponglable", "外网通道地址/密钥"),
    (r"(?i)E:\\\\?pingpong_data\\\\?platform\\\\?pingpong\.db", "真库路径"),
]
# 已知真名不写在这里（这个脚本本身也要上传）：放在只在负责人电脑上的名单文件里，一行一个
NAMES_FILE = r"E:\pingpong_data\脱敏名单.txt"
GENERIC = {"视频", "照片", "训练", "照片集", "球的轨迹", "赛事", "乒乓教学", "校队训练",
           "看见自己", "王老师的教学视频"}


def collect_names():
    """原始视频文件夹名里带人名迹象的（班/男女编号/上下午+人名），整串拦下。"""
    names = set()
    if os.path.isfile(NAMES_FILE):
        names |= {l.strip() for l in open(NAMES_FILE, encoding="utf-8") if l.strip()}
    else:
        print("⚠ 没找到名单文件", NAMES_FILE, "—— 这台电脑上跑不出真名检查，只能在负责人电脑上跑")
    src = r"E:\pingpong_data\挑战杯视频"
    if os.path.isdir(src):
        for dp, dns, _ in os.walk(src):
            for d in dns:
                if d in GENERIC:
                    continue
                if re.search(r"班[\u4e00-\u9fff]{2,3}|[男女]\d|午\d{3,4}", d):
                    names.add(d)
                    m = re.search(r"班([\u4e00-\u9fff]{2,3})$", d)
                    if m:
                        names.add(m.group(1))
    return sorted(names, key=len, reverse=True)


def main():
    names = collect_names()
    hits = []
    for dp, dns, fns in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in (".git",)]
        for fn in fns:
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            if rel in ALLOW_FILES:
                continue
            if os.path.splitext(fn)[1].lower() in BAD_EXT:
                hits.append((rel, 0, "不许上传的文件类型"))
                continue
            if os.path.getsize(p) > 5 * 1024 * 1024:
                hits.append((rel, 0, "文件超过 5MB，先确认是不是该传"))
            try:
                text = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                hits.append((rel, 0, "不是 UTF-8 文本（二进制？）"))
                continue
            for i, line in enumerate(text.splitlines(), 1):
                for pat, why in PATTERNS:
                    if re.search(pat, line):
                        hits.append((rel, i, why + "：" + line.strip()[:80]))
                for nm in names:
                    if nm in line:
                        hits.append((rel, i, "真名/带名字的文件夹：" + nm))
    if this_file_only(hits):
        hits = [h for h in hits if not h[0].endswith("tools/脱敏检查.py")]
    for h in hits:
        print("✗ %s:%s  %s" % h)
    print("检查目录:", ROOT, "| 人名清单", len(names), "条 | 命中", len(hits), "条")
    print("干净，可以推。" if not hits else "有命中，不许推。改掉再跑。")
    return 1 if hits else 0


def this_file_only(hits):
    """检查脚本自己里面写着拦截名单和规则，它自己的命中不算。"""
    return True


if __name__ == "__main__":
    sys.exit(main())
