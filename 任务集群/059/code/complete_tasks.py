# -*- coding: utf-8 -*-
"""补全 任务集群/：让队列里每个任务都有目录，源码按编号前缀归类，产物只挑小文件。"""
import os, re, glob, shutil, io, datetime
from paths import DATA_ROOT

ROOT = DATA_ROOT + "/_wb_059\repo"
TASKDIR = os.path.join(ROOT, "任务集群")
SRC_ANA = r"E:\乒乓球动作识别\analysis"
DATA = DATA_ROOT
ORDERS = r"E:\乒乓球动作识别\交接\任务单与结果"
PATHS = os.path.join(ROOT, "球台识别", "code", "paths.py")

KEEP_EXT = {".csv", ".json", ".png", ".jpg", ".jpeg", ".svg"}
MAX = 1024 * 1024
SKIP_DIR = {"backups", "backups2", "train", "model", "models", "raw", "env",
            "hits", "videos", "frames", "subset", "_mano", "old", "new",
            "zeroshot", "pages", "html", "out", "npz", "hands", "clips"}
SKIP_NAME = ("page_data", "poses_", "r_", "frame_", "_condensed")

# 前缀 -> 任务号（只列有明确编号的；早期任务没有编号前缀，源码已并入通用脚本）
PREFIX = {
    "032": ["hum32"], "036": ["tbl36"], "040": ["hum40", "hand43"],
    "041": ["hub41"], "043": ["hand43"], "044": ["tbl44"],
    "045": ["hum45"], "046": ["hum46"], "047": ["hum47"],
    "048": ["hum48"], "049": ["hum49"], "050": ["tbl50"],
    "052": ["tbl52"], "053": ["hum53"], "054": ["hum54"],
    "055": ["hum55"], "056": ["hum56"], "057": ["hum57"],
    "058": ["hum58"], "059": ["hum59"], "060": ["hum60"],
    "061": ["tbl61"],
}


def read_meta(tid):
    """从任务单/结果里取标题和一句话结论。"""
    fs = sorted(glob.glob(os.path.join(ORDERS, f"任务-{tid}-*.md")))
    title, summ = "", ""
    if fs:
        title = os.path.basename(fs[0])[len(f"任务-{tid}-"):-3]
        if "-" in title:
            title = title.split("-", 1)[1]
    for f in fs:
        if "结果" not in os.path.basename(f):
            continue
        txt = io.open(f, encoding="utf-8", errors="ignore").read()
        m = re.search(r"##\s*一句话结论\s*\n+(.+)", txt)
        if m:
            summ = m.group(1).strip()
            break
        for line in txt.splitlines()[1:]:
            line = line.strip()
            if line and not line.startswith(("#", ">", "|", "-")):
                summ = line
                break
        if summ:
            break
    return title, summ


def copy_out(tid, dst):
    """从数据盘任务目录挑小产物（不进子目录、不进模型/视频目录）。"""
    src = os.path.join(DATA, f"_wb_{tid}")
    if not os.path.isdir(src):
        return 0
    n = 0
    for root, dirs, files in os.walk(src):
        depth = os.path.relpath(root, src).count(os.sep)
        if depth >= 2:
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in SKIP_DIR and not d.startswith("_")]
        for f in files:
            if n >= 25:
                break
            ext = os.path.splitext(f)[1].lower()
            if ext not in KEEP_EXT or f.startswith(SKIP_NAME):
                continue
            p = os.path.join(root, f)
            try:
                if os.path.getsize(p) > MAX:
                    continue
            except OSError:
                continue
            rel = os.path.relpath(p, src).replace("\\", "__")
            os.makedirs(dst, exist_ok=True)
            shutil.copy2(p, os.path.join(dst, rel))
            n += 1
        if n >= 25:
            break
    return n


def main():
    # 任务全集：交接任务单 ∪ 数据盘目录 ∪ 现有集群
    ids = set()
    for f in glob.glob(os.path.join(ORDERS, "任务-*.md")):
        m = re.match(r"任务-(\d{3})-", os.path.basename(f))
        if m:
            ids.add(m.group(1))
    for d in os.listdir(DATA):
        m = re.match(r"_wb_(\d{3})$", d)
        if m:
            ids.add(m.group(1))
    for d in os.listdir(TASKDIR):
        if re.match(r"^\d{3}$", d):
            ids.add(d)
    ids = sorted(ids)

    added, src_added, out_added = [], 0, 0
    for tid in ids:
        tdir = os.path.join(TASKDIR, tid)
        os.makedirs(tdir, exist_ok=True)
        cdir = os.path.join(tdir, "code")
        title, summ = read_meta(tid)

        # 源码：已有则不动；否则按前缀从主项目取
        if not os.path.isdir(cdir):
            pref = PREFIX.get(tid, [])
            got = []
            for p in pref:
                for f in glob.glob(os.path.join(SRC_ANA, p + "*.py")):
                    got.append(f)
            if not got:
                # 数据盘任务目录里偶尔有一次性检查脚本
                ddir = os.path.join(DATA, f"_wb_{tid}")
                if os.path.isdir(ddir):
                    got = [os.path.join(ddir, f) for f in os.listdir(ddir)
                           if f.endswith(".py") and not f.startswith("_")]
            if got:
                os.makedirs(cdir, exist_ok=True)
                for f in got:
                    shutil.copy2(f, os.path.join(cdir, os.path.basename(f)))
                src_added += len(got)
                added.append(f"{tid}:源码{len(got)}")

        # paths.py 让 code 目录自包含（有 py 就放）
        if os.path.isdir(cdir) and glob.glob(os.path.join(cdir, "*.py")):
            dst = os.path.join(cdir, "paths.py")
            if not os.path.exists(dst):
                shutil.copy2(PATHS, dst)

        # 产物：已有 out 则不动
        odir = os.path.join(tdir, "out")
        if not os.path.isdir(odir):
            n = copy_out(tid, odir)
            if n:
                out_added += n
                added.append(f"{tid}:产物{n}")

        # 每个任务一份 README
        lines = [f"# 任务 {tid}" + (f" · {title}" if title else ""), ""]
        if summ:
            lines += [f"> {summ}", ""]
        lines += ["## 本目录有什么", ""]
        np = len(glob.glob(os.path.join(cdir, "*.py"))) if os.path.isdir(cdir) else 0
        no = sum(len(f) for _, _, f in os.walk(odir)) if os.path.isdir(odir) else 0
        lines.append(f"- `code/` {np} 个脚本" if np else "- `code/` 无本任务独有脚本（该任务的逻辑已并入其它模块或当时只做讨论/验证）")
        lines.append(f"- `out/` {no} 个小产物（表、图、配置；单个 ≤1 MB）" if no else "- `out/` 无产物")
        lines += ["", "## 怎么找完整资料", "",
                  f"- 任务单与结论：项目内 `交接/任务单与结果/任务-{tid}-*.md`（不进仓库）",
                  f"- 原始数据：`PINGPONG_DATA/_wb_{tid}/`（不在仓库里）"]
        if np:
            lines += ["", "## 运行前提", "",
                      "`code/` 里的脚本默认从 `paths.py` 读数据根目录。设 `PINGPONG_DATA` 指向你自己的数据目录即可；不设时 Windows 用 `" + DATA_ROOT + "`，Linux 用 `/srv/pingpong/data`。",
                      "脚本多为当时的一次性研究代码，路径常量、依赖与输入格式请先看文件头注释。"]
        lines.append("")
        io.open(os.path.join(tdir, "README.md"), "w", encoding="utf-8").write("\n".join(lines))

    print("任务总数", len(ids))
    print("新增源码", src_added, "新增产物", out_added)
    print("补内容", "; ".join(added[:30]))


if __name__ == "__main__":
    main()
