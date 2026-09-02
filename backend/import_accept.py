#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把筛选通过的网络素材**正式收进主库**。

## 这是隔离试验台唯一通向主库的一步,而且必须由人显式执行

`import_trial.py` 只回答"能不能用",不产生训练数据。
`shot_split.py` 把可用部分剪出来,产物仍在隔离目录里。
只有跑这个脚本,东西才会进主库 —— 这样"要不要收"始终是人的决定,
不会因为自动流程跑着跑着就把一堆来路不明的素材混进训练集。

## 一个必须做对的细节:场次名

后端统计场次是 `COUNT(DISTINCT COALESCE(session_key, 'v'||id))`,
**场次是分组评估的单位**。同一个源视频里的不同机位如果共用一个场次名,
就等于人为制造"一个场次混了多个机位" —— 那是本项目所有失败实验的根因。

`shot_split.condense()` 已经按机位拆成了 `..._cam1.mp4` / `..._cam2.mp4`,
这里就按文件名给**每个机位一个独立的场次名**:

    web_<视频ID>_cam<N>

## 用法

    python backend/import_accept.py --list          # 看有哪些待收
    python backend/import_accept.py --dry-run       # 预演,不写库
    python backend/import_accept.py --accept 全部    # 真的收
    python backend/import_accept.py --accept ok_XcS7ol2GP10_cam1.mp4
"""
import argparse
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))

import db as D
import import_trial as IT


def candidates():
    """隔离目录里已剪好、等着收的片段。"""
    d = os.path.join(IT.TRIAL_ROOT, "condensed")
    if not os.path.isdir(d):
        return []
    out = []
    for f in sorted(os.listdir(d)):
        if f.startswith("ok_") and f.endswith(".mp4"):
            out.append(os.path.join(d, f))
    return out


def session_of(fname):
    """由文件名定场次名。每个机位一个,绝不合并。"""
    stem = os.path.splitext(os.path.basename(fname))[0]
    stem = re.sub(r"^ok_", "", stem)
    return "web_" + stem


def source_url(con_trial, fname):
    """回溯这个片段是从哪个地址来的 —— 出了问题要能找到源头。"""
    stem = re.sub(r"^ok_", "", os.path.splitext(os.path.basename(fname))[0])
    stem = re.sub(r"_cam\d+$", "", stem)
    row = con_trial.execute(
        "SELECT url, title FROM candidates WHERE local_path LIKE ?",
        ("%" + stem + "%",)).fetchone()
    return (row["url"], row["title"]) if row else ("", "")


def main():
    ap = argparse.ArgumentParser(description="把筛好的网络素材收进主库")
    ap.add_argument("--list", action="store_true", help="只看有哪些待收")
    ap.add_argument("--dry-run", action="store_true", help="预演,不写库")
    ap.add_argument("--accept", nargs="*", help="收哪些(文件名);写 全部 收全部")
    ap.add_argument("--uploader", default="", help="记到哪个账号名下(可留空)")
    a = ap.parse_args()

    cands = candidates()
    con_t = IT.tdb()
    if not cands:
        print("隔离目录里还没有剪好的片段。")
        print("先跑筛选:python backend/import_trial.py --file urls.txt --download-only")
        print("再跑剪辑(见 待办队列.md 第 3 项)")
        return 0

    con = D.init()
    print("待收 %d 个片段(每个 = 一个独立拍摄场次):" % len(cands))
    for p in cands:
        url, title = source_url(con_t, p)
        mb = os.path.getsize(p) / 1048576
        print("   %-40s %6.1f MB  场次=%s" %
              (os.path.basename(p)[:40], mb, session_of(p)))
        if title:
            print("        来源:%s" % title[:60])
    if a.list or not a.accept:
        print()
        print("确认无误后:python backend/import_accept.py --accept 全部")
        return 0

    want = set(a.accept)
    take = cands if "全部" in want else [
        p for p in cands if os.path.basename(p) in want]
    if not take:
        print("没有匹配的文件名。")
        return 1

    uid = None
    if a.uploader:
        r = con.execute("SELECT id FROM users WHERE username=?",
                        (a.uploader,)).fetchone()
        uid = r["id"] if r else None
        if uid is None:
            print("没有这个账号:", a.uploader)
            return 1

    print()
    n_new = n_dup = 0
    for p in take:
        sess = session_of(p)
        if a.dry_run:
            print("  [预演] 会收 %s -> 场次 %s" % (os.path.basename(p), sess))
            continue
        os.makedirs(D.UPLOAD_DIR, exist_ok=True)
        dst = os.path.join(D.UPLOAD_DIR, os.path.basename(p))
        if not os.path.exists(dst):
            shutil.copy2(p, dst)
        # 走和正式上传完全一样的入库(含按内容判重)
        import intake
        ok, why, checks, meta = intake.check(dst)
        row, is_new = D.add_video(con, os.path.basename(p), dst,
                                  uploader_id=uid, session_key=sess,
                                  view_hint=None, meta=meta)
        if not is_new:
            n_dup += 1
            print("  重复,跳过:%s" % os.path.basename(p))
            os.remove(dst)
            continue
        for c in checks:
            D.add_check(con, row["id"], c["name"], c["passed"], c["detail"])
        D.set_status(con, row["id"], "accepted" if ok else "rejected", why)
        n_new += 1
        print("  收下 #%d %s  场次=%s  %s" %
              (row["id"], os.path.basename(p)[:34], sess,
               "待处理" if ok else ("质检未过:" + str(why)[:40])))
    print()
    if a.dry_run:
        print("这是预演,没有写库。去掉 --dry-run 才会真的收。")
    else:
        print("收下 %d 个新片段(%d 个重复已跳过)。" % (n_new, n_dup))
        print("它们已进入处理队列,worker 会自动跑骨架。")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
