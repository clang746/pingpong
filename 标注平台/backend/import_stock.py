#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把盘上剪好、但从没进平台的片段导进平台。

## 为什么要单独写

采集通道被平台反爬挡住(2026-09-20),新素材短期进不来。但试验库的
`condensed/` 里还躺着一批**早就下好也剪好、却从没进平台**的片段 ——
这是现在唯一不依赖外部决定就能推进的素材。

## 两件必须做对的事

**一、同一个机位只能导一版。**

判据每改一轮就重跑一遍回归集,于是同一段素材躺着好几个版本
(`ok_`、`v2_` ... `v9_` 前缀)。实测:`0-BAugiIQvI` 的 cam2 有 v4 和 v6 两版,
`KdxhX2PQdmk` 有 `condensed_` 和 `v2_` 两版。

**内容指纹去重拦不住这个** —— 不同判据剪出来的内容本来就不一样,
指纹自然不同,两版都会被收进去,平台里就是同一段素材的两份。
所以按 (源视频, 机位) 分组,每组只取一个。

取哪个:**按文件修改时间取最新的**。理由是判据一路在改,新的经过了
更多轮回归验证。但这个理由**不是铁的**(有几次改动是拿精度换召回),
所以凡是多版本的,都在报告里列出来、说明选了哪个,**人能推翻**。

**二、场次要按源视频算,不是按机位算。**

`web_<源id>_cam3` 这种命名里,同一段源视频裁出的多路机位,
`session_key` 每路一个 —— 但它们是**同一个拍摄场合**。
`db.session_group()` 就是干这个的,回报时必须用它,
否则场次数会虚高好几倍(平台首页之前就把 136 显示成了 208)。

用法:
    python backend/import_stock.py            # 只看要导什么,不动库
    python backend/import_stock.py --go       # 真的导
"""

import argparse
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))


def cam_of(name):
    m = re.search(r"_cam(\d+)", name)
    return m.group(1) if m else ""


def pick(files, cd):
    """每个 (源, 机位) 只留一个 —— 按修改时间取最新。

    → (选中的, [(机位, [落选的...])])
    """
    from stock_report import src_of
    by = {}
    for f in files:
        by.setdefault((src_of(f), cam_of(f)), []).append(f)
    chosen, dropped = [], []
    for key, v in by.items():
        v.sort(key=lambda f: os.path.getmtime(os.path.join(cd, f)), reverse=True)
        chosen.append(v[0])
        if len(v) > 1:
            dropped.append((key, v[0], v[1:]))
    return sorted(chosen), dropped


def main():
    ap = argparse.ArgumentParser(description="把盘上剪好的片段导进平台")
    ap.add_argument("--go", action="store_true", help="真的写库(默认只看)")
    a = ap.parse_args()

    import db as D
    import import_trial as IT
    import intake
    from stock_report import src_of

    CD = os.path.join(os.path.dirname(IT.TRIAL_MEDIA), "condensed")
    con = D.init()
    inplat = {r["orig_name"] for r in con.execute("SELECT orig_name FROM videos")}

    # 哪些源该导:直接用 stock_report 的口径,不另写一份 ——
    # 两处口径一旦分叉,报告和实际导入的就对不上了。
    import json
    verdict = {}
    try:
        for it in json.load(open(os.path.join(HERE, "..", "analysis",
                                              "clip_regression.json"),
                                 encoding="utf-8")):
            verdict[os.path.splitext(os.path.basename(it["path"]))[0]] = \
                it.get("verdict", "")
    except Exception:
        pass

    all_files = [f for f in os.listdir(CD)
                 if f.lower().endswith(".mp4") and not f.startswith("_")]
    by_src = {}
    for f in all_files:
        s = src_of(f)
        if not s or s == "smoke":
            continue
        d = by_src.setdefault(s, {"cuts": [], "in": 0})
        d["cuts"].append(f)
        if f in inplat:
            d["in"] += 1

    todo = []
    for s, d in by_src.items():
        if d["in"]:
            continue                      # 人已经取过这个源了
        if verdict.get(s) == "坏":
            continue                      # 回归集判定为坏,保持排除
        todo += d["cuts"]

    chosen, dropped = pick(todo, CD)
    srcs = sorted({src_of(f) for f in chosen})

    print("要导 %d 段,来自 **%d 个场次**(= 源视频数,不是机位数)"
          % (len(chosen), len(srcs)))
    print()
    if dropped:
        print("**同一机位有多个版本,各只取了一个**(按修改时间取最新):")
        for (s, cam), keep, drop in dropped:
            print("   %s cam%s:取 %s,没取 %s"
                  % (s, cam or "?", keep, "、".join(drop)))
        print("   理由:判据一路在改,新的经过更多轮回归验证。")
        print("   **这个理由不是铁的**(有几次改动是拿精度换召回),要换随时可改。")
        print()
    for s in srcs:
        fs = [f for f in chosen if src_of(f) == s]
        print("   %-14s %d 个机位:%s" % (s, len(fs),
                                        " ".join(cam_of(f) or "-" for f in fs)))
    if not a.go:
        print()
        print("这是预览,没有动库。加 --go 才真的导。")
        return 0

    print()
    n_new = n_dup = n_rej = 0
    # **场次要按"真收进来了的"算,不是按"打算导的"算。**
    # 第一版拿 chosen(预备导入的 18 段)去数源视频,报了 5 个场次;
    # 实际 aRaUgqpV9uQ 两段全是内容重复,一段都没进去 —— 它不是新场次。
    # 这类"拿意图当结果"的虚报,正是这个项目反复犯的那种。
    new_sess = set()
    os.makedirs(D.UPLOAD_DIR, exist_ok=True)
    for f in chosen:
        src = os.path.join(CD, f)
        s = src_of(f)
        cam = cam_of(f)
        # **统一成 web_<源id>_cam<N>**,和既有素材一个命名规矩 ——
        # `db.session_group()` 靠 `_camN` 后缀把多机位归到一个场次,
        # 名字里要是留着 `v9_` 之类的版本前缀,同一个源会被算成不同场次。
        sess = "web_%s%s" % (s, ("_cam" + cam) if cam else "")
        dst = os.path.join(D.UPLOAD_DIR, "ok_%s%s.mp4"
                           % (s, ("_cam" + cam) if cam else ""))
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
        ok, why, checks, meta = intake.check(dst)
        row, is_new = D.add_video(con, os.path.basename(dst), dst,
                                  uploader_id=None, session_key=sess,
                                  view_hint=None, meta=meta)
        if not is_new:
            # 内容指纹撞上了 = 平台里已经有一模一样的,别留副本占地方
            try:
                if os.path.abspath(dst) != os.path.abspath(row["stored_path"]):
                    os.remove(dst)
            except OSError:
                pass
            n_dup += 1
            print("   [重复] %s(和平台里 #%d 内容相同)" % (f, row["id"]))
            continue
        for c in checks:
            D.add_check(con, row["id"], c["name"], c["passed"], c["detail"])
        D.set_status(con, row["id"], "accepted" if ok else "rejected", why)
        if ok:
            n_new += 1
            new_sess.add(D.session_group(sess))
            print("   [收下] %-34s -> #%d  %s" % (f, row["id"], sess))
        else:
            n_rej += 1
            print("   [不合格] %-30s %s" % (f, why[:44]))
    print()
    print("新收 %d 段 | 内容重复 %d 段 | 质检不合格 %d 段" % (n_new, n_dup, n_rej))
    if n_new:
        print("**新增场次 %d 个**(按 db.session_group 算,同源多机位算一个):"
              % len(new_sess))
        for g in sorted(new_sess):
            print("   %s" % g)
        miss = sorted({("web_" + src_of(f)) for f in chosen}) 
        miss = [m for m in miss if m not in new_sess]
        if miss:
            print("没成为新场次的(该源的片段全是内容重复):%s" % "、".join(miss))
        print("接下来要跑姿态分析才能标注:")
        print("   python backend/worker.py --device cuda")
        print("   (worker 自己会拿 gpu_lock,拿不到会等)")
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
