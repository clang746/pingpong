#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""盘点标注队列:哪些视频按**现在的判据**会被废弃?

## 为什么需要

队列里的视频是**旧判据**剪出来的。抽查 8 个有 6 个不合格
(讲解片、画中画教学、3D 动画),标注人员正在这些上面花时间。

判据这两天改了很多。这个脚本用**整片级的便宜判据**重新过一遍,
标出哪些现在会被直接废弃 —— 不跑姿态估计,所以快。

## 有标注的不能动

重剪会改变时间轴,**已有标注的时间戳会全部错位**。所以分三类:

    没标注 + 会被废弃   -> 可以直接作废/重剪,安全
    有标注 + 会被废弃   -> **只标出来给人看**,怎么处理由人定
    通过                 -> 不动

## 用法

    python analysis/audit_queue.py              # 只看,不改
    python analysis/audit_queue.py --void       # 把"没标注且会被废弃"的标为作废
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))


def main():
    ap = argparse.ArgumentParser(description="盘点标注队列的素材质量")
    ap.add_argument("--void", action="store_true",
                    help="把**毫无争议**的那批标为作废(可撤销)")
    ap.add_argument("--void-below", type=float, default=0.05,
                    help="自动作废只动球飞值低于此值的(默认 0.05,即"
                         "整片一次都没检到)。**门槛附近的绝不自动动手** —— "
                         "已知好素材出现在 0.63,而判据门槛是 0.70")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-web", action="store_true", default=True,
                    help="只查网上来源的(用户上传的不动)")
    a = ap.parse_args()

    import db as D
    import shot_split as S

    # **保险一:回归集里人工判定为"好"的,绝不碰。**
    # 实测差点出事:队列里 ok_SuHCQLyoaQ8_cam2 和 ok_NpiQ5YIebaE_cam2
    # 的整片球飞值都是 0.63(门槛 0.70),会被判"废弃" ——
    # 而这两个正是回归集里人工确认过的好素材(真实击球带解说、单人对回弹板)。
    # 原因:判据是在**原片**上标定的,队列里是**已经剪过的片段**,更短,
    # 球的统计量本来就不一样。判据不能跨着用。
    import json as _json
    safe = set()
    try:
        for it in _json.load(open(os.path.join(HERE, "clip_regression.json"),
                                  encoding="utf-8")):
            if it.get("verdict") == "好":
                safe.add(os.path.splitext(os.path.basename(it["path"]))[0])
    except Exception:
        pass
    if safe:
        print("回归集里 %d 个好素材已列入保护,不会被判废弃" % len(safe))

    con = D.init()
    q = ("SELECT v.id, v.orig_name, v.stored_path, v.duration, v.label_status,"
         " (SELECT COUNT(*) FROM labels l WHERE l.video_id=v.id"
         "  AND l.deleted_at IS NULL) n_lab"
         " FROM videos v WHERE v.status='processed'")
    if a.only_web:
        q += " AND v.session_key LIKE 'web_%'"
    q += " ORDER BY v.duration DESC"
    rows = [r for r in con.execute(q) if r["stored_path"]
            and os.path.exists(r["stored_path"])]
    # **组员按过「标完了」的视频不审、不自动作废。** 用户 2026-09-19 定的规矩:
    # 标好了的视频,平台和判据怎么变都不回头动它。库里也有触发器兜着
    # (自动程序改「标完了」会被 db.set_label_status 拒绝),这里先筛掉,
    # 免得跑到一半报错。
    n_done = sum(1 for r in rows if r["label_status"] == "done")
    rows = [r for r in rows if r["label_status"] != "done"]
    if n_done:
        print("组员已标完的 %d 个视频不审(标好了就不回头动)" % n_done)
    if a.limit:
        rows = rows[:a.limit]
    print("要查 %d 个视频(整片级判据,不跑姿态)" % len(rows))
    print("判据: 渲染零梯度>=%.0f%% | 整片球飞上限<%.2f"
          % (100 * S.ANIM_ZERO_GRAD_MAX, S.BALL_ANY_MIN))
    print()
    print("%-34s %6s %5s %s" % ("视频", "时长", "标注", "结论"))
    print("-" * 76)
    kill_free, kill_labeled, ok = [], [], []
    for r in rows:
        p = r["stored_path"]
        # 保护名单:文件名里含回归集好素材的 id 就跳过
        if any(k in r["orig_name"] for k in safe):
            ok.append(r)
            print("%-34s %5.0fs %5d 通过(回归集保护)"
                  % (r["orig_name"][:34], r["duration"] or 0, r["n_lab"]))
            continue
        why = ""
        try:
            z = S.zero_grad_frac(p)      # 只拿原始量,门槛在这里比
            if z >= S.ANIM_ZERO_GRAD_MAX:
                why = "渲染/动画(零梯度 %.0f%%)" % (100 * z)
            else:
                bmax = S.ball_ever_seen(p)
                # **只报"整片一次都没检到"这一档。**
                # 人工复核过 8 个门槛附近的样本,**4 个是误判**(准确率 50%):
                #   cgdeQllLahE 0.63 连续单人练习、Y4UyPjd5Rjg 0.51 多球训练、
                #   Y0uxtBs3aPw 0.38 两人对打、OWxOQZlbuY8 0.38 少年多球。
                # 后两个机位远,球小到检不出 —— 和女子多球是同一个失败模式。
                # 判据在**原片**上标定,而队列里是**剪过的片段**:间歇已被剪掉,
                # 片段更短,而 ball_ever_seen 固定采 12 个窗口,统计量不够,
                # 最大值系统性偏低。
                if bmax < 0.05:
                    why = "整片一次都没检到球在飞(%.2f)" % bmax
                elif bmax < S.BALL_ANY_MIN:
                    why = ""      # 门槛附近的一律不报,报了也是一半错
        except Exception as e:
            why = ""
            print("%-34s  查不了:%s" % (r["orig_name"][:34], str(e)[:36]))
            continue
        # **结论落库**,不只是打印。原来跑完就没了,标注者在界面上看不到 ——
        # 而批量标注一次能造出几十条标注,动手前多看一眼比事后清理省事。
        # 门槛附近那档已经在上面被置空,所以这里存的只有"毫无争议"的两类。
        try:
            D.set_quality_note(con, r["id"], why)
        except Exception:
            pass          # 落库失败不该影响盘点本身
        tag = "通过"
        if why:
            if r["n_lab"] > 0:
                tag = "**会废弃,但已有 %d 条标注**" % r["n_lab"]
                kill_labeled.append((r, why))
            else:
                tag = "会废弃"
                kill_free.append((r, why))
        else:
            ok.append(r)
        print("%-34s %5.0fs %5d %s %s"
              % (r["orig_name"][:34], r["duration"] or 0, r["n_lab"], tag,
                 ("— " + why) if why else ""))
    print()
    print("=" * 76)
    print("通过 %d | 会废弃且没标注 %d | 会废弃但有标注 %d"
          % (len(ok), len(kill_free), len(kill_labeled)))
    free_s = sum((r["duration"] or 0) for r, _ in kill_free)
    lab_s = sum((r["duration"] or 0) for r, _ in kill_labeled)
    print("可直接清理 %.0f 分钟;需要人工决定的 %.0f 分钟(%d 条标注)"
          % (free_s / 60, lab_s / 60, sum(r["n_lab"] for r, _ in kill_labeled)))
    if kill_labeled:
        print()
        print("**这些有标注,没动**(重剪会让时间戳错位,怎么处理请人定):")
        for r, why in kill_labeled:
            print("   #%-5d %-32s %d 条标注 — %s"
                  % (r["id"], r["orig_name"][:32], r["n_lab"], why))
    # **人工复核过门槛附近的四个,一半是误判**(cgdeQllLahE 是连续单人练习、
    # Y4UyPjd5Rjg 是 254 秒多球训练,都被判"没见过球")。
    # 所以这一档永远不自动处理,而且**列出来时要说明可能是误判**。
    #
    # **只自动处理毫无争议的那批。** 门槛附近的一律只列出来给人看 ——
    # 判据在这批数据上的余量不厚(已知好素材出现在 0.63,门槛 0.70)。
    # **按判据类型分,不是按数值分。**
    # 第一版只按球飞值分档,而"渲染/动画"的理由里根本没有球飞值,
    # 正则取不到就当成 999,结果 5 个毫无争议的动画片被归进"需人工确认"。
    #
    # 两条判据的可信度不一样,要分开看:
    #   渲染/动画   间隔 37 个点(动画 55% vs 实拍最高 18%)   -> 毫无争议
    #   整片没球    余量不厚(好素材出现在 0.63,门槛 0.70)   -> 只信 0.00 那档
    import re as _re
    def _val(w):
        m = _re.search(r"\(([\d.]+)\)", w or "")
        return float(m.group(1)) if m else 999.0
    def _sure(w):
        if "渲染/动画" in (w or ""):
            return True                      # 分得极开,直接信
        return _val(w) < a.void_below        # 球判据只信"一次都没检到"
    sure = [(r, w) for r, w in kill_free if _sure(w)]
    unsure = [(r, w) for r, w in kill_free if not _sure(w)]
    print()
    print("其中毫无争议(球飞 < %.2f)%d 个,门槛附近需人工确认 %d 个"
          % (a.void_below, len(sure), len(unsure)))
    if unsure:
        print("**门槛附近的这些没有自动处理。人工复核过 4 个,一半是误判** ——")
        print("(判据在原片上标定,而队列里是剪过的片段,系统性偏严。抽查后再定):")
        for r, w in sorted(unsure, key=lambda x: -_val(x[1]))[:8]:
            print("   %-34s %5.0fs  %s" % (r["orig_name"][:34],
                                           r["duration"] or 0, w))
    if a.void and sure:
        for r, why in sure:
            D.set_label_status(con, r["id"], "void", "自动盘点:" + why)
        print()
        print("已把 %d 个标为作废(可在标注台回收站撤销)" % len(sure))
    elif sure:
        print()
        print("加 --void 可把这 %d 个毫无争议的标为作废(可撤销)" % len(sure))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
