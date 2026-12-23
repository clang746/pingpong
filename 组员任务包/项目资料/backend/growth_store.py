#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成长记录的计算和写库 —— **全平台只有这一份**(任务 7,2026-09-19)。

## 为什么要收成一份

以前同一套逻辑有三份:worker.process_one(新视频处理完)、self_pick.save_growth
(上传者选了"这是我")、backfill_growth.py(批量重算)。三份各自读人工标注、
调 video_report、按上传周归档、写两张表 —— 以后改算法漏改一处,
三边就悄悄算出不同的数(和标注台骨架绘制的两份拷贝是同一种隐患)。

更要命的是**只有 self_pick 那份认"我"**:选过"这是我"的视频一旦被 worker
重新处理、或者有人跑一遍 backfill,成长记录就被自动骨架覆盖回去,
本人的选择悄悄失效,谁都看不出来。

## 规矩

- 算成长**只调这里的 save()**,别在别处再写一份 video_report + save_growth
- 用哪副骨架**只问 self_pick.growth_source** —— "我"生效没生效以它的当前状态为准,
  这里不另写判断
- 收成一份是重构,不改任何计算结果(2026-09-19 用旧代码逐项对比过)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import db as D


def compute(con, v, auto_dir=None):
    """算这段视频的成长数据,不写库。→ (rep, 周, 用的骨架目录, 是不是"我"的骨架)

    auto_dir:系统自动挑的那副单人骨架在哪。worker 刚处理完时传它的输出目录
    (那时 v 这一行可能还没有 work_dir);不传就按 v 的 work_dir。
    """
    import growth_metrics as GM
    import self_pick as SP
    src, is_me = SP.growth_source(con, v, auto_dir)
    if src is None:
        # "我"没生效,自动挑的那个人又是工作人员排除的:这段不该计入(以工作人员为准)
        return None, GM.week_key(v["uploaded_at"]), None, False
    # 人工标注优先:标注台里标过的拍是真值,模型只补没标过的。
    # (刚上传的视频通常一条都没有,那就全靠模型 —— 也没关系,
    #  模型没把握的拍不会进统计,见 stroke_technique。)
    # 只留"成长源那个人"的标注:另一个人的动作不能算到上传者头上。
    # is_me(用 me/K 骨架)时只要 K 就是"我";否则只要 NULL(旧标注算自动的人),
    # 以及解析到 wd 的 K(K 就是系统自动挑的人)。真库有上传者的视频上 0 条标注,不改任何现有记录。
    import label_person as LP
    me_track = D.current_self_pick(con, v["id"]) if is_me else None
    ov = {} if is_me else LP.auto_overlap(SP.work_dir(v))
    human = []
    for r in con.execute(
            "SELECT t_sec, technique, track_id FROM labels"
            " WHERE video_id=? AND deleted_at IS NULL", (v["id"],)).fetchall():
        tid = (r["track_id"] if "track_id" in r.keys() else None)
        if tid is None:
            if not is_me:
                human.append((r["t_sec"], r["technique"]))
        elif is_me:
            if me_track is not None and int(tid) == int(me_track):
                human.append((r["t_sec"], r["technique"]))
        elif ov.get(int(tid), 0.0) >= SP.SAME_FRAC:
            human.append((r["t_sec"], r["technique"]))
    rep = GM.video_report(src, human=human, view=v["view_hint"] or None)
    return rep, GM.week_key(v["uploaded_at"]), src, is_me


def save(con, v, auto_dir=None, write=True):
    """算并写这段视频的成长记录。→ (rep, 周, 分技术写了几个);算不出时 rep 为 None

    **只算有上传者的视频。** 网上爬来的素材不属于任何人的训练记录,
    混进去会让曲线变成"全站平均",而用户以为那是自己的。

    算不出就**不写**(不是写 0):写一行空值进去,聚合时 n 被撑大而均值不变,
    那一周的可信度就被高估了。两种例外要**清掉**这段的记录,不能留着别人的
    数据冒充上传者的(界面上 self_pick.state 照实说):
      - 按"我"的骨架算不出(他在这段里挥拍太少/太短)
      - 这段不该计入:"我"没生效,而自动挑的人是工作人员排除的

    write=False 只算不写(backfill_growth --dry 用)。
    """
    if not v["uploader_id"]:
        return None, None, 0
    rep, wk, src, is_me = compute(con, v, auto_dir)
    if not rep or not wk:
        if (is_me or src is None) and write:
            D.clear_growth(con, v["id"])
        return None, wk, 0
    if not write:
        return rep, wk, len(rep["techniques"])
    D.save_growth(con, v["id"], v["uploader_id"], wk, rep["metrics"])
    n_t = D.save_growth_tech(con, v["id"], v["uploader_id"], wk, rep["techniques"])
    return rep, wk, n_t
