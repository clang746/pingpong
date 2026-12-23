# -*- coding: utf-8 -*-
"""团队这周到底标了多少 —— **只算人手标的**。

## 为什么要单独算

2026-09-24 方向规划会话查库:09-21 上午之后人工标注 0 条、新上传 0 段,
而用户并不知道这三天没人在标。更糟的是,**过去一周库里新增的 147 条
全是脚本补的**(迁移、补导、撞车修正),标注人为空 —— 如果按"新增标注数"
统计,这周看起来很忙,其实一个人都没动。

所以这里测的是**行为**(人有没有在标),不是代理数字(库里行数涨没涨):

- 人工 = `labels.labeler_id` 不为空。脚本写进去的一律 labeler 为空
  (迁移、import_missing_videos、fix_crosslinked_labels 都是这样写的);
- 按**创建时间**算那天干了多少,后来删掉/被替换的也算当天的活,
  但单独列出"其中后来删掉了几条",免得测试数据冒充进展;
- 连续几天一条人工标注都没有,要**显眼地**说出来。

## 谁能看

有人名,只给管理员:`/api/admin/activity`(非管理员 403)和本机的
`status.py`。首页那种谁都能看的地方**不放**。
"""
import collections
import datetime
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

import db as D  # noqa: E402

QUIET_ALERT_DAYS = 2      # 连续这么多天没有人工标注,就要显眼提示


def _day(ts):
    return (ts or "")[:10]


def summary(con, days=7, today=None):
    """→ dict,给 status.py 和管理台共用(同一份数,别两边各算一遍)。"""
    today = today or datetime.date.today()
    start = today - datetime.timedelta(days=days - 1)
    s0 = start.isoformat()

    human = con.execute(
        "SELECT l.id, l.technique, l.created_at, l.deleted_at, l.labeler_id,"
        " u.username, v.session_key, v.id vid"
        " FROM labels l LEFT JOIN users u ON u.id=l.labeler_id"
        " JOIN videos v ON v.id=l.video_id"
        " WHERE l.labeler_id IS NOT NULL").fetchall()
    script_week = con.execute(
        "SELECT COUNT(*) c FROM labels WHERE labeler_id IS NULL"
        " AND created_at >= ?", (s0,)).fetchone()["c"]

    # ---- 每天 ----
    per_day = collections.Counter()
    per_day_del = collections.Counter()
    for r in human:
        d = _day(r["created_at"])
        if d >= s0:
            per_day[d] += 1
            if r["deleted_at"]:
                per_day_del[d] += 1
    daily = []
    for i in range(days):
        d = (start + datetime.timedelta(days=i)).isoformat()
        daily.append({"日期": d, "人工标注": per_day.get(d, 0),
                      "其中后来删掉": per_day_del.get(d, 0)})

    # ---- 连续几天没人标 ----
    last = max((r["created_at"] for r in human), default=None)
    last_who = None
    if last:
        last_who = [r["username"] for r in human if r["created_at"] == last][0]
        last_day = datetime.date.fromisoformat(_day(last))
        quiet = (today - last_day).days
    else:
        quiet = None

    # ---- 按人 ----
    people = {}
    for r in human:
        who = r["username"] or ("用户#%s" % r["labeler_id"])
        p = people.setdefault(who, {"人": who, "这周": 0, "总共": 0,
                                    "仍生效": 0, "最近一次": ""})
        p["总共"] += 1
        if not r["deleted_at"]:
            p["仍生效"] += 1
        if _day(r["created_at"]) >= s0:
            p["这周"] += 1
        if (r["created_at"] or "") > p["最近一次"]:
            p["最近一次"] = r["created_at"]
    # 有账号但一条都没标过的组员也要列出来 —— "零"本身就是信息
    for u in con.execute("SELECT username, role, created_at FROM users"
                         " WHERE role IN ('annotator','admin')"):
        people.setdefault(u["username"], {"人": u["username"], "这周": 0,
                                          "总共": 0, "仍生效": 0,
                                          "最近一次": ""})
    ppl = sorted(people.values(), key=lambda x: (-x["这周"], -x["总共"]))

    # ---- 按技术:这周人工标注带来了哪些新素材(按视频,不再按"场次") ----
    # 用户 2026-11-03:「不按场次计数,按累计时间」「禁止私自认为同一场球
    # 不同机位」—— 不同视频互不相关。所以"这周新增"按**新视频**数(第一次
    # 带该技术标注的时间在一周内),"现在"按 coverage() 的**累计分钟**。
    try:
        from technique_taxonomy import CN2SLUG, SLUG2CN
    except Exception:
        CN2SLUG, SLUG2CN = {}, {}
    first_seen = {}                   # (技术, 视频) -> 最早一条人工生效标注的时间
    for r in human:
        if r["deleted_at"] or not r["technique"]:
            continue
        tech = SLUG2CN.get(CN2SLUG.get(r["technique"]), r["technique"])
        k = (tech, r["vid"])
        if k not in first_seen or r["created_at"] < first_seen[k]:
            first_seen[k] = r["created_at"]
    new_vids = collections.Counter(t for (t, v), ts in first_seen.items()
                                   if _day(ts) >= s0)
    cov = {c["tech"]: c for c in D.coverage(con)}
    techs = []
    for tech in sorted(set(new_vids) | set(cov),
                       key=lambda t: (-new_vids.get(t, 0),
                                      -(cov.get(t) or {}).get("minutes", 0))):
        now = (cov.get(tech) or {}).get("minutes", 0.0)
        techs.append({"技术": tech, "这周新增视频": new_vids.get(tech, 0),
                      "累计分钟": now,
                      "离认证还差": round(max(0.0, D.TARGET_MINUTES - now), 1)})

    done_week = con.execute(
        "SELECT COUNT(*) c FROM label_done_log WHERE at >= ?"
        " AND action='done'", (s0,)).fetchone()["c"] \
        if _has_col(con, "label_done_log", "action") else None

    return {"天数": days, "从": s0, "到": today.isoformat(),
            "每天": daily, "这周人工": sum(per_day.values()),
            "这周脚本写入": script_week,
            "连续没人标的天数": quiet, "最近一条人工标注": last,
            "最近一条是谁": last_who, "提醒门槛天数": QUIET_ALERT_DAYS,
            "该提醒": (quiet is None) or (quiet >= QUIET_ALERT_DAYS),
            "按人": ppl, "按技术": techs, "要几分钟": D.TARGET_MINUTES,
            "这周标完的视频": done_week}


def _has_col(con, table, col):
    try:
        return col in [r[1] for r in con.execute("PRAGMA table_info(%s)" % table)]
    except Exception:
        return False


def text(s):
    """给 status.py 的纯文本版本。→ [行]"""
    out = []
    if s["该提醒"]:
        if s["连续没人标的天数"] is None:
            out.append("  !!! 库里**从来没有**人工标注过(标注人全是空的)")
        else:
            out.append("  !!! 已经连续 %d 天没有任何人工标注"
                       "(上一条是 %s,%s)" % (s["连续没人标的天数"],
                                            s["最近一条人工标注"],
                                            s["最近一条是谁"]))
    out.append("  最近 %d 天人工标注 %d 条;同期脚本写入 %d 条(不算进展)"
               % (s["天数"], s["这周人工"], s["这周脚本写入"]))
    out.append("  每天: " + "  ".join("%s:%d" % (d["日期"][5:], d["人工标注"])
                                     for d in s["每天"]))
    out.append("  按人(这周 / 总共(仍生效)/ 最近一次):")
    for p in s["按人"]:
        out.append("      %-10s %4d / %4d(%d)   %s" % (
            p["人"], p["这周"], p["总共"], p["仍生效"],
            p["最近一次"] or "从来没标过"))
    new = [t for t in s["按技术"] if t["这周新增视频"]]
    if new:
        out.append("  这周新增了素材的技术:")
        for t in new:
            out.append("      %-10s +%d 段视频,累计 %.1f 分钟,离认证还差 %.1f 分钟"
                       % (t["技术"], t["这周新增视频"], t["累计分钟"],
                          t["离认证还差"]))
    else:
        out.append("  这周**没有任何技术**新增素材(认证要累计 %d 分钟)"
                   % s["要几分钟"])
    return out


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    con = D.init()
    print("\n".join(text(summary(con))))
