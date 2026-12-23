#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把库里已有的重复标注按"以新的为准"收拾一遍。

## 为什么

用户 2026-09-19 定的规矩:"如果有重复的标注以新的为准"。从那以后存标注时
db.add_label_replacing 会自动替换同一拍的旧标注;但**规矩定下之前**库里
已经攒了一批重复 —— #4 的 10.17s 存了 22 条一样的、#31 的 13.23s 18 条
(09-01 标注台卡住看不到保存成功,组员反复点;那个 bug 09-04 才修),
#19 的 10.0s 两条技术还互相矛盾。

## 怎么收拾

**按"这条规矩一直都在"重放一遍**:按写入先后(id 升序)逐条过,每条新的
替换同一视频里 DUP_TOL 秒内还生效的旧的 —— 和现在保存时的规矩一模一样,
不另起一套口径。

被替换的**不硬删**:软删 + superseded_by = 替换它的那条,在回收站里能恢复。
技术或规范度前后不一致的组**单独列出来** —— 那是真正会改变训练标签的地方,
不能和"同一条点了 22 次"混在一起静默处理。

## 用法

    python backend/dedupe_labels.py            # 只看,不改库
    python backend/dedupe_labels.py --apply    # 先自动备份,再改
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import db as D


def plan(con, tol):
    """按写入先后重放"以新为准"。→ [(最终留下的行, [它先后替换掉的旧行]), ...]

    一串接力替换(A 被 B 替换、B 又被 C 替换)合并成一组:留 C,替换 A、B。
    只看生效中的标注,不改库。
    """
    rows = con.execute(
        "SELECT id, video_id, t_sec, technique, quality, labeler_id, created_at,"
        " COALESCE(source,'manual') src FROM labels WHERE deleted_at IS NULL"
        " ORDER BY id").fetchall()
    active = {}                     # video_id -> [生效中的行]
    took = {}                       # 行 id -> 它(接力)替换掉的旧行
    for r in rows:
        live = active.setdefault(r["video_id"], [])
        old = [x for x in live if abs(x["t_sec"] - r["t_sec"]) < tol]
        if old:
            gone = {x["id"] for x in old}
            took[r["id"]] = [y for x in old for y in [x] + took.pop(x["id"], [])]
            active[r["video_id"]] = [x for x in live if x["id"] not in gone]
        active[r["video_id"]].append(r)
    byid = {r["id"]: r for r in rows}
    return [(byid[k], v) for k, v in sorted(took.items())]


def _desc(r, users):
    return "#%d %.2fs %s/%s %s %s" % (
        r["id"], r["t_sec"], r["technique"] or "(无技术)", r["quality"] or "(无)",
        users.get(r["labeler_id"], "迁移数据"), r["created_at"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true", help="真的改库(先自动备份)")
    ap.add_argument("--tol", type=float, default=0.01,
                    help="多近算同一条(秒)。默认 0.01 = 时间点完全一样才算。"
                         "历史数据别用 0.25:时间点不同的一串里留最新那条,"
                         "等于把击球时刻挪走(见文件头)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    con = D.connect()
    users = {r["id"]: r["username"] for r in con.execute("SELECT id, username FROM users")}
    p = plan(con, a.tol)
    n_old = sum(len(o) for _, o in p)
    print("库:", D.DB_PATH)
    print("按「以新为准」重放:%d 处,共替换掉 %d 条旧标注(时间差 < %.2f 秒算同一条)"
          % (len(p), n_old, a.tol))
    conflict = [(n, o) for n, o in p
                if any((x["technique"] or "", x["quality"] or "")
                       != (n["technique"] or "", n["quality"] or "") for x in o)]
    print()
    print("**新旧内容不一样的**(技术或规范度变了,会影响训练标签)%d 处:" % len(conflict))
    for n, o in conflict:
        print("  视频 #%d" % n["video_id"])
        print("    留下  " + _desc(n, users))
        for x in o:
            print("    替换  " + _desc(x, users))
    print()
    cids = {n["id"] for n, _ in conflict}
    print("内容一样、只是重复存了的 %d 处:" % (len(p) - len(conflict)))
    for n, o in p:
        if n["id"] in cids:
            continue
        print("  视频 #%-4d 留 #%d(%.2fs %s),替换 %d 条:%s"
              % (n["video_id"], n["id"], n["t_sec"], n["technique"] or "",
                 len(o), ",".join("#%d" % x["id"] for x in o)))
    if a.tol < D.DUP_TOL:
        near = [(n, o) for n, o in plan(con, D.DUP_TOL)
                if any(abs(x["t_sec"] - n["t_sec"]) >= a.tol for x in o)]
        print()
        print("**时间点不同、但挨得很近的(< %.2f 秒)%d 处 —— 不自动处理,要人定**:"
              % (D.DUP_TOL, len(near)))
        print("  (以新为准会留时间最晚写入的那条,等于把击球时刻挪到那里)")
        for n, o in near:
            print("  视频 #%-4d " % n["video_id"] + "、".join(
                _desc(x, users) for x in sorted(o + [n], key=lambda y: y["id"])))
    if not a.apply:
        print()
        print("只是预览,库没动。加 --apply 才执行(会先备份)。")
        return 0
    if not p:
        print("没有要替换的。")
        return 0
    bk = D.backup("去重前")
    print()
    print("已备份:", bk)
    t = D.now()
    with con:
        for n, o in p:
            for x in o:
                con.execute("UPDATE labels SET deleted_at=?, deleted_by=NULL,"
                            " superseded_by=? WHERE id=? AND deleted_at IS NULL",
                            (t, n["id"], x["id"]))
    left = plan(con, a.tol)
    print("已执行:替换 %d 条(软删,回收站里能恢复,superseded_by 记着替换它的那条)。"
          "重放后剩余重复:%d 处" % (n_old, len(left)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
