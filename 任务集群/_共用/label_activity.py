# -*- coding: utf-8 -*-
"""谁在标?一条命令看组员有没有干活。

    python analysis/label_activity.py          # 看全部
    python analysis/label_activity.py --days 7 # 只看最近 7 天

为什么要单独一个脚本:`/api/status` 只报"总共有多少条",回答不了
"这几天有没有人来过"。这里直接查库,把**注册 / 登录 / 标注 / 标完了**
四件事分开看 —— 组员卡在哪一步一眼能看出来(比如注册了没登录、
登录了没标注、标了没点"标完了")。
"""
import argparse
import os
import sqlite3
import time
from paths import DATA_ROOT

DB = os.environ.get("PINGPONG_DB") or DATA_ROOT + "/platform\pingpong.db"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=0, help="只看最近 N 天(0=全部)")
    a = ap.parse_args()
    since = ""
    if a.days:
        since = time.strftime("%Y-%m-%d %H:%M:%S",
                              time.localtime(time.time() - a.days * 86400))

    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row

    def q(sql, args=()):
        return con.execute(sql, args).fetchall()

    print("现在:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print("库:", DB)

    print("\n== 注册（有人来注册吗）==")
    rows = q("SELECT id,username,role,created_at FROM users ORDER BY id")
    for r in rows:
        print("  #%-2d %-10s %-9s %s" % (r["id"], r["username"], r["role"],
                                         r["created_at"]))
    print("  合计 %d 人；最近一个: %s" % (len(rows), rows[-1]["created_at"]))

    print("\n== 工作人员申请（注册后的下一步）==")
    rows = q("""SELECT r.created_at, r.status, u.username, r.reason
                FROM role_requests r LEFT JOIN users u ON u.id=r.user_id
                ORDER BY r.id DESC LIMIT 8""")
    for r in rows:
        print("  %s  %-8s %-4s  %s" % (r["created_at"], r["username"] or "-",
                                        r["status"], (r["reason"] or "")[:24]))
    if not rows:
        print("  （一条都没有）")

    print("\n== 登录（真进过平台吗）==")
    sql = """SELECT u.username, COUNT(*) n, MAX(s.created_at) last
             FROM sessions s LEFT JOIN users u ON u.id=s.user_id
             GROUP BY s.user_id ORDER BY last DESC"""
    for r in q(sql):
        print("  %-10s %3d 次  最后一次 %s" % (r["username"] or "-", r["n"], r["last"]))

    print("\n== 标注（真标了东西吗）==")
    where, args = ("WHERE l.deleted_at IS NULL", ())
    if since:
        where += " AND l.created_at >= ?"
        args = (since,)
    rows = q("""SELECT u.username, COUNT(*) n, MAX(l.created_at) last,
                       COUNT(DISTINCT l.video_id) vids
                FROM labels l LEFT JOIN users u ON u.id=l.labeler_id
                %s GROUP BY l.labeler_id ORDER BY last DESC""" % where, args)
    if not rows:
        print("  （这个区间里一条都没有）")
    for r in rows:
        print("  %-10s %4d 条 / %2d 段  最后一次 %s"
              % (r["username"] or "(无主)", r["n"], r["vids"], r["last"]))

    print("\n== 按天（有标注的日子才列）==")
    rows = q("""SELECT substr(created_at,1,10) d, COUNT(*) n,
                       COUNT(DISTINCT labeler_id) who
                FROM labels WHERE deleted_at IS NULL
                GROUP BY d ORDER BY d DESC LIMIT 14""")
    for r in rows:
        print("  %s  %4d 条  %d 人" % (r["d"], r["n"], r["who"]))

    print("\n== 标完了（按过「这个视频标完了」的）==")
    n = q("SELECT COUNT(*) c FROM videos WHERE label_status='done'")[0]["c"]
    print("  标完的视频: %d 段" % n)
    for r in q("""SELECT at, action, video_id, user_id FROM label_done_log
                  ORDER BY id DESC LIMIT 5"""):
        print("  %s  %-8s 视频 %s 用户 %s" % (r["at"], r["action"],
                                              r["video_id"], r["user_id"]))

    print("\n== 这段视频正被谁占着 ==")
    rows = q("SELECT video_id,username,locked_at,expires_at FROM label_locks")
    for r in rows:
        print("  视频 %s  %s  %s → %s" % (r["video_id"], r["username"],
                                          r["locked_at"], r["expires_at"]))
    if not rows:
        print("  （没人占）")


if __name__ == "__main__":
    main()
