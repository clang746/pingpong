#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""命令行后路 —— 只在**进不去网页**的时候用。

## 这个文件取代了谁

前身是 `grant.py`(2026-08-31 废弃)。那是账号体系做出来之前的临时办法:
给人发一串令牌,**不设密码**。现在注册、登录、改密码、审批都在网页上,
它那套发令牌的做法已经没有用武之地,而且会造出"没有密码的账号"
(`刘文畅` 就是这么来的,只能靠管理员补救)。

## 那为什么不直接删掉

有一种情况网页救不了自己:**管理员忘了密码**。没有任何页面能让你在
登录不进去的前提下改管理员密码 —— 那本来就该是登录后才能做的事。
所以留一条只有能摸到这台机器的人才能走的后路。

## 用法

    python backend/admin_cli.py --list
    python backend/admin_cli.py --passwd admin          # 重设密码(会提示输入)
    python backend/admin_cli.py --role 张三 annotator   # 直接改身份
"""
import argparse
import getpass
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db as D

ROLE_CN = {"uploader": "普通用户", "annotator": "工作人员", "admin": "管理员"}


def cmd_list(con):
    rows = con.execute(
        "SELECT u.username, u.role, u.created_at, u.pw_hash,"
        " (SELECT COUNT(*) FROM labels l WHERE l.labeler_id=u.id) n"
        " FROM users u ORDER BY u.id").fetchall()
    if not rows:
        print("库里还没有账号。")
        return
    print("%-14s %-10s %-8s %-8s %s" % ("用户名", "身份", "有密码", "标注数", "注册时间"))
    for r in rows:
        print("%-14s %-10s %-8s %-8d %s"
              % (r["username"], ROLE_CN.get(r["role"], r["role"]),
                 "是" if r["pw_hash"] else "否(!)", r["n"], r["created_at"]))
    if any(not r["pw_hash"] for r in rows):
        print("\n注意:标 否(!) 的账号没有密码,本人登录不了。"
              "用 --passwd <用户名> 给它设一个,再把密码交给本人。")


def cmd_passwd(con, username):
    u = con.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
    if not u:
        print("没有这个账号:", username)
        return 1
    pw = getpass.getpass("给 %s 设新密码(输入时不显示): " % username)
    if len(pw) < 6:
        print("密码至少 6 位,没有改。")
        return 1
    if pw != getpass.getpass("再输一遍: "):
        print("两次不一致,没有改。")
        return 1
    D.set_password(con, username, pw)
    # 改密码就把该用户所有登录状态踢掉:密码是因为可能泄露才改的,
    # 只改密码不踢会话等于没改。
    n = con.execute("DELETE FROM sessions WHERE user_id=?", (u["id"],)).rowcount
    con.commit()
    print("已改。顺带让 %d 个已登录的设备重新登录。" % n)
    return 0


def cmd_role(con, username, role):
    if role not in ROLE_CN:
        print("身份只能是:", " / ".join(ROLE_CN)); return 1
    u = con.execute("SELECT id, role FROM users WHERE username=?", (username,)).fetchone()
    if not u:
        print("没有这个账号:", username); return 1
    if u["role"] == "admin" and role != "admin":
        n = con.execute("SELECT COUNT(*) c FROM users WHERE role='admin'").fetchone()["c"]
        if n <= 1:
            print("这是最后一个管理员,降权之后就没人能审批了。没有改。")
            return 1
    con.execute("UPDATE users SET role=? WHERE username=?", (role, username))
    con.commit()
    print("%s: %s -> %s" % (username, ROLE_CN.get(u["role"], u["role"]), ROLE_CN[role]))
    return 0


def main():
    ap = argparse.ArgumentParser(description="账号命令行后路(网页进不去时用)")
    ap.add_argument("--list", action="store_true", help="列出所有账号")
    ap.add_argument("--passwd", metavar="用户名", help="重设某人的密码")
    ap.add_argument("--role", nargs=2, metavar=("用户名", "身份"),
                    help="改身份:uploader / annotator / admin")
    a = ap.parse_args()
    con = D.init()
    if a.passwd:
        return cmd_passwd(con, a.passwd)
    if a.role:
        return cmd_role(con, a.role[0], a.role[1])
    cmd_list(con)          # 不给参数就当 --list
    return 0


if __name__ == "__main__":
    sys.exit(main())
