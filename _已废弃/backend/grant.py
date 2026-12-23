#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
账号与授权 —— 用户要求"标注者须经授权成为工作人员"。

三种角色:
    uploader   任何人。只能上传视频、查自己的质检结果。**不能标注。**
    annotator  **工作人员**。可以进标注台打分。
    admin      可以给别人授权。

令牌只在创建时显示一次(库里存的是 SHA-256,不存明文) ——
所以创建后请立刻复制给对方,丢了只能重新生成。

诚实说明:这是**小团队内部用**的简单令牌鉴权,不是面向公网的账号体系。
真要开放注册,还需要:HTTPS、令牌过期与轮换、失败次数限制、审计日志。
上服务器前请让懂安全的人过一遍,别把它当成生产级认证。

用法:
    python backend/grant.py                 # 交互式
    python backend/grant.py --list
    python backend/grant.py --new 张三 --role annotator
    python backend/grant.py --set 张三 --role annotator
"""
import argparse
import os
import secrets
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db as D

ROLE_CN = {"uploader": "普通用户(只能上传)",
           "annotator": "工作人员(可以标注)",
           "admin": "管理员(可以授权)"}


def show(con):
    rows = con.execute("SELECT username, role, created_at FROM users"
                       " ORDER BY id").fetchall()
    if not rows:
        print("(还没有任何账号)")
        return
    print(f"{'用户名':<16}{'角色':<24}创建时间")
    print("-" * 62)
    for r in rows:
        print(f"{r['username']:<16}{ROLE_CN.get(r['role'], r['role']):<24}"
              f"{r['created_at']}")


def new_user(con, name, role):
    token = secrets.token_urlsafe(24)
    D.create_user(con, name, token, role)
    print("=" * 62)
    print(f"已创建:{name}   角色:{ROLE_CN.get(role, role)}")
    print(f"令牌(只显示这一次,请立刻复制给对方):\n\n    {token}\n")
    print("对方在标注台右上角的输入框里填入这个令牌即可开始标注。")
    print("=" * 62)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="账号与授权")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--new", metavar="用户名")
    ap.add_argument("--set", metavar="用户名")
    ap.add_argument("--role", default="annotator",
                    choices=["uploader", "annotator", "admin"])
    args = ap.parse_args()
    con = D.init()

    if args.list:
        show(con)
        return
    if args.new:
        new_user(con, args.new, args.role)
        return
    if args.set:
        D.set_role(con, args.set, args.role)
        print(f"{args.set} 的角色已设为 {ROLE_CN.get(args.role, args.role)}")
        return

    # 交互式
    print("=" * 62)
    print("账号与授权")
    print("=" * 62)
    show(con)
    print("\n1) 新建工作人员(生成令牌)")
    print("2) 把已有用户提升为工作人员")
    print("3) 撤销工作人员权限(降为普通用户)")
    print("回车退出")
    c = input("\n选择: ").strip()
    if c == "1":
        name = input("用户名: ").strip()
        if name:
            new_user(con, name, "annotator")
    elif c == "2":
        name = input("用户名: ").strip()
        if name:
            D.set_role(con, name, "annotator")
            print(f"{name} 已成为工作人员")
    elif c == "3":
        name = input("用户名: ").strip()
        if name:
            D.set_role(con, name, "uploader")
            print(f"{name} 的标注权限已撤销")


if __name__ == "__main__":
    main()
