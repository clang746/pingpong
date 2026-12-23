#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从**真服务**抓一份接口返回,存成测试用的夹具。

    python analysis/label_ui_smoke/capture_fixtures.py

## 为什么不手写桩

手写的桩会和服务端悄悄漂移。前端是按真返回写的,桩造得不像,
测试就在假形状上假过 —— **真问题反而走不到**。

这个坑我当场栽过一次:`hints` 我按对象数组 `[{t:1.5}]` 造,
而 server.py 的 `_hints()` 返回的是数字数组 `[1.5, 4.2]`,页面直接
`t.toFixed(1)` —— 测试立刻报 `t.toFixed is not a function`。
那次是运气好当场炸了;换成别的字段,可能就是**静悄悄地测了个寂寞**。

## 怎么做到"不碰真库、不占正式端口"

  - 库:把真库**复制一份**到临时目录,`PINGPONG_DB` 指向副本。
    组员正在真库上标注,绝不能连真库(CLAUDE.md 的硬规矩)。
  - 端口:`PINGPONG_PORT` 用 8621,不占 8620(组员在用的正式服务)。
  - 账号:在副本上注册一个临时账号拿 token,再直接改副本的库把它提成
    管理员 —— 管理台那几个接口不给管理员是 403,抓不到形状。
    **改的是副本,真库一个字节都没动。**

抓完自动关掉服务、删掉副本。
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

PORT = 8621                      # **不是 8620** —— 那是组员在用的正式服务
OUT = os.path.join(HERE, "fixtures.json")

# 要抓的接口。`需要视频` 的那些会在运行时把 {vid} 换成副本里真实存在的一个 id
ENDPOINTS = [
    ("GET", "/api/me", None),
    ("GET", "/api/status", None),
    ("GET", "/api/videos", None),
    ("GET", "/api/meta/{vid}", None),
    ("GET", "/api/keypoints/{vid}", None),
    ("GET", "/api/persons/{vid}", None),
    ("GET", "/api/persons/{vid}/log", None),
    ("GET", "/api/trash/{vid}", None),
    ("GET", "/api/my/videos", None),
    ("GET", "/api/my/video/{vid}", None),
    ("GET", "/api/growth", None),
    ("GET", "/api/admin/requests", None),
    ("GET", "/api/admin/users", None),
    ("GET", "/api/admin/activity", None),
    ("GET", "/api/table/sessions", None),
    # 2026-10-22 补:占用锁、个人计数、按人取提示/重算状态(「两个人都能标」第 4、5 步
    # 新加的接口)。{track} 运行时换成 /api/persons 返回的第一个真实轨迹号。
    ("GET", "/api/label_count", None),
    ("POST", "/api/label_lock", {"video": "{vid}"}),
    ("DELETE", "/api/label_lock/{vid}", None),
    ("GET", "/api/track_status/{vid}/{track}", None),
    ("GET", "/api/hints/{vid}/{track}", None),
    # 写操作也要抓 —— 前端就是按它们的返回写的(replaced、added、skipped……)。
    # 写进的是**副本**,抓完副本就删了。
    #
    # {t} / {t0} / {t1} 在运行时按这段视频的**真实时长**换算。写死秒数会被
    # 服务端的时间戳校验挡掉(第一版写 99.5 秒,两个写接口全是 HTTP 400,
    # 最该抓的 replaced / added / skipped 三个字段一个没抓到)。
    ("POST", "/api/label", {"video": "{vid}", "t": "{t}", "tech": "反手推挡",
                            "ok": "规范", "defect": "", "nonpose": "",
                            "note": "冒烟测试夹具-可删"}),
    ("POST", "/api/label_batch", {"video": "{vid}", "t0": "{t0}", "t1": "{t1}",
                                  "tech": "反手推挡", "ok": "规范",
                                  "defect": "", "nonpose": "",
                                  "note": "冒烟测试夹具-可删"}),
    ("POST", "/api/video_status", {"video": "{vid}", "status": ""}),
    # 删除/恢复要用**上面那条 /api/label 刚写出来的 id**({lid} 运行时替换)。
    # 不抓的话 del() 走的是失败分支 —— 测试会"通过",但那条路其实没测到。
    # check_ui 会把这种缺口如实报出来(「夹具里没有:/api/delete」)。
    ("POST", "/api/delete", {"video": "{vid}", "id": "{lid}"}),
    ("POST", "/api/label_batch_undo", {"batch_id": "{bid}"}),
    ("GET", "/api/table/propose/{vid}", None),
    # 抓不到的、且**知道为什么**抓不到的,就别留在这里当噪声:
    # /api/my/me/{vid} 要求这段视频是**当前账号自己传的**,而这里用的是临时账号,
    # 名下一段视频都没有,必然 400。
    # 代价说清楚:my_video 页的 setMe(自己标"这是我")这条路径因此没有桩,
    # 探针里也就没测它。要测的话得先用临时账号真传一段视频。
]


def _fill_ids(body, ids):
    """把 {lid} / {bid} 换成前面写操作真回来的 id。没有就原样留着 ——
    留着会让那条接口 400,check_ui 随后如实报"夹具里没有这个接口",
    比悄悄替换成一个不存在的 id 要好:后者会抓到一个"删除失败"的返回当成正常形状。"""
    if not isinstance(body, dict):
        return body
    out = {}
    for k, v in body.items():
        if isinstance(v, str) and v.startswith("{") and v.endswith("}"):
            key = v[1:-1]
            if key in ids:
                out[k] = ids[key]
                continue
        out[k] = v
    return out


def wait_up(port, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/api/status" % port,
                                        timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def call(method, path, token, body=None):
    url = "http://127.0.0.1:%d%s" % (PORT, path)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("X-Token", token or "")
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except Exception:
            return e.code, None
    except Exception as e:
        return 0, {"_抓取失败": str(e)[:120]}


def main():
    import db as D
    real_db = D.DB_PATH
    if not os.path.exists(real_db):
        print("找不到真库 %s,没法抓夹具。" % real_db)
        return 1
    tmp = tempfile.mkdtemp(prefix="fixture_db_")
    copy_db = os.path.join(tmp, "copy.db")
    shutil.copy2(real_db, copy_db)
    print("库副本:%s(真库一个字节都不动)" % copy_db)

    env = dict(os.environ)
    env["PINGPONG_DB"] = copy_db
    env["PINGPONG_PORT"] = str(PORT)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.Popen([sys.executable, "-u",
                             os.path.join(ROOT, "backend", "server.py")],
                            env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        print("在 %d 端口起服务(不是 8620)……" % PORT)
        if not wait_up(PORT):
            print("服务没起来。")
            return 1

        # 临时账号 -> 拿 token -> 在**副本**上提成管理员
        uname = "smoke_fixture_%d" % int(time.time())
        st, d = call("POST", "/api/register",
                     None, {"username": uname, "password": "smoke-Fixture-123"})
        token = (d or {}).get("token", "")
        if not token:
            st, d = call("POST", "/api/login", None,
                         {"username": uname, "password": "smoke-Fixture-123"})
            token = (d or {}).get("token", "")
        if not token:
            print("拿不到 token:%s %s" % (st, d))
            return 1
        con = D.init(copy_db) if "path" in D.init.__code__.co_varnames else None
        import sqlite3
        c = sqlite3.connect(copy_db)
        c.execute("UPDATE users SET role='admin' WHERE username=?", (uname,))
        c.commit()
        c.close()
        print("临时账号 %s 已在副本上提为管理员" % uname)

        # 挑一段**多人**的视频当夹具。以前固定取第 1 段,那段只有 3 个人、
        # 而且三个人都够大 —— 选人排那条链路(只列在场的人、按显眼度筛)
        # 用它测不出任何问题来。这里取"检出人数中等偏多"的一段:
        # 人数太少测不出筛选,太多(19、28 那种)会把夹具撑到几 MB。
        st, vids = call("GET", "/api/videos", token)
        vid, best_n, pers = None, 0, {}
        if isinstance(vids, list) and vids:
            for cand in vids[:15]:
                cid = str(cand.get("name") or "")
                if not cid:
                    continue
                st2, p2 = call("GET", "/api/persons/%s" % cid, token)
                n2 = len(p2.get("persons") or []) if isinstance(p2, dict) else 0
                # 只要 5~11 人的:够多能测出"在场 > 显眼",又不至于把夹具撑爆
                if 5 <= n2 <= 11 and n2 > best_n:
                    best_n, vid, pers = n2, cid, p2
            if not vid:      # 一个都没有就退回检出最多的
                for cand in vids[:15]:
                    cid = str(cand.get("name") or "")
                    st2, p2 = call("GET", "/api/persons/%s" % cid, token)
                    n2 = len(p2.get("persons") or []) if isinstance(p2, dict) else 0
                    if n2 > best_n:
                        best_n, vid, pers = n2, cid, p2
            if not vid:
                vid = str(vids[0].get("name") or "")
            print("夹具视频 = %s(检出 %d 个人)" % (vid, best_n))
        if not vid:
            print("副本里没有视频,带 {vid} 的接口抓不到真形状。")
        # 时间戳要落在这段视频的**真实时长**里,否则服务端的校验会挡掉
        # (写死秒数踩过:两个写接口全 400,最该抓的返回字段一个没抓到)
        st, meta = call("GET", "/api/meta/%s" % (vid or "1"), token)
        dur = float((meta or {}).get("duration") or 0) or 30.0
        t_mid = round(dur * 0.5, 2)
        t0, t1 = round(dur * 0.2, 2), round(dur * 0.35, 2)
        print("用视频 id = %s(时长 %.1fs,标注时间点取 %.2fs)" % (vid, dur, t_mid))
        # {track} 要换成这**段视频真有**的一个轨迹号,否则 /api/track_status 之类会 404。
        # 上面挑视频时已经拿过 /api/persons 了,直接用它。
        track = "0"
        if isinstance(pers, dict) and pers.get("persons"):
            track = str(pers["persons"][0].get("track_id", "0"))
        print("用轨迹号 track = %s" % track)

        routes, missed, ids = [], [], {}
        for method, path, body in ENDPOINTS:
            p = path.replace("{vid}", vid or "1").replace("{track}", track)
            b = None
            if body is not None:
                raw = (json.dumps(body).replace('"{vid}"', json.dumps(vid or "1"))
                       .replace('"{track}"', json.dumps(track))
                       .replace('"{t}"', str(t_mid))
                       .replace('"{t0}"', str(t0)).replace('"{t1}"', str(t1)))
                b = json.loads(raw)
            b = _fill_ids(b, ids)
            st, d = call(method, p, token, b)
            # 记下写操作回来的 id,后面的删除/撤销要用
            if isinstance(d, dict):
                if "id" in d and path == "/api/label":
                    ids["lid"] = d["id"]
                if "batch_id" in d:
                    ids["bid"] = d["batch_id"]
            if st != 200 or d is None:
                missed.append("%s %s -> HTTP %s" % (method, p, st))
                continue
            # 存成"正则 + 真返回"。**必须把尾部锚住**,否则前缀会撞车:
            # `^/api/me` 会把 `/api/meta/1` 也匹配掉,而 /api/me 排在前面就先命中
            # —— 页面拿到的是 /api/me 的返回,读 meta.defects 直接炸。
            # 这种撞车不报错、只是悄悄给错东西,比报错难查得多。
            # 尾部只允许"结束"或"问号"(查询串),所以 /api/persons/{vid}
            # 不会吃掉 /api/persons/{vid}/log。
            pat = ("^" + path.replace("{vid}", "[^/?]+")
                   .replace("{track}", "[^/?]+").replace("/", r"\/")
                   + r"(?:$|\?)")
            routes.append({"pattern": pat, "method": method,
                           "endpoint": path, "body": d})
            print("   %-6s %-28s 抓到(%d 个顶层字段)"
                  % (method, path,
                     len(d) if isinstance(d, dict) else len(d) if isinstance(d, list) else 1))
        out = {
            "抓于": time.strftime("%Y-%m-%d %H:%M:%S"),
            "说明": "从库副本 + %d 端口的真服务抓的,不是手写。"
                    "改了 server.py 的返回形状要重抓一次。" % PORT,
            "用的视频id": vid,
            "routes": routes,
        }
        # **紧凑输出,不缩进。** 夹具是给机器读的(harness.js 只 JSON.parse),
        # 没人会去翻它。indent=1 会把体积吹到 3 倍(实测 1.9MB 的内容写成 5.9MB),
        # 而这份文件要进 git。
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        print()
        print("写出 %s:%d 个接口" % (os.path.relpath(OUT, ROOT), len(routes)))
        if missed:
            print("**没抓到的(这些接口的桩会缺,测试会报『夹具里没有这个接口』):**")
            for m in missed:
                print("   " + m)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)
        print("服务已关,库副本已删。")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
