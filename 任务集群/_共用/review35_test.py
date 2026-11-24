# -*- coding: utf-8 -*-
"""任务-035 第 5 步：程序化测试（不打开任何图片、不截图、不碰平台、不写真库）。

自己起一个测试实例（端口 8766、数据在 _wb_035/test_data），用 urllib 模拟网页：
  load → save → load 一致；变少被拒；清空标记放行；jsonl 每次 +1；
  .. 路径被拒；只绑本机；025 重写 csv 后 82 行且原来 11 条还在；
  三个 html 插脚本行幂等、备份在。
再调 review35_e2e.js 用 node 跑一遍共用脚本的逻辑，证明「点一下 → 文件里就有」。

用法：python analysis/review35_test.py
"""
from __future__ import unicode_literals

import copy
import csv
import glob
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = DATA_ROOT
TD = os.path.join(DATA, "_wb_035", "test_data")
PORT = 8766
BASE = "http://127.0.0.1:%d" % PORT
PY = sys.executable

RESULTS = []


def ok(name, cond, extra=""):
    RESULTS.append(dict(name=name, ok=bool(cond), extra=str(extra)))
    print("  [%s] %s %s" % ("过" if cond else "败", name, extra))
    return bool(cond)


def req(method, path, body=None):
    # 中文路径要百分号编码；% 本身保留，好让 ..%2f 这种越权测试照原样发过去
    safe_path = urllib.parse.quote(path, safe="/?=&#%")
    url = BASE + safe_path
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    r = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        r.add_header("Content-Type", "text/plain;charset=utf-8")
    try:
        with urllib.request.urlopen(r, timeout=10) as f:
            return f.status, f.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def jreq(method, path, body=None):
    s, t = req(method, path, body)
    try:
        return s, json.loads(t)
    except Exception:
        return s, dict(raw=t[:200])


def rec_lines(page):
    p = os.path.join(TD, {"p025": "_wb_025", "p027": os.path.join("_wb_027", "查看页"),
                          "p028": "_wb_028",
                          "p032": os.path.join("_wb_040", "对比页")}[page], "判断_记录.jsonl")
    if not os.path.isfile(p):
        return 0
    with io.open(p, encoding="utf-8") as f:
        return sum(1 for x in f if x.strip())


def save_json(page):
    p = os.path.join(TD, {"p025": "_wb_025", "p027": os.path.join("_wb_027", "查看页"),
                          "p028": "_wb_028",
                          "p032": os.path.join("_wb_040", "对比页")}[page], "判断_自动保存.json")
    with io.open(p, encoding="utf-8") as f:
        return json.load(f)


def setup_testdata():
    """造一套和数据同形、但完全没有图的测试数据。绝不读真实网页的图片。"""
    if os.path.isdir(TD):
        shutil.rmtree(TD)
    d25 = os.path.join(TD, "_wb_025")
    d27 = os.path.join(TD, "_wb_027", "查看页")
    d28 = os.path.join(TD, "_wb_028")
    for d in (d25, d27, d28):
        os.makedirs(d)
    # csv 副本（82 行、11 条已判），从真实文件复制，之后只改副本
    shutil.copy2(os.path.join(DATA, "骨架判断.csv"), os.path.join(TD, "骨架判断.csv"))
    rows = list(csv.DictReader(io.open(os.path.join(TD, "骨架判断.csv"),
                                       encoding="utf-8-sig")))
    # 11-07 值班补：用户已把 82 行全判完时，测试找不到空行会直接崩（StopIteration）。
    # 只在测试副本里把最后一行清空，真实文件不动。
    if rows and all(r["choice"].strip() for r in rows):
        rows[-1]["choice"] = ""
        rows[-1]["note"] = ""
        with io.open(os.path.join(TD, "骨架判断.csv"), "w", encoding="utf-8-sig",
                     newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    judged0 = [r for r in rows if r["choice"].strip()]
    R = [dict(category=r["category"], vid=r["video_id"], frame=r["frame"], t=r["t"])
         for r in rows]
    # 025 假页面：纯文字，带和真网页同形的 const R=[...]
    with io.open(os.path.join(d25, "对比.html"), "w", encoding="utf-8") as f:
        f.write('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">\n'
                '<title>测试假页面（纯文字，没有图）</title></head><body>\n'
                '<p>这是任务-035 的程序测试假页面，没有任何画面。</p>\n'
                '<script>const R=%s;</script>\n</body></html>\n'
                % json.dumps(R, ensure_ascii=False))
    # 027 故意不写 <head>，验证补丁对真网页那种结构也能插
    with io.open(os.path.join(d27, "index.html"), "w", encoding="utf-8") as f:
        f.write('<!doctype html><html lang=zh-CN><meta charset=utf-8>\n'
                '<title>测试假页面 027</title></head><body><p>纯文字</p></body></html>\n')
    with io.open(os.path.join(d28, "index.html"), "w", encoding="utf-8") as f:
        f.write('<!doctype html><html lang="zh"><head><meta charset="utf-8">\n'
                '<title>测试假页面 028</title></head><body><p>纯文字</p></body></html>\n')

    # 任务-040：对比页（p032）。假页面纯文字，不含任何画面；
    # 预置 2 条批注，用来测 load / save / 变少被拒 / 清空。
    d32 = os.path.join(TD, "_wb_040", "对比页")
    os.makedirs(d32)
    with io.open(os.path.join(d32, "compare.html"), "w", encoding="utf-8") as f:
        f.write('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">\n'
                '<script charset="utf-8" src="review35_autosave.js"></script>\n'
                '<title>测试假页面 p032（纯文字）</title></head><body><p>纯文字</p></body></html>\n')
    seed = {
        "n0001": dict(id="n0001", ts="2026-11-08 07:11:26", text="测试批注一",
                      method="M2_gvhmr_rtmw_kp2d_platform_box", video_id=21,
                      start=115, end=205, frame=205, clip_frame=90, name="", it_idx=-1),
        "n0002": dict(id="n0002", ts="2026-11-08 08:39:32", text="测试批注二",
                      method="M3_gvhmr_rtmw_kp2d_platform_box_ground", video_id=66,
                      start=0, end=274, frame=201, clip_frame=201, name="", it_idx=-1),
    }
    with io.open(os.path.join(d32, "判断_自动保存.json"), "w", encoding="utf-8",
                 newline="\n") as f:
        f.write(json.dumps(seed, ensure_ascii=False, indent=1) + "\n")
    with io.open(os.path.join(d32, "判断_记录.jsonl"), "w", encoding="utf-8") as f:
        f.write("")
    shutil.copy2(os.path.join(HERE, "review35_autosave.js"),
                 os.path.join(d32, "review35_autosave.js"))
    return rows, judged0


def main():
    print("=== 任务-035 程序化测试（端口 %d，数据 %s）===" % (PORT, TD))
    rows, judged0 = setup_testdata()
    print("测试数据：csv %d 行，其中已判 %d 条" % (len(rows), len(judged0)))
    # 先打一次补丁：三个网页目录里要有 review35_autosave.js，静态文件测试才发得出
    subprocess.check_output([PY, os.path.join(HERE, "review35_patch.py"),
                             "--data-root", TD, "--no-scripts"],
                            stderr=subprocess.STDOUT, cwd=ROOT)
    free_i = next(i for i, r in enumerate(rows) if not r["choice"].strip())

    env = dict(os.environ)
    env["REVIEW35_DATA"] = TD
    env["REVIEW35_PORT"] = str(PORT)
    env["REVIEW35_LOG"] = os.path.join(TD, "_wb_035", "server.log")
    env["PYTHONIOENCODING"] = "utf-8"
    logf = io.open(os.path.join(TD, "server_stdout.log"), "w", encoding="utf-8")
    proc = subprocess.Popen([PY, os.path.join(HERE, "review35_server.py")],
                            env=env, stdout=logf, stderr=subprocess.STDOUT,
                            cwd=ROOT)
    try:
        for _ in range(60):
            try:
                s, _t = req("GET", "/api/load?page=p025")
                if s == 200:
                    break
            except Exception:
                pass
            time.sleep(0.3)
        else:
            raise RuntimeError("测试小程序没起来，看 " + os.path.join(TD, "server_stdout.log"))
        print("测试小程序已就绪\n")

        print("--- 1) 首页 / 首启导入 ---")
        s, t = req("GET", "/")
        ok("首页是中文且列了三页", s == 200 and all(x in t for x in ("025 火柴人对比",
                                                             "027 深度检查", "028 抠图检查")),
           "状态 %d，长度 %d" % (s, len(t)))
        s, r = jreq("GET", "/api/load?page=p025")
        n0 = len([k for k, v in r.get("data", {}).items() if v.get("sel")])
        ok("首启把 csv 导成 025 判断", n0 == len(judged0) > 0,
           "导回 %d 条（csv 已判 %d 条）" % (n0, len(judged0)))
        d0 = r["data"]
        # 逐行核对导入的 choice 和 csv 一致
        bad = []
        for i, row in enumerate(rows):
            ch = row["choice"].strip()
            if ch and d0.get(str(i), {}).get("sel") != ch:
                bad.append(i)
        ok("导入的 choice 与 csv 逐行一致", not bad, "不一致行=%s" % bad[:5])
        rec0 = rec_lines("p025")
        ok("导入也记了一行 jsonl", rec0 == 1, "行数=%d" % rec0)

        print("--- 2) load → save 一条 → load 回来一致 ---")
        extra = copy.deepcopy(d0)
        extra[str(free_i)] = {"sel": "wholebody", "note": "程序测试新增"}
        s, r = jreq("POST", "/api/save?page=p025", dict(page="p025", data=extra))
        ok("save 成功", s == 200 and r.get("ok") and r.get("count") == len(judged0) + 1,
           "count=%s（应为 %d）" % (r.get("count"), len(judged0) + 1))
        s, r = jreq("GET", "/api/load?page=p025")
        ok("load 回来一致", r["data"] == extra,
           "第 %d 行=%s" % (free_i, r["data"].get(str(free_i))))
        ok("jsonl 每次 +1", rec_lines("p025") == rec0 + 1,
           "行数 %d → %d" % (rec0, rec_lines("p025")))
        rec0 = rec_lines("p025")

        print("--- 3) 025 重写 csv 后，原来 11 条还在 ---")
        with io.open(os.path.join(TD, "骨架判断.csv"), encoding="utf-8-sig") as f:
            newrows = list(csv.DictReader(f))
        same = all(newrows[i][c] == rows[i][c] for i in range(len(rows))
                   for c in ("category", "video_id", "frame", "t"))
        ok("csv 仍 82 行、前四列没变", len(newrows) == 82 and same,
           "行数=%d 前四列一致=%s" % (len(newrows), same))
        old_choices = [(r["video_id"], r["frame"], r["choice"]) for r in judged0]
        new_choices = [(r["video_id"], r["frame"], r["choice"])
                       for r in newrows if r["choice"].strip()]
        ok("原来 11 条 choice 一条不少", all(x in new_choices for x in old_choices),
           "原来 %d 条，现在 %d 条" % (len(old_choices), len(new_choices)))
        baks = glob.glob(os.path.join(TD, "骨架判断_备份_*.csv"))
        ok("重写前自动备份了 csv", len(baks) == 1,
           "备份=%s" % [os.path.basename(x) for x in baks])
        if baks:
            with io.open(baks[0], encoding="utf-8-sig") as f:
                ok("备份内容 == 原始 csv", len(list(csv.DictReader(f))) == 82)

        print("--- 4) 变少被拒 / 清空标记放行 ---")
        few = {"0": {"sel": "balanced"}}
        n_have = len([k for k, v in extra.items() if isinstance(v, dict)
                      and (v.get("sel") or v.get("note"))])
        lost_expect = n_have - 1
        s, r = jreq("POST", "/api/save?page=p025", dict(page="p025", data=few))
        ok("少 %d 条被拒（409）" % lost_expect, s == 409 and not r.get("ok"),
           "状态 %d，原因=%s" % (s, r.get("error")))
        ok("拒绝时弹的是指定红字",
           "比原来少了 %d 条" % lost_expect in str(r.get("error"))
           and "请刷新" in str(r.get("error")), r.get("error"))
        ok("拒绝后判断文件没被覆盖", save_json("p025") == extra)
        ok("拒绝不写 jsonl", rec_lines("p025") == rec0, "行数=%d" % rec_lines("p025"))
        s, r = jreq("POST", "/api/save?page=p025",
                    dict(page="p025", data=few, clear=True))
        ok("带清空标记允许变少", s == 200 and r.get("ok"),
           "count=%s" % r.get("count"))
        ok("清空也 +1 行 jsonl", rec_lines("p025") == rec0 + 1)
        # 恢复成完整数据，后面 e2e 用得上
        jreq("POST", "/api/save?page=p025", dict(page="p025", data=extra, clear=True))

        print("--- 5) 另外两页也能存 ---")
        for page, key, val in (("p027", "v14_f63", {"tags": ["ok"], "note": "测试"}),
                               ("p028", "v6", {"tag": "good", "note": ""})):
            s, r = jreq("POST", "/api/save?page=" + page,
                        dict(page=page, data={key: val}))
            s2, r2 = jreq("GET", "/api/load?page=" + page)
            ok("%s save→load 一致" % page,
               s == 200 and r.get("ok") and r2["data"] == {key: val},
               "count=%s" % r.get("count"))
        for page in ("p025", "p027", "p028"):
            ok("%s 的 jsonl 只加不删" % page, rec_lines(page) >= 1,
               "行数=%d" % rec_lines(page))

        print("--- 6) 静态文件与路径安全 ---")
        s, t = req("GET", "/p025/对比.html")
        ok("能发本目录的网页", s == 200 and "测试假页面" in t)
        s, t = req("GET", "/p025/review35_autosave.js")
        ok("能发同目录的 js", s == 200 and "review35" in t, "长度=%d" % len(t))
        for bad in ("/p025/../骨架判断.csv", "/p025/..%2f..%2f骨架判断.csv",
                    "/p025/%2e%2e/骨架判断.csv", "/p028/../_wb_025/对比.html"):
            s, t = req("GET", bad)
            ok("拒绝 .. 路径 " + bad, s in (403, 404), "状态 %d" % s)
        s, t = req("GET", "/nope/index.html")
        ok("不在三页表里的目录被拒", s == 403, "状态 %d" % s)

        print("--- 7) 只绑 127.0.0.1 ---")
        out = subprocess.check_output(["netstat", "-ano"], stderr=subprocess.STDOUT).decode("gbk", "replace")
        mine = [x.strip() for x in out.splitlines() if (":%d " % PORT) in x and "LISTENING" in x]
        ok("监听地址只有 127.0.0.1", bool(mine) and all("127.0.0.1:%d" % PORT in x for x in mine),
           " | ".join(mine[:2]))
        ok("没有 0.0.0.0 监听", not any("0.0.0.0:%d" % PORT in x for x in mine))
        try:
            lan = socket.gethostbyname(socket.gethostname())
        except Exception:
            lan = ""
        if lan and not lan.startswith("127."):
            sk = socket.socket()
            sk.settimeout(0.8)
            rc = sk.connect_ex((lan, PORT))
            sk.close()
            ok("从局域网地址 %s 连不上" % lan, rc != 0, "connect_ex=%d" % rc)
        else:
            ok("从非本机地址连不上（本机名解析为回环，改查 netstat 已证）", True,
               "lan=%s" % lan)

        print("--- 8) 端口被占就退出，不换端口 ---")
        env2 = dict(env)
        p2 = subprocess.Popen([PY, os.path.join(HERE, "review35_server.py")],
                              env=env2, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, cwd=ROOT)
        out2 = p2.communicate(timeout=30)[0].decode("utf-8", "replace")
        ok("第二个实例打印中文提示退出",
           p2.returncode == 1 and ("已经被占用" in out2 and str(PORT) in out2),
           "rc=%d，输出尾部=%r" % (p2.returncode, out2[-90:]))

        print("--- 9) 打补丁：三个 html 插一行、插两次不重复、备份在 ---")
        patch = os.path.join(HERE, "review35_patch.py")
        for i in (1, 2):
            out3 = subprocess.check_output([PY, patch, "--data-root", TD, "--no-scripts"],
                                           stderr=subprocess.STDOUT,
                                           cwd=ROOT).decode("utf-8", "replace")
            print("    第 %d 次补丁：%s" % (i, "；".join(x.strip() for x in out3.splitlines()
                                                    if "html:" in x)))
        for page, rel, name in (("p025", "_wb_025", "对比.html"),
                                ("p027", os.path.join("_wb_027", "查看页"), "index.html"),
                                ("p028", "_wb_028", "index.html")):
            p = os.path.join(TD, rel, name)
            t = io.open(p, encoding="utf-8").read()
            ok("%s 只插了一次且是最前面" % page,
               t.count("review35_autosave.js") == 1 and t.index("review35_autosave.js") < 300,
               "出现 %d 次，位置 %d" % (t.count("review35_autosave.js"),
                                    t.index("review35_autosave.js")))
            ok("%s 备份 .bak35 在" % page, os.path.isfile(p + ".bak35"))
            ok("%s js 已拷到目录" % page,
               os.path.isfile(os.path.join(TD, rel, "review35_autosave.js")))
            ok("%s 有 判断_自动保存.json / 判断_记录.jsonl" % page,
               os.path.isfile(os.path.join(TD, rel, "判断_自动保存.json")) and
               os.path.isfile(os.path.join(TD, rel, "判断_记录.jsonl")))
        # 备份内容是插脚本之前的原文（没被二次污染）
        b = io.open(os.path.join(TD, "_wb_025", "对比.html.bak35"), encoding="utf-8").read()
        ok("备份是插之前的原网页", "review35_autosave.js" not in b)

        print("--- 7b) 任务-040 对比页（p032）：批注只存本机 ---")
        s, r = jreq("GET", "/api/load?page=p032")
        base = copy.deepcopy(r.get("data") or {})
        ok("p032 读回预置的 2 条", s == 200 and r.get("count") == 2,
           "状态 %d，count=%s" % (s, r.get("count")))
        three = copy.deepcopy(base)
        three["n0003"] = dict(id="n0003", text="新加的一条", method="M2_x", video_id=70,
                              start=193, end=317, frame=100, clip_frame=100, it_idx=-1)
        rec0 = rec_lines("p032")
        s, r = jreq("POST", "/api/save?page=p032", dict(page="p032", data=three))
        ok("p032 save 成功且计 3 条", s == 200 and r.get("count") == 3,
           "状态 %d，count=%s" % (s, r.get("count")))
        ok("p032 jsonl 每次 +1", rec_lines("p032") == rec0 + 1,
           "%d → %d" % (rec0, rec_lines("p032")))
        # 变少不许覆盖（和另外三页同一条硬规矩）
        s, r = jreq("POST", "/api/save?page=p032", dict(page="p032", data=base))
        ok("p032 少一条被拒 409", s == 409, "状态 %d，%s" % (s, r.get("error")))
        ok("p032 被拒后文件没被覆盖", len(save_json("p032")) == 3,
           "文件键数 %d（应 3）" % len(save_json("p032")))
        # 明确清空才允许变少
        s, r = jreq("POST", "/api/save?page=p032", dict(page="p032", data=base, clear=True))
        ok("p032 带清空标记允许变少", s == 200 and r.get("count") == 2, "状态 %d" % s)
        # 静态文件与 .. 越权
        s, t = req("GET", "/p032/compare.html")
        ok("p032 网页能打开且带共用脚本", s == 200 and "review35_autosave.js" in t,
           "状态 %d" % s)
        s, t = req("GET", "/p032/../_wb_025/%E5%AF%B9%E6%AF%94.html")
        ok("p032 的 .. 越权被拒", s == 403, "状态 %d" % s)

        print("--- 10) 端到端：跑一遍共用脚本，点一下 → 文件里就有 ---")
        e2e = os.path.join(HERE, "review35_e2e.js")
        node = shutil.which("node")
        if not node:
            ok("node 可用", False, "找不到 node，端到端跳过")
        else:
            p4 = subprocess.run([node, e2e, str(PORT), str(free_i)], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                timeout=120)
            eout = p4.stdout.decode("utf-8", "replace")
            print(eout.strip()[-1200:])
            ok("端到端脚本跑通（无头、纯文字）", p4.returncode == 0,
               "退出码 %d" % p4.returncode)
            d = save_json("p025")
            ok("文件里真的多出这一条",
               d.get(str(free_i), {}).get("note") == "端到端点的这一下",
               "第 %d 行=%s" % (free_i, d.get(str(free_i))))

        print("--- 12) 任务-040 对比页端到端（真页面 + 真批注文件，只读）---")
        real_page = os.path.join(DATA, "_wb_040", "对比页", "compare.html")
        real_notes = os.path.join(DATA, "_wb_040", "对比页", "判断_自动保存.json")
        node2 = shutil.which("node")
        if not node2 or not os.path.isfile(real_page):
            ok("真页面存在且 node 可用", False,
               "页面在=%s node=%s" % (os.path.isfile(real_page), bool(node2)))
        else:
            p6 = subprocess.run([node2, os.path.join(HERE, "hum40_page_e2e.js"),
                                 real_page, real_notes], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            out6 = p6.stdout.decode("utf-8", "replace")
            print(out6.strip()[-900:])
            ok("对比页端到端全过", p6.returncode == 0, "退出码 %d" % p6.returncode)
            h = io.open(real_page, encoding="utf-8").read()
            bad = [x for x in ("/api/hum32_notes", "/api/save", "fetch(",
                               "pingponglable", "127.0.0.1:8620") if x in h]
            ok("对比页没有任何发往平台的代码", not bad, "命中 %s" % bad)

        print("--- 11) 真实浏览器（无头、纯文字假页面、不截图）---")
        # 用纯文字、没有任何图的假页面，验证真实浏览器里的同步加载 + setItem 包装。
        # 曾靠这一步抓到 XHR.open 第三参数写反（本意同步却变异步）的真 bug。
        edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        if not os.path.isfile(edge):
            edge = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"
        if os.path.isfile(edge):
            fake = os.path.join(TD, "_wb_025", "review35_fake.html")
            io.open(fake, "w", encoding="utf-8").write(
                '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">\n'
                '<script charset="utf-8" src="review35_autosave.js"></script>\n'
                '<title>纯文字假页面（没有任何图片）</title></head><body>\n'
                '<h1>任务-035 端到端假页面：纯文字，没有图</h1>\n'
                '<button id="b">点我一下</button><pre id="log">还没点</pre>\n'
                '<script>\n'
                "var d0=JSON.parse(localStorage.getItem('pp025_cmp')||'{}');\n"
                "document.getElementById('log').textContent='启动时读到 '"
                "+Object.keys(d0).length+' 条';\n"
                "document.getElementById('b').onclick=function(){\n"
                "  var x=JSON.parse(localStorage.getItem('pp025_cmp')||'{}');\n"
                "  x['%d']={sel:'wholebody',note:'无头浏览器点的这一下'};\n"
                "  localStorage.setItem('pp025_cmp',JSON.stringify(x));\n"
                "  document.getElementById('log').textContent+=' | 已点';};\n"
                "document.getElementById('b').click();\n" % free_i +
                '</script></body></html>')
            # 复用上面还在跑的测试实例（同一个 8766），不再另起
            prof = os.path.join("D:\\", "wb035_edge_test_profile")
            p5 = subprocess.run(
                [edge, "--headless=new", "--disable-gpu", "--no-first-run",
                 "--user-data-dir=" + prof, "--virtual-time-budget=9000",
                 "--dump-dom", BASE + "/p025/review35_fake.html"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90)
            dom = p5.stdout.decode("utf-8", "replace")
            ok("无头浏览器显示绿字「已存 ✓」", "已存" in dom and "没存进文件" not in dom)
            m = re.search(r"启动时读到[^<]*", dom)
            ok("启动时同步读回已存判断", bool(m) and "读到 0 条" not in m.group(0),
               m.group(0) if m else "(没抓到)")
            d = save_json("p025")
            ok("真实浏览器点一下 → 文件里就有",
               d.get(str(free_i), {}).get("note") == "无头浏览器点的这一下",
               "第 %d 行=%s" % (free_i, d.get(str(free_i))))
        else:
            ok("找到无头浏览器", False, "Edge 不存在，跳过真实浏览器用例")
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        logf.close()

    n_ok = sum(1 for x in RESULTS if x["ok"])
    print("\n=== 合计 %d/%d 通过 ===" % (n_ok, len(RESULTS)))
    for x in RESULTS:
        if not x["ok"]:
            print("  [败] %s %s" % (x["name"], x["extra"]))
    out = os.path.join(DATA, "_wb_035", "测试结果.json")
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(dict(port=PORT, test_data=TD, total=len(RESULTS), passed=n_ok,
                       results=RESULTS), f, ensure_ascii=False, indent=1)
    print("写出 %s" % out)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
