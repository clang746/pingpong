#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把新 H 条目并入服务器核对台 p032 页面（compare.html）的 data JSON。

规矩（用户 2026-12-21，AGENTS.md 6.13）：
  · 不许整页重建（页面叠了 058 补丁/items58 追加链，重建会冲掉）；
  · 只往 <script id="data" type="application/json"> 里追加 items + videos(base64)；
  · 页面顶部必须有 H 模型上页规矩的黄条（#hRule），没有就补；
  · 改前备份 compare.html，改后校验：JSON 可解析、条目数、判断_自动保存.json md5 不变。

用法（在 ks2 上跑）：
  python3 ks2_page_add_items.py --patch /tmp/page_patch.json
  --patch 文件形如 {"items":[...], "videos":{"16_1096_1320":"<base64>",...}}
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time

PAGE = "/gemini/data-1/hub41/_wb_040/对比页/compare.html"
JUDGE = "/gemini/data-1/hub41/_wb_040/对比页/判断_自动保存.json"

BANNER = ('<div id="hRule" style="background:#fff3cd;border-bottom:1px solid #e0b400;'
          'color:#7a4b00;font-size:12px;line-height:1.7;padding:6px 16px">'
          '<b>📌 H 模型上本页规矩（用户 2026-12-21 定）：</b>新 H 条目上服务器核对台'
          '<b>必须带 MANO 手</b>（hand 21点+mesh+h43，HaMeR→hand43→racket45→mesh 全链跑完）、'
          '<b>左栏有视频 + 2D 骨架</b>（看清锚定的是哪一个人）。只有骨架没手 / 没视频的条目不许上页面。'
          '详见 AGENTS.md 6.13。</div>')


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()[:10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", required=True)
    ap.add_argument("--page", default=PAGE)
    ap.add_argument("--judge", default=JUDGE)
    a = ap.parse_args()

    patch = json.load(open(a.patch, encoding="utf-8"))
    new_items = patch["items"]
    new_videos = patch.get("videos") or {}
    names_new = [it["name"] for it in new_items]

    s = open(a.page, encoding="utf-8").read()
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', s, re.S)
    if not m:
        raise SystemExit("页面里找不到 data JSON")
    d = json.loads(m.group(1))
    replace = bool(patch.get("replace"))
    have = {it["name"] for it in d["items"]}
    add = [it for it in new_items if (replace or it["name"] not in have)]
    skip = [] if replace else [n for n in names_new if n in have]
    if not add and not replace:
        print("全部已存在，无新增：%s" % skip)
    if replace:
        # 同名条目原位替换（骨架数据更新、补手部用），不改变条目顺序
        idx_of = {it["name"]: i for i, it in enumerate(d["items"])}
        n_rep = 0
        for it in new_items:
            if it["name"] in idx_of:
                d["items"][idx_of[it["name"]]] = it
                n_rep += 1
        add = []
        print("原位替换 %d 条：%s" % (n_rep, [it["name"] for it in new_items]))
    judge_before = md5(a.judge) if os.path.exists(a.judge) else "-"
    bak = a.page + ".bak_" + time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(a.page, bak)
    print("备份 → %s" % bak)

    d["items"].extend(add)
    vids = d.setdefault("videos", {})
    nv = 0
    for k, b64 in new_videos.items():
        if k not in vids or replace:
            vids[k] = b64
            nv += 1
    new_json = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    s2 = s[:m.start(1)] + new_json + s[m.end(1):]
    n_banner = 0
    if 'id="hRule"' not in s2:
        if "<body>" in s2:
            s2 = s2.replace("<body>", "<body>\n" + BANNER, 1)
            n_banner = 1
        else:
            print("[警] 页面没有 <body>，没插 banner")
    # 校验新页面 JSON 可解析
    m2 = re.search(r'<script id="data" type="application/json">(.*?)</script>', s2, re.S)
    d2 = json.loads(m2.group(1))
    assert len(d2["items"]) == len(d["items"]), "条目数不一致"
    tmp = a.page + ".tmp_write"
    open(tmp, "w", encoding="utf-8").write(s2)
    os.replace(tmp, a.page)
    judge_after = md5(a.judge) if os.path.exists(a.judge) else "-"
    print("新增条目 %d：%s" % (len(add), [it["name"] for it in add]))
    print("跳过已存在 %d：%s" % (len(skip), skip))
    print("新增视频 %d；banner 插入 %s" % (nv, bool(n_banner)))
    print("items 总数 %d；判断文件 md5 前=%s 后=%s %s" % (
        len(d2["items"]), judge_before, judge_after,
        "一致 ✓" if judge_before == judge_after else "★不一致！"))
    # H 条目带手/带视频自检
    bad = []
    for it in d2["items"]:
        nm = it.get("name", "")
        if not nm.startswith("H_"):
            continue
        if not it.get("hand") or not (it.get("hand") or {}).get("mesh"):
            bad.append(nm + ":缺hand/mesh")
        key = "%s_%s_%s" % (it.get("video_id"), it.get("start"), it.get("end"))
        if key not in d2.get("videos", {}):
            bad.append(nm + ":缺视频")
        if not it.get("kp"):
            bad.append(nm + ":缺kp2d")
    print("H 条目守规自检：%s" % ("全部通过 ✓" if not bad else "异常 %d %s" % (len(bad), bad[:8])))
    return 0


if __name__ == "__main__":
    sys.exit(main())