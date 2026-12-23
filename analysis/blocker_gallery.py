# -*- coding: utf-8 -*-
"""把「堵塞点清单」做成带图的本地网页，给用户逐条看图定性。

用户 2026-11-03：「做得不够直观，我要看图」。每条堵塞点配上我们自己视频里的真实画面
（转了 90 度的、手持晃的、半身的、跟错人的……），下面附原文和大白话说明；
每条有几个快捷定性按钮和一个输入框，填的内容存在浏览器里，点「导出」下载成文件交回来。

**画面是学生和组员的，只生成本地网页，不上传任何地方。**

输入：
  交接/堵塞点清单-待用户定性.md     —— 条目文字（### Bxx 开头）
  --map  映射 JSON                  —— {"items":[{id, kind, frames:[{video_id,t,caption,overlay}], chart, chart_title, reason}]}
输出：E:\\pingpong_data\\_堵塞点图集\\index.html + 图片
只读库、只读视频。
"""
import argparse
import glob
import html
import json
import os
import re
import sqlite3
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import open_video  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, "交接", "堵塞点清单-待用户定性.md")
DB = r"E:\pingpong_data\platform\pingpong.db"
OUT = r"E:\pingpong_data\_堵塞点图集"
W = 480                                     # 每张图缩到这么宽
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 18), (18, 19)]
QUICK = ["拍摄问题", "算法问题", "标注问题", "已不是问题", "要讨论"]


def parse_sheet(path):
    """→ ([(大类标题, [条目...])], {id: 条目})，条目 = {id, title, body_md}"""
    txt = open(path, encoding="utf-8").read()
    cats, cur, by_id = [], None, {}
    for blk in re.split(r"(?m)^(?=## |### )", txt):
        if blk.startswith("## "):
            cur = (blk.splitlines()[0][3:].strip(), [])
            cats.append(cur)
        elif blk.startswith("### ") and cur is not None:
            head = blk.splitlines()[0][4:].strip()
            m = re.match(r"(B\d+)\s*(.*)", head)
            if not m:
                continue
            body = "\n".join(blk.splitlines()[1:])
            body = re.sub(r"(?m)^- \*\*你的定性：?\*\*.*$", "", body).strip()
            it = {"id": m.group(1), "title": m.group(2), "body": body}
            cur[1].append(it)
            by_id[it["id"]] = it
    return cats, by_id


def md_to_html(md):
    """够用就行的 markdown：引用块、列表、粗体、行内代码。"""
    out, inq = [], False
    for line in md.splitlines():
        s = line.strip()
        q = s.startswith(">")
        if q and not inq:
            out.append("<blockquote>")
            inq = True
        if not q and inq:
            out.append("</blockquote>")
            inq = False
        if q:
            s = s.lstrip(">").strip()
        s = html.escape(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
        if s.startswith("- "):
            s = "• " + s[2:]
        out.append(s + "<br>" if s else "")
    if inq:
        out.append("</blockquote>")
    return "\n".join(out)


def load_kp(work_dir):
    if not work_dir or not os.path.isdir(work_dir):
        return None
    fs = glob.glob(os.path.join(work_dir, "*_keypoints.npz"))
    if not fs:
        return None
    z = np.load(fs[0])
    return z["kpts"], z["scores"], z["frames"]


def grab(con, f, fn):
    v = con.execute("SELECT stored_path, work_dir, orig_name FROM videos WHERE id=?",
                    (int(f["video_id"]),)).fetchone()
    if not v or not v[0] or not os.path.isfile(v[0]):
        return None, "视频 #%s 文件不在" % f["video_id"]
    cap = open_video(v[0])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fr = min(max(int(round(float(f["t"]) * fps)), 0), max(n - 1, 0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, fr)
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None, "视频 #%s 第 %.1f 秒读不出来" % (f["video_id"], f["t"])
    if f.get("overlay") == "skeleton":
        kp = load_kp(v[1])
        if kp is not None and len(kp[2]):
            i = int(np.argmin(np.abs(kp[2] - fr)))
            if abs(int(kp[2][i]) - fr) <= 2:
                k, s = kp[0][i], kp[1][i]
                t = max(2, int(max(img.shape[:2]) / 400))
                for a, b in BONES:
                    if s[a] > 0.3 and s[b] > 0.3:
                        cv2.line(img, tuple(int(x) for x in k[a]),
                                 tuple(int(x) for x in k[b]), (80, 255, 80), t)
    h = int(img.shape[0] * W / img.shape[1])
    # cv2.imwrite 遇到中文路径会静默失败(返回 False、什么都不写),所以先编码再用 Python 写
    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (W, h)), [cv2.IMWRITE_JPEG_QUALITY, 82])
    open(os.path.join(OUT, fn), "wb").write(buf.tobytes())
    return fn, "视频 #%s %s · 第 %.1f 秒" % (f["video_id"], v[2] or "", float(f["t"]))


def chart_html(rows, title):
    if not rows:
        return ""
    mx = max(abs(r["value"]) for r in rows) or 1
    h = ['<div class=chart><div class=ct>%s</div>' % html.escape(title or "")]
    for r in rows:
        w = int(260 * abs(r["value"]) / mx)
        h.append('<div class=bar><span class=bl>%s</span><span class=bb style="width:%dpx"></span>'
                 '<span class=bv>%g</span></div>' % (html.escape(str(r["label"])), w, r["value"]))
    return "".join(h) + "</div>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--sheet", default=SHEET, help="清单 md(可以是筛过的子集)")
    ap.add_argument("--out", default=OUT, help="输出目录")
    ap.add_argument("--title", default="堵塞点图集")
    a = ap.parse_args()
    globals()["OUT"] = a.out          # grab() 和下面写文件都用模块级 OUT
    cats, by_id = parse_sheet(a.sheet)
    mp = {x["id"]: x for x in json.load(open(a.map, encoding="utf-8"))["items"]}
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    os.makedirs(OUT, exist_ok=True)
    total = sum(len(c[1]) for c in cats)
    body, k = [], 0
    for cat, items in cats:
        body.append("<h2>%s（%d 条）</h2>" % (html.escape(cat), len(items)))
        for it in items:
            k += 1
            m = mp.get(it["id"], {"kind": "none", "reason": "没对上例子"})
            pics = []
            if m.get("kind") == "frames":
                for j, f in enumerate(m.get("frames") or []):
                    fn, info = grab(con, f, "%s_%d.jpg" % (it["id"], j))
                    pics.append('<figure>%s<figcaption><b>%s</b><br><span class=meta>%s</span>'
                                '</figcaption></figure>' % (
                                    ('<img loading=lazy src="%s">' % fn) if fn else
                                    '<div class=miss>%s</div>' % html.escape(info),
                                    html.escape(f.get("caption", "")), html.escape(info)))
            elif m.get("kind") == "chart":
                pics.append(chart_html(m.get("chart") or [], m.get("chart_title")))
            else:
                pics.append('<div class=nopic>这条没有画面可看：%s</div>' %
                            html.escape(m.get("reason") or ""))
            btns = "".join('<button type=button data-v="%s">%s</button>' % (q, q) for q in QUICK)
            body.append(
                '<section id="%s"><h3>%s　%s</h3><div class=pics>%s</div>'
                '<details open><summary>原文和说明</summary><div class=txt>%s</div></details>'
                '<div class=judge data-id="%s"><span class=jl>你的定性：</span>%s'
                '<input placeholder="或者自己写，比如：拍摄问题+算法问题"></div></section>' % (
                    it["id"], it["id"], html.escape(it["title"]), "".join(pics),
                    md_to_html(it["body"]), it["id"], btns))
            if k % 10 == 0:
                print("  %d/%d" % (k, total), flush=True)

    page = """<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>堵塞点图集</title>
<style>
body{margin:0;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;background:#f4f1ea;color:#2a2419}
.top{position:sticky;top:0;background:#2a2419;color:#fff;padding:10px 16px;z-index:9;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.top button{background:#f0c040;border:0;border-radius:4px;padding:6px 12px;font-weight:600;cursor:pointer}
.wrap{max-width:1100px;margin:0 auto;padding:16px}
h2{margin:28px 0 8px;border-bottom:2px solid #2a2419}
section{background:#fffdf7;border:1px solid #ddd2b8;border-radius:6px;padding:12px 14px;margin:14px 0}
h3{margin:0 0 8px;font-size:17px}
.pics{display:flex;gap:10px;flex-wrap:wrap}
figure{margin:0;max-width:480px}figure img{width:100%;border-radius:4px;display:block}
figcaption{font-size:13px}.meta{color:#7a6b52}
.miss,.nopic{background:#eee6d2;padding:10px;border-radius:4px;color:#6b5300}
.txt{font-size:14px}blockquote{margin:6px 0;padding:6px 10px;background:#f1ece0;border-left:3px solid #b9a77c}
code{background:#eee6d2;padding:0 3px;border-radius:3px}
.judge{margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.judge button{border:1px solid #b9a77c;background:#fff;border-radius:4px;padding:4px 10px;cursor:pointer}
.judge button.on{background:#2b5797;color:#fff;border-color:#2b5797}
.judge input{flex:1;min-width:200px;padding:5px 8px;border:1px solid #b9a77c;border-radius:4px}
.chart{background:#f1ece0;padding:8px 10px;border-radius:4px}.ct{font-weight:600;margin-bottom:4px}
.bar{display:flex;align-items:center;gap:6px;font-size:13px}.bl{width:160px}.bb{height:12px;background:#2b5797;display:inline-block}
</style>
<div class=top><b>堵塞点图集</b><span id=cnt></span>
<button id=exp>导出我的定性</button><span style="font-size:13px">（填的内容自动存在这个浏览器里，关掉再开还在）</span></div>
<div class=wrap><p>一共 __TOTAL__ 条。每条先看图，再看下面的原文和说明，然后点一个定性按钮，或者在框里自己写（可以两样都填）。图都是我们自己视频里的画面，这个网页只在你电脑上，不上传。</p>
__BODY__</div>
<script>
var KEY='pp_blocker_judge__TITLE__';
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function save(d){try{localStorage.setItem(KEY,JSON.stringify(d))}catch(e){}}
var D=load();
function paint(){var n=0;document.querySelectorAll('.judge').forEach(function(j){var id=j.dataset.id,v=D[id]||{};
 j.querySelectorAll('button').forEach(function(b){b.classList.toggle('on',(v.tags||[]).indexOf(b.dataset.v)>=0)});
 var inp=j.querySelector('input');if(document.activeElement!==inp)inp.value=v.note||'';
 if((v.tags&&v.tags.length)||v.note)n++;});document.getElementById('cnt').textContent='已定性 '+n+' / __TOTAL__';}
document.querySelectorAll('.judge').forEach(function(j){var id=j.dataset.id;
 j.querySelectorAll('button').forEach(function(b){b.onclick=function(){var v=D[id]||{tags:[],note:''};v.tags=v.tags||[];
  var i=v.tags.indexOf(b.dataset.v);if(i>=0)v.tags.splice(i,1);else v.tags.push(b.dataset.v);D[id]=v;save(D);paint();}});
 j.querySelector('input').oninput=function(){var v=D[id]||{tags:[],note:''};v.note=this.value;D[id]=v;save(D);paint();};});
document.getElementById('exp').onclick=function(){var lines=['# 堵塞点定性（用户填写）',''];
 document.querySelectorAll('section').forEach(function(s){var id=s.id,v=D[id]||{};
  lines.push('- '+id+' '+s.querySelector('h3').textContent.replace(id,'').trim()+' ：'+((v.tags||[]).join('、')||'')+(v.note?(' ｜ '+v.note):''));});
 var b=new Blob([lines.join('\\n')],{type:'text/markdown'});var a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='堵塞点定性.md';a.click();};
paint();
</script></html>"""
    page = page.replace("堵塞点图集", a.title).replace("__TITLE__", a.title)
    page = page.replace("__TOTAL__", str(total)).replace("__BODY__", "\n".join(body))
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
    print("写好:", os.path.join(OUT, "index.html"), "共", total, "条")


if __name__ == "__main__":
    main()
