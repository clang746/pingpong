#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 1 步（d）：生成「挑画面」网页（只在本机看）。

每类一节，缩略图带勾选框；勾选状态存 localStorage，可一键导出 CSV。
导出格式：category,video_id,frame,t,selected

产物：`_wb_025\\挑画面.html`
"""

import csv
import html
import json
import os
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_025"
PICK = os.path.join(OUT, "pick")


def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, "candidates.csv"),
                                    encoding="utf-8-sig")))
    cats = []
    for r in rows:
        if r["category"] not in cats:
            cats.append(r["category"])

    data = [{"cat": r["category"], "vid": int(float(r["video_id"])),
             "frame": int(float(r["frame"])), "t": float(r["t"]),
             "why": r["why"], "thumb": r["thumb"],
             "bbox": r["bbox_ratio"], "sh": r["shoulder_ratio"],
             "fore": r["fore_ratio"], "face": r["face_score"],
             "legs": r["legs_low"], "spd": r["wrist_speed"],
             "sess": r["session_key"]} for r in rows]

    body = []
    for c in cats:
        items = [d for d in data if d["cat"] == c]
        body.append('<section class="cat"><h2>%s <span class="n">（%d 张候选）</span></h2>'
                    '<p class="why">%s</p><div class="grid">'
                    % (html.escape(c), len(items), html.escape(items[0]["why"])))
        for d in items:
            body.append(
                '<label class="card" data-cat="%s" data-vid="%d" data-frame="%d">'
                '<img loading="lazy" src="pick/%s">'
                '<div class="cap"><input type="checkbox" class="ck">'
                '<span>#%d f%d · %.1fs</span></div></label>'
                % (html.escape(d["cat"]), d["vid"], d["frame"], html.escape(d["thumb"]),
                   d["vid"], d["frame"], d["t"]))
        body.append('</div></section>')

    page = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>任务-025 挑画面</title>
<style>
body{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f6f7f9;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9}
h1{font-size:18px;margin:0 0 6px}
.bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-size:13px}
button{font-size:13px;padding:5px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
button.primary{background:#1668dc;color:#fff;border-color:#1668dc}
.cat{padding:8px 16px 4px}
.cat h2{font-size:15px;margin:14px 0 2px}
.cat .n{font-weight:400;color:#666;font-size:12px}
.why{color:#666;font-size:12px;margin:0 0 8px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px}
.card{background:#fff;border:2px solid #e3e5e8;border-radius:8px;overflow:hidden;cursor:pointer;display:block}
.card.sel{border-color:#1668dc;box-shadow:0 0 0 2px #cddffb}
.card img{width:100%;display:block}
.cap{display:flex;gap:6px;align-items:center;padding:5px 8px;font-size:12px;color:#333}
.count{font-variant-numeric:tabular-nums}
</style></head><body>
<header>
 <h1>任务-025 · 挑「难画面」（每类勾 16 张左右）</h1>
 <div class="bar">
  <span id="stat" class="count"></span>
  <button class="primary" onclick="exp()">导出选择 CSV</button>
  <button onclick="top16()">每类自动取前 16</button>
  <button onclick="clr()">清空</button>
  <span style="color:#666">选完点导出，把下载的文件放到 <DATA_ROOT>/_wb_025\\ 下</span>
 </div>
</header>
__BODY__
<script>
const KEY='pp025_pick';
let S={};
try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){S={}}
function id(c,v,f){return c+'|'+v+'|'+f}
function paint(){
 document.querySelectorAll('.card').forEach(el=>{
  const k=id(el.dataset.cat,el.dataset.vid,el.dataset.frame);
  const on=!!S[k]; el.classList.toggle('sel',on);
  el.querySelector('.ck').checked=on;
 });
 const by={};
 document.querySelectorAll('.card').forEach(el=>{if(el.classList.contains('sel')){by[el.dataset.cat]=(by[el.dataset.cat]||0)+1}});
 document.getElementById('stat').textContent='已选 '+Object.values(by).reduce((a,b)=>a+b,0)+
   ' 张（'+Object.entries(by).map(([k,v])=>k.split('_')[0]+' '+v).join(' / ')+'）';
}
document.querySelectorAll('.card').forEach(el=>{
 el.addEventListener('click',e=>{
  if(e.target.tagName==='INPUT') return;
  const k=id(el.dataset.cat,el.dataset.vid,el.dataset.frame);
  if(S[k]) delete S[k]; else S[k]='1';
  localStorage.setItem(KEY,JSON.stringify(S)); paint();
 });
 el.querySelector('.ck').addEventListener('change',e=>{
  const k=id(el.dataset.cat,el.dataset.vid,el.dataset.frame);
  if(e.target.checked) S[k]='1'; else delete S[k];
  localStorage.setItem(KEY,JSON.stringify(S)); paint();
 });
});
function top16(){
 const by={};
 document.querySelectorAll('.card').forEach(el=>{
  const c=el.dataset.cat; by[c]=(by[c]||0)+1;
  const k=id(c,el.dataset.vid,el.dataset.frame);
  if(by[c]<=16) S[k]='1'; else delete S[k];
 });
 localStorage.setItem(KEY,JSON.stringify(S)); paint();
}
function clr(){S={};localStorage.setItem(KEY,'{}');paint();}
function exp(){
 const rows=['category,video_id,frame,t,selected'];
 document.querySelectorAll('.card').forEach(el=>{
  const k=id(el.dataset.cat,el.dataset.vid,el.dataset.frame);
  const t=(el.querySelector('.cap span').textContent.match(/([0-9.]+)s/)||[,''])[1];
  rows.push([el.dataset.cat,el.dataset.vid,el.dataset.frame,t,S[k]?'1':'0'].join(','));
 });
 const b=new Blob([rows.join('\\n')],{type:'text/csv;charset=utf-8'});
 const a=document.createElement('a');
 a.href=URL.createObjectURL(b); a.download='挑中的画面.csv'; a.click();
}
paint();
</script></body></html>""".replace("__BODY__", "\n".join(body))

    p = os.path.join(OUT, "挑画面.html")
    with open(p, "w", encoding="utf-8") as f:
        f.write(page)
    print("写出 %s（%d 张候选，%d 类）" % (p, len(data), len(cats)))


if __name__ == "__main__":
    main()
