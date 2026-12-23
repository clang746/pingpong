#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 3 步：把各模型在同一帧上的骨架画出来，做成本地对比网页。

- 裁切框取**所有模型检出点的并集**再放 12% 边距 —— 同一行的几张图裁的是同一块，
  这样放大后能直接比关节位置。
- 每个模型一种颜色，肩/肘/腕/髋/膝/踝画成实心点。
- 每行右侧给按钮：「A 最准」「B 最准」「C 最准」「都差不多」「都不准」+ 备注框，
  状态存 localStorage，可一键导出 CSV。

产物：`_wb_025\\对比\\*.jpg`、`_wb_025\\对比.html`
"""

import csv
import html
import json
import os

import cv2
import numpy as np

OUT = r"E:\pingpong_data\_wb_025"
CMP = os.path.join(OUT, "对比")
MODELS = [("balanced", "balanced RTMPose-m 256x192 (current)", (0, 200, 0)),
          ("performance", "performance RTMPose-X 384x288", (0, 140, 255)),
          ("wholebody", "wholebody RTMW 133pt", (255, 120, 60))]

COCO = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
HALPE_EXTRA = [(18, 19), (17, 18), (15, 24), (15, 20), (16, 25), (16, 21)]
KEY_J = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)


def load(model_dir, name):
    """model_dir 给字符串或字符串列表，按顺序找第一个存在的。"""
    dirs = [model_dir] if isinstance(model_dir, str) else list(model_dir)
    p = next((os.path.join(d, "%s.npz" % name) for d in dirs
              if os.path.exists(os.path.join(d, "%s.npz" % name))), None)
    if p is None:
        return None
    d = np.load(p, allow_pickle=True)
    return {"k": d["kpts"], "s": d["scores"], "files": list(d["files"])}


def draw(crop, k, s, color, thick=2, dots=3):
    if k is None or len(k) == 0:
        cv2.putText(crop, "no detection", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2)
        return crop
    n = len(k)
    # Halpe26 才有颈/髋中/脚趾；RTMW 133 点的 17 之后是脚/脸/手，不能按 Halpe 连
    bones = COCO + (HALPE_EXTRA if n == 26 else [])
    for a, b in bones:
        if a < n and b < n and s[a] > 0.3 and s[b] > 0.3:
            cv2.line(crop, tuple(k[a].astype(int)), tuple(k[b].astype(int)), color, thick)
    for j in (range(26) if n <= 26 else range(17)):
        if j < n and s[j] > 0.3:
            r = dots + 1 if j in KEY_J else dots
            cv2.circle(crop, tuple(k[j].astype(int)), r, color, -1)
            if j in KEY_J:
                cv2.circle(crop, tuple(k[j].astype(int)), r, (255, 255, 255), 1)
    return crop


def main():
    os.makedirs(CMP, exist_ok=True)
    frames = list(csv.DictReader(open(os.path.join(OUT, "frames", "index.csv"),
                                      encoding="utf-8-sig")))
    # balanced 用平台自己那份（跟着同一个人）；另两个用本机按锚点选人的结果
    res = {}
    r0 = load([os.path.join(OUT, "res_platform")], "balanced")
    if r0:
        res["balanced"] = r0
    for name in ("performance", "wholebody"):
        r = load([os.path.join(OUT, "res_local")], name)
        if r:
            res[name] = r
    print("可用模型：%s" % list(res))

    rows = []
    for fr in frames:
        img = cv2.imread(os.path.join(OUT, "frames", fr["file"]))
        if img is None:
            continue
        # 锚点 = 平台 balanced 跟的那个人（整段视频一直在跟同一个人才有意义）
        anchor = res.get("balanced")
        if anchor is None or fr["file"] not in anchor["files"]:
            continue
        ai = anchor["files"].index(fr["file"])
        ak, asc = anchor["k"][ai], anchor["s"][ai]
        ok0 = asc > 0.3
        if ok0.sum() < 4:
            continue
        P = ak[ok0]
        x0, y0 = P.min(axis=0)
        x1, y1 = P.max(axis=0)
        mx, my = (x1 - x0) * 0.12, (y1 - y0) * 0.12
        x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        x1 = int(min(img.shape[1], x1 + mx))
        y1 = int(min(img.shape[0], y1 + my))
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue
        H = 420
        W = int((x1 - x0) * H / (y1 - y0))
        panels = []
        for name, label, color in MODELS:
            if name not in res:
                continue
            r = res[name]
            i = r["files"].index(fr["file"]) if fr["file"] in r["files"] else None
            k = (r["k"][i] - [x0, y0]) * (H / (y1 - y0)) if i is not None else None
            s = r["s"][i] if i is not None else None
            crop = img[y0:y1, x0:x1].copy()
            crop = cv2.resize(crop, (W, H))
            crop = draw(crop, k, s, color)
            cv2.rectangle(crop, (0, 0), (W, 24), (30, 30, 30), -1)
            cv2.putText(crop, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 1)
            p = os.path.join(CMP, "%s__%s.jpg" % (fr["file"][:-4], name))
            cv2.imencode(".jpg", crop)[1].tofile(p)
            panels.append((name, label, os.path.basename(p)))
        rows.append({"file": fr["file"], "category": fr["category"], "vid": fr["video_id"],
                     "frame": fr["frame"], "t": fr["t"], "panels": panels})

    with open(os.path.join(OUT, "对比", "rows.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)

    body = []
    for i, r in enumerate(rows):
        cells = "".join('<div class="p"><img src="对比/%s"><div class="lab">%s</div></div>'
                        % (html.escape(p[2]), html.escape(p[1])) for p in r["panels"])
        btns = "".join('<button class="m" data-m="%s">%s 最准</button>'
                       % (html.escape(p[0]), html.escape(p[0])) for p in r["panels"])
        body.append("""<div class="row" data-i="%d" data-cat="%s">
<div class="head"><b>%s</b> · #%s f%s · %ss
<span class="cnt"></span></div>
<div class="panels">%s</div>
<div class="ctl">%s<button class="m" data-m="tie">都差不多</button>
<button class="m" data-m="bad">都不准</button>
<input class="note" placeholder="备注（可选）"></div></div>"""
                    % (i, html.escape(r["category"]), html.escape(r["category"]),
                       html.escape(r["vid"]), html.escape(r["frame"]), html.escape(r["t"]),
                       cells, btns))

    page = """<!DOCTYPE html><html lang="zh-CN"><head>
<script charset="utf-8" src="review35_autosave.js"></script><meta charset="utf-8">
<title>任务-025 骨架对比</title><style>
body{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f6f7f9;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9}
h1{font-size:17px;margin:0 0 6px}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:13px}
button{font-size:13px;padding:5px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
button.on{background:#1668dc;color:#fff;border-color:#1668dc}
button.primary{background:#1668dc;color:#fff;border-color:#1668dc}
.row{background:#fff;margin:10px 16px;padding:8px 10px;border-radius:8px;border:1px solid #e3e5e8}
.head{font-size:13px;color:#333;margin-bottom:6px}
.cnt{color:#1668dc;margin-left:8px;font-size:12px}
.panels{display:flex;gap:6px;overflow-x:auto}
.p img{height:340px;display:block;border:1px solid #ddd;border-radius:4px;background:#000}
.lab{font-size:11px;color:#666;text-align:center;padding-top:2px}
.ctl{margin-top:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.note{flex:1;min-width:180px;font-size:12px;padding:5px 8px;border:1px solid #ccc;border-radius:6px}
</style></head><body>
<header><h1>任务-025 · 平面骨架准不准（同一帧、几个模型并排）</h1>
<div class="bar"><span>看图判断：哪一张的关节点最贴人？点每行的按钮，备注可写原因。</span>
<button class="primary" onclick="exp()">导出判断 CSV</button>
<button onclick="clr()">清空</button>
<span id="stat" style="color:#666"></span></div></header>
__BODY__
<script>
const KEY='pp025_cmp';let S={};
try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){S={}}
function paint(){
 document.querySelectorAll('.row').forEach(r=>{
  const v=S[r.dataset.i]||{};
  r.querySelectorAll('button.m').forEach(b=>b.classList.toggle('on',v.sel===b.dataset.m));
  const n=r.querySelector('.note'); if(document.activeElement!==n) n.value=v.note||'';
  r.querySelector('.cnt').textContent=v.sel?('已判：'+v.sel):'';
 });
 const done=Object.values(S).filter(v=>v.sel).length;
 document.getElementById('stat').textContent='已判 '+done+' / '+document.querySelectorAll('.row').length;
}
document.querySelectorAll('.row').forEach(r=>{
 const i=r.dataset.i;
 r.querySelectorAll('button.m').forEach(b=>b.addEventListener('click',()=>{
  const v=S[i]||{}; v.sel=(v.sel===b.dataset.m)?'':b.dataset.m;
  if(!v.sel) delete v.sel; S[i]=v; localStorage.setItem(KEY,JSON.stringify(S)); paint();
 }));
 r.querySelector('.note').addEventListener('input',e=>{
  const v=S[i]||{}; v.note=e.target.value; S[i]=v; localStorage.setItem(KEY,JSON.stringify(S));
 });
});
function clr(){S={};localStorage.setItem(KEY,'{}');paint();}
function exp(){
 const rows=['category,video_id,frame,t,choice,note'];
 const R=__ROWS__;
 document.querySelectorAll('.row').forEach(r=>{
  const i=r.dataset.i,v=S[i]||{},d=R[i];
  rows.push([d.category,d.vid,d.frame,d.t,v.sel||'',(v.note||'').replace(/,/g,'，')].join(','));
 });
 const b=new Blob([rows.join('\\n')],{type:'text/csv;charset=utf-8'});
 const a=document.createElement('a');a.href=URL.createObjectURL(b);
 a.download='骨架判断.csv';a.click();
}
paint();
</script></body></html>""".replace("__BODY__", "\n".join(body)).replace(
        "__ROWS__", json.dumps([{"category": r["category"], "vid": r["vid"],
                                 "frame": r["frame"], "t": r["t"]} for r in rows],
                               ensure_ascii=False))

    with open(os.path.join(OUT, "对比.html"), "w", encoding="utf-8") as f:
        f.write(page)
    print("写出 %s（%d 行，%d 个模型）" % (os.path.join(OUT, "对比.html"), len(rows), len(res)))


if __name__ == "__main__":
    main()
