#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 1 步：补判页（25 行，盲判，不显示模型名）。

- 从未判过的行里分层随机抽：B/D/E/F 各 5 张、C 3 张（种子 34，尽量来自不同视频）；
- 再从已判的 A 类随机放回 2 张，只用来测「用户自己前后判得一不一样」；
- 25 行顺序打乱；每行三张图标成甲/乙/丙，**列序每行随机**，对应关系写在页面数据里；
- 导出列：category,video_id,frame,t,choice,note,blind（blind=1）。

用法（本机）：

    python analysis/judge34_calib_page.py --out E:\\pingpong_data\\_wb_034
"""

import argparse
import collections
import csv
import json
import os
import random
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

IMG_SUB = "补判图"
MODELS = ("balanced", "performance", "wholebody")
ZH = ("甲", "乙", "丙")


def load_rows(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def video_map(ids):
    """真库只读：video_id -> 本机视频路径。"""
    db = os.environ.get("PINGPONG_DB", "E:/pingpong_data/platform/pingpong.db")
    con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    out = {}
    try:
        for i in ids:
            r = con.execute("select stored_path from videos where id=?", (int(i),)).fetchone()
            if r:
                out[str(i)] = r[0]
    finally:
        con.close()
    return out


def pick(rows, judged, rng):
    bycat = collections.defaultdict(list)
    for r in rows:
        bycat[r["category"]].append(r)
    plan = {"B_侧身肩重叠": 5, "C_远景人小": 3, "D_挥拍糊": 5, "E_被挡住": 5, "F_背对镜头": 5}
    picked = []
    for cat, n in plan.items():
        pool = [r for r in bycat.get(cat, []) if (r["category"], r["video_id"], r["frame"]) not in judged]
        rng.shuffle(pool)
        # 尽量来自不同视频：先按视频分组各取一，再补
        byvid = collections.defaultdict(list)
        for r in pool:
            byvid[r["video_id"]].append(r)
        firsts = []
        for v in list(byvid):
            firsts.append(byvid[v].pop())
        rng.shuffle(firsts)
        take = firsts[:n]
        rest = [x for v in byvid.values() for x in v]
        rng.shuffle(rest)
        take += rest[:max(0, n - len(take))]
        picked += take[:n]
    # A 类已判的放回 2 张
    a_judged = [r for r in bycat.get("A_手臂朝镜头", [])
                if (r["category"], r["video_id"], r["frame"]) in judged]
    rng.shuffle(a_judged)
    picked += a_judged[:2]
    return picked


def visible_count(models, file):
    """这一帧三个模型一共能画出几个点（分数>0.3，17 点以内）。太少就没法判，要换掉。"""
    n = 0
    for m in models:
        idx = m["idx"].get(file)
        if idx is None:
            continue
        sc = m["sc"][idx][[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
        n += int((sc > 0.3).sum())
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"E:/pingpong_data/_wb_034")
    ap.add_argument("--work025", default=r"E:/pingpong_data/_wb_025")
    ap.add_argument("--judge", default=r"E:/pingpong_data/骨架判断.csv")
    ap.add_argument("--render", action="store_true", default=True, help="调 judge34_render 出图")
    ap.add_argument("--no-render", dest="render", action="store_false")
    args = ap.parse_args()
    rng = random.Random(34)
    rows = load_rows(os.path.join(args.work025, "挑中的画面.csv"))
    jud = load_rows(args.judge)
    judged = {(r["category"], str(r["video_id"]), str(r["frame"]))
              for r in jud if (r.get("choice") or "").strip()}
    picked = pick(rows, judged, rng)
    rng.shuffle(picked)

    # 换掉「三个模型都几乎没画出点」的行（用户没法判）
    import numpy as np
    if args.render:
        import judge34_render as R
        models = []
        for m in MODELS:
            d = R.load_npz(os.path.join(args.work025, "res_platform" if m == "balanced"
                                        else "res_local", "%s.npz" % m))
            models.append({"idx": R.index_of(d), "sc": d["s"]})
        pool = [r for r in rows if (r["category"], str(r["video_id"]), str(r["frame"])) not in judged]
        used = {(r["category"], str(r["video_id"]), str(r["frame"])) for r in picked}
        for i, r in enumerate(list(picked)):
            fn = "%s_%06d.jpg" % (r["video_id"], int(r["frame"]))
            if visible_count(models, fn) >= 12:
                continue
            cands2 = [x for x in pool if (x["category"], str(x["video_id"]), str(x["frame"])) not in used]
            rng.shuffle(cands2)
            for c in cands2:
                if c["category"] != r["category"]:
                    continue
                fn2 = "%s_%06d.jpg" % (c["video_id"], int(c["frame"]))
                if visible_count(models, fn2) >= 12:
                    print("换掉可视点太少的 %s → %s" % (r["frame"], c["frame"]))
                    used.discard((r["category"], str(r["video_id"]), str(r["frame"])))
                    used.add((c["category"], str(c["video_id"]), str(c["frame"])))
                    picked[i] = c
                    break
    print("抽了 %d 行：%s" % (len(picked), dict(collections.Counter(r["category"] for r in picked))))

    # 盲顺序：每行把三个模型随机排成甲乙丙
    plan = []
    for r in picked:
        order = list(MODELS)
        rng.shuffle(order)
        plan.append({"stem": "v%s_f%06d" % (r["video_id"], int(r["frame"])),
                     "category": r["category"], "video_id": r["video_id"],
                     "frame": r["frame"], "t": r["t"], "order": order})

    if args.render:
        import judge34_render as R
        os.makedirs(os.path.join(args.out, IMG_SUB), exist_ok=True)
        cands = {m: R.load_npz(os.path.join(args.work025, "res_platform" if m == "balanced"
                                            else "res_local", "%s.npz" % m)) for m in MODELS}
        anchor = R.load_npz(os.path.join(args.work025, "anchor.npz"))
        aidx = R.index_of(anchor)
        ridx = {p["stem"]: k for k, p in enumerate(plan)}
        vmap = video_map({p["video_id"] for p in plan})
        byvid = collections.defaultdict(list)
        for p in plan:
            byvid[str(p["video_id"])].append(p)
        for vid, ps in sorted(byvid.items()):
            vp = vmap.get(str(vid))
            if not vp or not os.path.isfile(vp):
                print("缺视频 v%s：%s" % (vid, vp)); continue
            frames, _ = R.read_frames(vp, {int(p["frame"]) for p in ps})
            for p in ps:
                img = frames.get(int(p["frame"]))
                if img is None:
                    print("读不到 %s" % p["stem"]); continue
                fn = "%s_%06d.jpg" % (vid, int(p["frame"]))
                ai = aidx.get(fn)
                if ai is None:
                    c = [x for x in anchor["files"] if x.startswith("%s_%06d" % (vid, int(p["frame"])))]
                    ai = anchor["files"].index(c[0]) if c else None
                if ai is None:
                    print("anchor 缺 %s" % p["stem"]); continue
                box = R.crop_box(anchor["k"][ai], anchor["s"][ai], img.shape[1], img.shape[0])
                if box is None:
                    print("锚点不足 %s" % p["stem"]); continue
                imgs, _ = R.render_one(img, box, cands, anchor, anchor["files"][ai])
                import cv2
                row = ridx[p["stem"]]
                for k in range(3):        # 文件名不带模型名，按行号 + 甲乙丙
                    m = p["order"][k]
                    pth = os.path.join(args.out, IMG_SUB,
                                       "r%02d_%s.jpg" % (row, "abc"[k]))
                    cv2.imencode(".jpg", imgs[m], [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(pth)

    # ---------- 页面
    body = []
    for i, p in enumerate(plan):
        cells = "".join(
            '<div class="p"><img src="%s/r%02d_%s.jpg"><div class="lab">%s</div></div>'
            % (IMG_SUB, i, "abc"[k], ZH[k]) for k in range(3))
        btns = "".join('<button class="m" data-m="%s">%s最准</button>' % (ZH[k], ZH[k])
                       for k in range(3))
        body.append("""<div class="row" data-i="%d">
<div class="head"><b>%s</b> · v%s · f%s · %ss</div>
<div class="panels">%s</div>
<div class="ctl">%s<button class="m" data-m="tie">都差不多</button>
<button class="m" data-m="bad">都不准</button>
<input class="note" placeholder="备注（可选）"></div></div>"""
                    % (i, p["category"], p["video_id"], p["frame"], p["t"], cells, btns))

    page = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>任务-034 补判（25 张，盲判）</title><style>
body{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f6f7f9;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9}
h1{font-size:17px;margin:0 0 6px}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;font-size:13px}
button{font-size:13px;padding:5px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
button.on{background:#1668dc;color:#fff;border-color:#1668dc}
button.primary{background:#1668dc;color:#fff;border-color:#1668dc}
.row{background:#fff;margin:10px 16px;padding:8px 10px;border-radius:8px;border:1px solid #e3e5e8}
.head{font-size:13px;color:#333;margin-bottom:6px}
.panels{display:flex;gap:6px}
.p img{height:320px;display:block;border:1px solid #ddd;border-radius:4px;background:#000}
.lab{font-size:12px;color:#444;text-align:center;padding-top:2px}
.ctl{margin-top:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.note{flex:1;min-width:180px;font-size:12px;padding:5px 8px;border:1px solid #ccc;border-radius:6px}
</style></head><body>
<header><h1>任务-034 · 补判 25 张（每类随便挑的，看不到模型名）</h1>
<div class="bar"><span>每类随便挑了几张，请照原来的方式判：看哪一张的关节点最贴人。判完点「导出」，把 <b>骨架判断_补.csv</b> 放进 <code>E:\\pingpong_data\\_wb_034\\</code>。大约 10–15 分钟。</span>
<button class="primary" onclick="exp()">导出 骨架判断_补.csv</button>
<button onclick="clr()">清空</button><span id="stat" style="color:#666"></span></div></header>
__BODY__
<script>
const KEY='pp034_calib';let S={};
try{S=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){S={}}
const MAP=__MAP__;
function paint(){
 document.querySelectorAll('.row').forEach(r=>{
  const v=S[r.dataset.i]||{};
  r.querySelectorAll('button.m').forEach(b=>b.classList.toggle('on',v.sel===b.dataset.m));
  const n=r.querySelector('.note'); if(document.activeElement!==n) n.value=v.note||'';
 });
 const done=Object.values(S).filter(v=>v.sel).length;
 document.getElementById('stat').textContent='已判 '+done+' / '+document.querySelectorAll('.row').length;
}
document.querySelectorAll('.row').forEach(r=>{
 const i=r.dataset.i;
 r.querySelectorAll('button.m').forEach(b=>b.addEventListener('click',()=>{
  const v=S[i]||{}; v.sel=(v.sel===b.dataset.m)?'':b.dataset.m;
  if(!v.sel) delete v.sel; S[i]=v; try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){} paint();
 }));
 r.querySelector('.note').addEventListener('input',e=>{
  const v=S[i]||{}; v.note=e.target.value; S[i]=v; try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}
 });
});
function clr(){S={};try{localStorage.setItem(KEY,'{}')}catch(e){}paint();}
function exp(){
 // 页面里没有模型名，所以这里只能写甲/乙/丙；本机用 补判_检查.json 的 order 换成模型名
 const out=['category,video_id,frame,t,choice,note,blind'];
 document.querySelectorAll('.row').forEach(r=>{
  const i=+r.dataset.i,v=S[i]||{},d=MAP[i];
  let ch=v.sel||'';
  out.push([d.category,d.video_id,d.frame,d.t,ch,(v.note||'').replace(/,/g,'，'),1].join(','));
 });
 const b=new Blob(['\\ufeff'+out.join('\\n')],{type:'text/csv;charset=utf-8'});
 const a=document.createElement('a');a.href=URL.createObjectURL(b);
 a.download='骨架判断_补_raw.csv';a.click();
}
paint();
</script></body></html>"""
    page = page.replace("__BODY__", "\n".join(body)).replace("__MAP__", json.dumps(
        [{"category": p["category"], "video_id": p["video_id"], "frame": p["frame"],
          "t": p["t"]} for p in plan], ensure_ascii=False))
    html_path = os.path.join(args.out, "补判.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(page)

    # ---------- 程序自检
    import re
    from html.parser import HTMLParser

    class H(HTMLParser):
        def __init__(self):
            super().__init__(); self.ok = True; self.rows = 0
        def handle_starttag(self, tag, attrs):
            a = dict(attrs)
            if tag == "div" and a.get("class") == "row":
                self.rows += 1
    h = H(); h.feed(page)
    srcs = re.findall(r'<img[^>]+src="([^"]+)"', page)
    missing = [s for s in srcs if not os.path.isfile(os.path.join(args.out, s.replace("/", os.sep)))
               or os.path.getsize(os.path.join(args.out, s.replace("/", os.sep))) == 0]
    ext = re.findall(r'https?://[^"\' )]+', page)
    print(json.dumps({"html": html_path, "rows": h.rows, "img_refs": len(srcs),
                      "missing": missing[:5], "n_missing": len(missing),
                      "external_urls": ext[:3]}, ensure_ascii=False))
    with open(os.path.join(args.out, "补判_检查.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": h.rows, "img_refs": len(srcs), "missing": missing,
                   "external_urls": ext, "picked": plan}, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
