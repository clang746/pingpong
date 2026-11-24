#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-028 第 7 步：本机核对网页（只在本机看，不传任何地方）。

用法（本机）：

    python analysis/sam28_page.py --out-root <DATA_ROOT>/_wb_028 [--db-ro]

读 `<out-root>/out/<段>/{meta.json,per_frame.csv,masks.jsonl.gz,check.json}`，
用**本机视频**重新画，生成 `<out-root>/index.html` 和 `<out-root>/img/<段>/*.jpg`。

- 每段：均匀抽 12 帧 + 最差的 6 帧（落在自己掩码里比例最低、球台交并比最低、交叉时刻）；
- 球员 0 蓝色半透明、球员 1 橙色、球台绿色；四角四边形红线；骨架点小圆点；
- 图下写帧号、秒数、那一帧的几个数；
- 一条时间线：三个对象面积（按中位数归一）、球台交并比、落在自己掩码里的比例，标交叉时段；
- 「只提示一次」和「每 2 秒补提示」并排（按钮切换）；
- 每段四个按钮 + 备注框，存浏览器 localStorage，可一键导出。

**这个脚本只生成图，不打开图。** 图只给用户看。
中文路径存图一律用 cv2.imencode(...)[1].tofile(...)。
"""

import argparse
import csv
import gzip
import html
import json
import os
import sqlite3
import sys
from collections import defaultdict

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from video_io import open_video   # noqa: E402

COL = {"P0": (255, 120, 40), "P1": (30, 140, 255), "table": (60, 200, 60)}  # BGR


def video_path_of(video_id):
    db = os.environ.get("PINGPONG_DB", DATA_ROOT + "/platform/pingpong.db")
    con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try:
        r = con.execute("select stored_path from videos where id=?", (int(video_id),)).fetchone()
        return r[0] if r else None
    finally:
        con.close()


def load_masks(path):
    per = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            per[int(r["frame"])][r["obj"]] = r
    return per


def _rle_counts(s):
    """COCO 压缩 RLE 的 counts（bytes/str）-> 未压缩的游程列表。

    这是 pycocotools 的 rleToString 解码，照着 maskApi.c 的写法：
    每 5 位一段、最高位 0x20 表示还有后续、0x10 是符号位；第三个之后是差分。
    """
    if isinstance(s, str):
        s = s.encode("ascii")
    cnts = []
    p = 0
    while p < len(s):
        x = 0
        k = 0
        more = 1
        while more:
            c = s[p] - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def decode(rle):
    """不依赖 pycocotools 的 RLE 解码（列优先展平）。"""
    h, w = rle["size"]
    img = np.zeros(h * w, np.uint8)
    pos = 0
    val = 0
    for c in _rle_counts(rle["counts"]):
        if val and c > 0:
            img[pos:pos + c] = 1
        pos += c
        val ^= 1
    return img.reshape((h, w), order="F")


def read_frames(video, wanted):
    """顺序读到最大目标帧，返回 {frame: array}。不用跳帧读。"""
    cap = open_video(video)
    out = {}
    maxf = max(wanted)
    i = 0
    while i <= maxf:
        ok, fr = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = fr.copy()
        i += 1
    cap.release()
    return out


def overlay(img, mask, color, alpha=0.38):
    if mask is None or int(mask.sum()) == 0:
        return img
    layer = np.zeros_like(img)
    layer[:] = color
    sel = mask > 0
    img[sel] = (img[sel] * (1 - alpha) + layer[sel] * alpha).astype(np.uint8)
    return img


def draw_skel(img, kp, sc, color):
    for i in range(len(kp)):
        if sc[i] < 0.3:
            continue
        p = (int(round(kp[i][0])), int(round(kp[i][1])))
        cv2.circle(img, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 2, color, -1, cv2.LINE_AA)
    return img


def pick_frames(seg_dir, per, fps, f0, f1):
    """12 均匀 + 最差 6（kp_in 最低、table_iou 最低、交叉时刻）。"""
    rows = list(csv.DictReader(open(os.path.join(seg_dir, "per_frame.csv"),
                                    encoding="utf-8")))
    n = max(1, f1 - f0)
    uni = [int(round(f0 + (k + 0.5) * n / 12)) for k in range(12)]
    cand = []
    kp_rows = [r for r in rows if r["obj"] in ("P0", "P1") and r["kp_in_rate"]]
    kp_rows.sort(key=lambda r: float(r["kp_in_rate"]))
    cand += [int(r["frame"]) for r in kp_rows[:6]]
    tab = [r for r in rows if r["obj"] == "table" and r["table_iou"]]
    tab.sort(key=lambda r: float(r["table_iou"]))
    cand += [int(r["frame"]) for r in tab[:6]]
    ck_path = os.path.join(seg_dir, "check.json")
    if os.path.isfile(ck_path):
        ck = json.load(open(ck_path, encoding="utf-8"))
        for a, b in ck.get("crossing", {}).get("segments", [])[:3]:
            cand.append(int(round((a + b) / 2 * fps)))
    out = []
    seen = set()
    for f in uni + cand:
        f = max(f0, min(f1 - 1, f))
        if f in seen:
            continue
        seen.add(f)
        out.append(f)
    return out[:18], rows


def numbers_at(rows, frame):
    d = {}
    for r in rows:
        if int(r["frame"]) != frame:
            continue
        d[r["obj"]] = r
    return d


def render_segment(name, seg_dir, out_img_dir, video, pose_dir, target_w=960):
    meta = json.load(open(os.path.join(seg_dir, "meta.json"), encoding="utf-8"))
    fps = meta["fps"]
    f0, f1 = meta["frames_processed"]
    per = load_masks(os.path.join(seg_dir, "masks.jsonl.gz"))
    picks, rows = pick_frames(seg_dir, per, fps, f0, f1)
    frames = read_frames(video, set(picks))
    corners = None
    ts = meta.get("table_source") or {}
    os.makedirs(out_img_dir, exist_ok=True)
    made = []
    for f in picks:
        if f not in frames:
            continue
        img = frames[f].copy()
        H, W = img.shape[:2]
        objs = per.get(f, {})
        for obj in ("table", "P0", "P1"):
            if obj in objs:
                overlay(img, decode(objs[obj]["rle"]), COL[obj])
        # 四角四边形红线（meta 里存了四角）
        tc = meta.get("table_corners")
        if tc:
            pts = np.array(tc, np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, (0, 0, 255), 2, cv2.LINE_AA)
        # 骨架（优先读本机 _wb_028\pose\v<id>_persons.npz）
        persons = meta.get("person_prompt", {})
        ppath = persons.get("persons")
        vid = meta.get("video_id")
        local_p = os.path.join(pose_dir, "v%s_persons.npz" % vid)
        if os.path.isfile(local_p):
            ppath = local_p
        if ppath and os.path.isfile(ppath):
            d = np.load(ppath)
            for k, tid in zip(persons.get("player_ids") or [], ("P0", "P1")):
                kp = d["kp_%d" % k]; sc = d["sc_%d" % k]; fr = d["fr_%d" % k]
                idx = np.where(fr == f)[0]
                if len(idx):
                    draw_skel(img, kp[idx[0]], sc[idx[0]], COL[tid])
        scale = target_w / float(W)
        img = cv2.resize(img, (target_w, int(round(H * scale))))
        fn = "%s_%06d.jpg" % (name, f)
        p = os.path.join(out_img_dir, fn)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if ok:
            buf.tofile(p)
        made.append((f, fn, numbers_at(rows, f)))
    return {"name": name, "fps": fps, "frames": [f0, f1], "picks": made,
            "meta": {"model": meta.get("model", {}).get("model"),
                     "reprompt_sec": meta.get("reprompt_sec"),
                     "elapsed": meta.get("elapsed"),
                     "vram": meta.get("vram")}}


def timeline(seg_dir, name, out_png, fps):
    rows = list(csv.DictReader(open(os.path.join(seg_dir, "per_frame.csv"),
                                    encoding="utf-8")))
    t = defaultdict(dict)
    for r in rows:
        t[int(r["frame"])][r["obj"]] = r
    fs = sorted(t)
    if not fs:
        return None
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(9, 2.6), dpi=110)
    xs = [f / fps for f in fs]
    for obj, lab in (("P0", "P0 面积"), ("P1", "P1 面积")):
        a = np.array([float(t[f].get(obj, {}).get("area") or 0) for f in fs])
        med = np.median(a[a > 0]) if (a > 0).any() else 1
        ax.plot(xs, a / max(1, med), lw=0.8, label=lab, color=("tab:blue" if obj == "P0"
                                                              else "tab:orange"))
    iou = [float(t[f].get("table", {}).get("table_iou") or "nan") for f in fs]
    ax.plot(xs, iou, lw=0.8, label="球台 IoU", color="tab:green")
    kp = []
    for f in fs:
        v = [float(t[f][o]["kp_in_rate"]) for o in ("P0", "P1")
             if o in t[f] and t[f][o]["kp_in_rate"]]
        kp.append(np.mean(v) if v else np.nan)
    ax.plot(xs, kp, lw=0.8, label="落在自己掩码里", color="tab:red")
    ck = os.path.join(seg_dir, "check.json")
    if os.path.isfile(ck):
        for a, b in json.load(open(ck, encoding="utf-8")).get("crossing", {}).get("segments", []):
            ax.axvspan(a, b, color="grey", alpha=0.25)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("秒")
    ax.legend(fontsize=6, ncol=4, loc="upper right")
    ax.set_title(name, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=DATA_ROOT + "/_wb_028")
    ap.add_argument("--db-ro", action="store_true", default=True)
    args = ap.parse_args()
    root = args.out_root
    out_root = os.path.join(root, "out")
    img_root = os.path.join(root, "img")
    os.makedirs(img_root, exist_ok=True)

    segs = [d for d in sorted(os.listdir(out_root))
            if os.path.isfile(os.path.join(out_root, d, "meta.json"))]
    by_video = defaultdict(dict)
    rendered = {}
    for s in segs:
        seg_dir = os.path.join(out_root, s)
        meta = json.load(open(os.path.join(seg_dir, "meta.json"), encoding="utf-8"))
        vid = meta.get("video_id")
        vpath = video_path_of(vid) if vid is not None else None
        if not vpath or not os.path.isfile(vpath):
            print("跳过 %s：找不到本机视频（video_id=%s）" % (s, vid))
            continue
        info = render_segment(s, seg_dir, os.path.join(img_root, s), vpath,
                              os.path.join(root, "pose"))
        png = os.path.join(img_root, s, s + "_timeline.png")
        timeline(seg_dir, s, png, meta["fps"])
        info["timeline"] = os.path.basename(png) if os.path.isfile(png) else None
        rendered[s] = info
        key = "v%s" % vid
        mode = "rp2" if meta.get("reprompt_sec") else "base"
        by_video[key][mode] = s
        print("画完 %s（%d 帧）" % (s, len(info["picks"])))

    # ---------------- HTML
    parts = []
    parts.append("""<!doctype html><html lang="zh"><head>
<script charset="utf-8" src="review35_autosave.js"></script><meta charset="utf-8">
<title>任务-028 SAM 2 核对</title>
<style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:18px} h2{font-size:15px;margin:18px 0 6px}
.seg{border:1px solid #ddd;border-radius:8px;padding:10px;margin:10px 0;background:#fff}
.grid{display:grid;grid-template-columns:repeat(6,1fr);gap:6px}
.cell{font-size:10px;color:#444}
.cell img{width:100%;border-radius:4px;display:block}
.btns button{margin-right:6px;padding:4px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
.btns button.on{background:#2d7ef7;color:#fff;border-color:#2d7ef7}
textarea{width:100%;height:44px;margin-top:6px;font-size:12px}
.tl{width:100%;max-width:1000px;border-radius:6px;margin:6px 0}
.note{font-size:12px;color:#666}
.tabs button{margin-right:6px;padding:3px 10px;border-radius:6px;border:1px solid #bbb;background:#fff;cursor:pointer}
.tabs button.on{background:#222;color:#fff}

/* 028 放大查看 2026-11-06：默认格子放大 + 点开看原图像素 */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:8px}
.cell{font-size:11px;color:#444}
.cell img,.tl{cursor:zoom-in}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.93);z-index:9999;display:none;align-items:center;justify-content:center;overflow:hidden}
#zoom.on{display:flex}
#zoom img{max-width:none;max-height:none;display:block;transform-origin:center center;user-select:none;-webkit-user-drag:none;cursor:grab}
#zoom img.dragging{cursor:grabbing}
#zoom .zbar{position:fixed;top:0;left:0;right:0;padding:9px 16px;color:#fff;background:rgba(0,0,0,.55);font-size:13px;z-index:2;pointer-events:none;white-space:nowrap}
#zoom .zclose{position:fixed;top:8px;right:14px;z-index:3;background:#f0c040;border:0;border-radius:6px;padding:7px 14px;font-weight:600;cursor:pointer}
#zoom .zbtn{position:fixed;top:50%;transform:translateY(-50%);z-index:3;background:rgba(255,255,255,.85);border:0;border-radius:6px;padding:14px 10px;font-size:20px;cursor:pointer}
#zoom .zprev{left:12px}
#zoom .znext{right:12px}
</style></head><body>
<h1>任务-028 SAM 2 核对页（只在本机看，不传任何地方）</h1>
<p class="note">图：球员 0 蓝色、球员 1 橙色、绿色半透明＝模型抠出来的结果；红框＝球台四角标定框，只是给模型的提示、不是抠图结果（所以它可能比绿色台面略高，不用管）；小白点是骨架关节点。
每段 12 张均匀抽帧 + 6 张最差帧（落在自己掩码里比例最低、球台交并比最低、交叉时刻）。
下面是「只提示一次」和「每 2 秒补提示」的切换。看完请点按钮、写备注，最后点最下面的导出。</p>
""")

    for key in sorted(by_video, key=lambda s: int(s[1:])):
        modes = by_video[key]
        parts.append('<h2>%s</h2><div class="seg" id="seg_%s">' % (key, key))
        parts.append('<div class="tabs">')
        for m, label in (("base", "只提示一次"), ("rp2", "每 2 秒补提示")):
            if m in modes:
                on = " on" if m == "base" or "base" not in modes else ""
                parts.append('<button data-v="%s" data-m="%s" class="tab%s">%s</button>'
                             % (key, m, on, label))
        parts.append("</div>")
        for m in ("base", "rp2"):
            if m not in modes:
                continue
            s = modes[m]
            info = rendered[s]
            disp = "" if m == "base" or "base" not in modes else "display:none"
            parts.append('<div class="var" id="var_%s_%s" style="%s">' % (key, m, disp))
            if info.get("timeline"):
                parts.append('<img class="tl" src="img/%s/%s">' % (s, info["timeline"]))
            parts.append('<div class="grid">')
            for f, fn, nums in info["picks"]:
                d = nums
                kp = d.get("P0", {}).get("kp_in_rate") or d.get("P1", {}).get("kp_in_rate") or ""
                ti = d.get("table", {}).get("table_iou") or ""
                parts.append('<div class="cell"><img src="img/%s/%s">'
                             '<div>f%d · %.2fs · kp %s · IoU %s</div></div>'
                             % (s, fn, f, f / info["fps"], kp, ti))
            parts.append("</div></div>")
        parts.append('<div class="btns" data-key="%s">' % key)
        for tag, label in (("person_ok", "人抠得对"), ("person_bad", "人抠错了"),
                           ("table_ok", "台子抠得对"), ("table_bad", "台子抠错了")):
            parts.append('<button data-tag="%s">%s</button>' % (tag, label))
        parts.append('<button data-tag="none" style="margin-left:12px">清空</button></div>')
        parts.append('<textarea data-note="%s" placeholder="备注（可选）"></textarea>' % key)
        parts.append("</div>")

    parts.append("""<p><button id="export" style="padding:6px 14px;border-radius:8px;
border:1px solid #2d7ef7;background:#2d7ef7;color:#fff;cursor:pointer">导出判断（JSON）</button></p>
<pre id="dump" style="font-size:11px;color:#555"></pre>
<script>
const KEY='sam28_judge_v1';
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function save(o){localStorage.setItem(KEY,JSON.stringify(o))}
function tagsOf(v){
  if(Array.isArray(v.tags)) return v.tags.filter(x=>typeof x==='string'&&x&&x!=='none');
  if(typeof v.tag==='string'&&v.tag&&v.tag!=='none') return [v.tag];
  return [];
}
function paint(){
  const o=load();
  document.querySelectorAll('.btns').forEach(box=>{
    const k=box.dataset.key, cur=tagsOf(o[k]||{});
    box.querySelectorAll('button[data-tag]').forEach(b=>{
      const t=b.dataset.tag;
      b.classList.toggle('on', t!=='none'&&cur.indexOf(t)>=0);
    });
  });
  document.querySelectorAll('textarea[data-note]').forEach(t=>{
    t.value=(o[t.dataset.note]||{}).note||'';
  });
  document.getElementById('dump').textContent=JSON.stringify(o,null,1);
}
document.querySelectorAll('.btns button[data-tag]').forEach(b=>{
  b.onclick=()=>{
    const k=b.closest('.btns').dataset.key, o=load(), t=b.dataset.tag;
    o[k]=o[k]||{};
    if(t==='none'){
      if(!window.confirm('确定清空这一段的判断和备注吗？清空前的内容已存在 判断_记录.jsonl 里，可以找回。')) return;
      o[k]={tags:[],note:''};
      const ta=document.querySelector('textarea[data-note="'+k+'"]');
      if(ta) ta.value='';
      window.__review35_clear=true;
      save(o);
      window.__review35_clear=false;
    }else{
      const cur=tagsOf(o[k]), i=cur.indexOf(t);
      if(i>=0) cur.splice(i,1); else cur.push(t);
      o[k].tags=cur; delete o[k].tag;
      save(o);
    }
    paint();
  };
});
document.querySelectorAll('textarea[data-note]').forEach(t=>{
  t.oninput=()=>{const k=t.dataset.note,o=load();o[k]=o[k]||{};o[k].note=t.value;save(o);};
});
document.querySelectorAll('.tab').forEach(b=>{
  b.onclick=()=>{const k=b.dataset.v,m=b.dataset.m;
    document.querySelectorAll('#seg_'+k+' .tab').forEach(x=>x.classList.toggle('on',x===b));
    document.querySelectorAll('#seg_'+k+' .var').forEach(v=>{
      v.style.display = v.id==='var_'+k+'_'+m ? '' : 'none';});
  };
});
document.getElementById('export').onclick=()=>{
  const blob=new Blob([JSON.stringify(load(),null,1)],{type:'application/json'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);
  a.download='sam28_judge.json';a.click();
};
paint();

/* 028 点击放大：原图像素 + 滚轮缩放 + 拖动 + 左右换张 + Esc 关闭 */
(function(){
 var box=document.createElement('div'); box.id='zoom';
 box.innerHTML='<div class="zbar" id="zbar"></div>'
  +'<button class="zclose" id="zclose" title="关闭 (Esc)">关闭 ×</button>'
  +'<button class="zbtn zprev" id="zprev" title="上一张">‹</button>'
  +'<button class="zbtn znext" id="znext" title="下一张">›</button>'
  +'<img id="zimg" alt="">';
 document.body.appendChild(box);
 var img=document.getElementById('zimg'), bar=document.getElementById('zbar');
 var group=[], idx=0, scale=1, dx=0, dy=0, dragging=false, sx=0, sy=0;
 function fit(){
   var w=img.naturalWidth||960, h=img.naturalHeight||540;
   return Math.min((window.innerWidth-80)/w, (window.innerHeight-120)/h, 2.5);
 }
 function apply(){ img.style.transform='translate('+dx+'px,'+dy+'px) scale('+scale+')'; }
 function label(){
   var it=group[idx];
   bar.innerHTML='第 '+(idx+1)+' / '+group.length+' 张　'
     +(it? it.getAttribute('src').split('/').pop():'')
     +'　原图 '+(img.naturalWidth||0)+'×'+(img.naturalHeight||0)
     +'　显示 '+Math.round(scale*100)+'%　滚轮缩放 / 拖动 / ←→ 换张 / Esc 关闭';
 }
 function show(i){
   if(!group.length) return;
   idx=(i+group.length)%group.length;
   img.src=group[idx].getAttribute('src');
   scale=fit(); dx=0; dy=0; apply(); label(); box.classList.add('on');
 }
 function close(){ box.classList.remove('on'); }
 function step(d){ if(group.length>1) show(idx+d); }
 document.addEventListener('click', function(e){
   var t=e.target;
   if(!t || t.tagName!=='IMG' || t.id==='zimg') return;
   if(!(t.matches('.cell img') || t.classList.contains('tl'))) return;
   var scope=t.closest('.var') || document;
   group=Array.prototype.slice.call(scope.querySelectorAll('.cell img, .tl'))
     .filter(function(x){return x.offsetParent!==null;});
   show(Math.max(0, group.indexOf(t)));
 });
 document.getElementById('zclose').onclick=close;
 box.addEventListener('click', function(e){ if(e.target===box) close(); });
 document.getElementById('zprev').onclick=function(e){e.stopPropagation();step(-1);};
 document.getElementById('znext').onclick=function(e){e.stopPropagation();step(1);};
 box.addEventListener('wheel', function(e){
   if(!box.classList.contains('on')) return;
   e.preventDefault();
   scale=Math.max(0.3, Math.min(6, scale*(e.deltaY<0?1.15:1/1.15)));
   apply(); label();
 }, {passive:false});
 box.addEventListener('mousedown', function(e){
   if(e.target!==img) return;
   dragging=true; img.classList.add('dragging');
   sx=e.clientX-dx; sy=e.clientY-dy; e.preventDefault();
 });
 window.addEventListener('mousemove', function(e){
   if(!dragging) return; dx=e.clientX-sx; dy=e.clientY-sy; apply();
 });
 window.addEventListener('mouseup', function(){dragging=false;img.classList.remove('dragging');});
 img.ondblclick=function(){ scale = scale>1.05 ? fit() : 2*fit(); dx=0; dy=0; apply(); label(); };
 document.addEventListener('keydown', function(e){
   if(!box.classList.contains('on')) return;
   if(e.key==='Escape') close();
   else if(e.key==='ArrowLeft') step(-1);
   else if(e.key==='ArrowRight') step(1);
 });
 img.addEventListener('load', function(){ scale=fit(); dx=0; dy=0; apply(); label(); });
})();
</script></body></html>""")

    html_path = os.path.join(root, "index.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

    # ---------------- 程序自检（不打开图）
    import re
    txt = open(html_path, encoding="utf-8").read()
    srcs = re.findall(r'<img[^>]+src="([^"]+)"', txt)
    missing = [s for s in srcs
               if not os.path.isfile(os.path.join(root, s.replace("/", os.sep)))
               or os.path.getsize(os.path.join(root, s.replace("/", os.sep))) == 0]
    print(json.dumps({"html": html_path, "img_refs": len(srcs), "missing": missing,
                      "segments": len(rendered),
                      "frames_per_seg": {k: len(v["picks"]) for k, v in rendered.items()}},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
