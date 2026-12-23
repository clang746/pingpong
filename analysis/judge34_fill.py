#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 7 步：放行的替用户填，其余做成一页待复核。

规矩（照任务单）：
  1. 用户判过的，一律原样保留用户的答案（source=user）；
  2. 只有「被放行的路线」在「被放行的类别」里、且不是弃权、不是低置信，才填模型答案；
  3. 两条路线都放行但答案不同 → 不填，进待复核；
  4. 其余 → source=空，进待复核。

输出：
  _wb_034\\骨架判断_合并.csv      82 行
  _wb_034\\待复核.html            只有 source=空 的帧（盲判，键名 pp034_review）
  _wb_034\\复核图\\rNN_a|b|c.jpg   匿名图，页面里看不到模型名

命令：
  python analysis/judge34_fill.py --cfg analysis/judge34_cfg_pose025.json \
      --out E:/pingpong_data/_wb_034 --agree E:/pingpong_data/_wb_034/一致率.csv
"""

import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MODELS = ("balanced", "performance", "wholebody")
ZH = ("甲", "乙", "丙")
IMG_SUB = "复核图"


def key_of(r):
    return (r["category"], str(r["video_id"]), str(int(float(r["frame"]))))


def load_user(paths):
    paths = [p for p in paths if os.path.isfile(p)]
    paths.sort(key=lambda p: os.path.getmtime(p))
    user = {}
    for p in paths:
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            c = (r.get("choice") or "").strip()
            if c:
                user[key_of(r)] = c
    return user, paths


def load_judge(path):
    if not path or not os.path.isfile(path):
        return {}
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out[key_of(r)] = {"choice": (r.get("choice") or "abstain").strip() or "abstain",
                          "reason": r.get("reason") or "",
                          "confidence": r.get("confidence") or ""}
    return out


def load_verdict(agree_csv):
    """从 一致率.csv 读路线级和类别级的判定。"""
    route, cls = {}, {}
    if not agree_csv or not os.path.isfile(agree_csv):
        return route, cls
    for r in csv.DictReader(open(agree_csv, encoding="utf-8-sig")):
        lab = r.get("路线/类别", "")
        ok = (r.get("判定", "") == "放行")
        if " / " in lab:
            name, cat = lab.split(" / ", 1)
            if name not in cls:
                cls[name] = {}
            cls[name][cat] = ok
        else:
            route[lab] = ok
    return route, cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=os.path.join(HERE, "judge34_cfg_pose025.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--agree", default="")
    ap.add_argument("--v", action="append", default=[], help="名字=路径，可多次")
    ap.add_argument("--t", default="", help="judge_T.csv")
    ap.add_argument("--render", type=int, default=1)
    ap.add_argument("--render-index", default="",
                    help="第 3 步的 render_index.json；给了就只保留能渲染的帧")
    args = ap.parse_args()

    cfg = json.load(open(args.cfg, encoding="utf-8"))
    work = cfg["inputs"]["frames_csv"]
    workdir = os.path.dirname(work) or "."
    rows = list(csv.DictReader(open(work, encoding="utf-8-sig")))
    if args.render_index and os.path.isfile(args.render_index):
        idx = json.load(open(args.render_index, encoding="utf-8"))
        have = {(str(r["video_id"]), str(int(r["frame"]))) for r in idx}
        n0 = len(rows)
        rows = [r for r in rows if (str(r["video_id"]), str(int(r["frame"]))) in have]
        print("考题 %d 行，能渲染 %d 行，剔掉 %d 行（渲染/对齐失败）"
              % (n0, len(rows), n0 - len(rows)), flush=True)
    print("考题 %d 行" % len(rows), flush=True)

    user, ups = load_user(cfg["inputs"]["user_csv"])
    print("用户判过 %d 帧（%s）" % (len(user), [os.path.basename(p) for p in ups]))

    vjudges = {}
    for spec in args.v:
        name, path = spec.split("=", 1)
        vjudges[name] = load_judge(path)
    tjudge = load_judge(args.t) if args.t else {}
    print("V 路线 %d 条，T 路线 %s" % (len(vjudges), "有" if tjudge else "无"))

    route_ok, cls_ok = load_verdict(args.agree)
    print("路线放行：%s" % json.dumps(route_ok, ensure_ascii=False))

    def passed(route_name, cat, k, rec):
        """这条路线在这一类这一帧能不能替用户填。"""
        if not route_ok.get(route_name, False):
            return False
        if not cls_ok.get(route_name, {}).get(cat, False):
            return False
        if not rec or rec["choice"] in ("abstain", "", None):
            return False
        if "低置信" in (rec["reason"] or ""):
            return False
        return True

    merged, need_review = [], []
    for r in rows:
        k = key_of(r)
        base = {"category": r["category"], "video_id": r["video_id"], "frame": r["frame"],
                "t": r.get("t", "")}
        if k in user:
            merged.append(dict(base, choice=user[k], note="", source="user",
                               confidence="", v_choice="", t_choice=""))
            continue
        cands = {}
        for name, j in vjudges.items():
            rec = j.get(k)
            if passed(name, r["category"], k, rec):
                cands["V:" + name] = rec["choice"]
        rec_t = tjudge.get(k)
        if passed("老师ViTPose+", r["category"], k, rec_t):
            cands["T"] = rec_t["choice"]
        uniq = set(cands.values())
        if len(uniq) == 1:
            choice = uniq.pop()
            src = "+".join(sorted(cands))
            conf = ""
            merged.append(dict(base, choice=choice, note="", source=src,
                               confidence=conf,
                               v_choice=cands.get("V:" + list(vjudges)[0], "") if vjudges else "",
                               t_choice=cands.get("T", "")))
        else:
            merged.append(dict(base, choice="", note="", source="",
                               confidence="",
                               v_choice=" / ".join(sorted(set(
                                   x for kk, x in cands.items() if kk.startswith("V:")))),
                               t_choice=cands.get("T", "")))
            need_review.append(r)

    outp = os.path.join(args.out, "骨架判断_合并.csv")
    with open(outp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "frame", "t", "choice", "note",
                                          "source", "confidence", "v_choice", "t_choice"])
        w.writeheader(); w.writerows(merged)
    n_fill = sum(1 for r in merged if r["source"] not in ("", "user"))
    n_user = sum(1 for r in merged if r["source"] == "user")
    print(json.dumps({"合并表": len(merged), "用户原答案": n_user,
                      "替他填": n_fill, "留给他": len(merged) - n_user - n_fill},
                     ensure_ascii=False), flush=True)

    if not args.render or not need_review:
        return 0

    # ---------- 渲染匿名图 ----------
    import cv2
    import judge34_render as R

    imgdir = os.path.join(args.out, IMG_SUB)
    os.makedirs(imgdir, exist_ok=True)
    cands_data = {m: R.load_npz(os.path.join(workdir, "res_platform" if m == "balanced"
                                             else "res_local", "%s.npz" % m))
                  for m in MODELS}
    anchor = R.load_npz(os.path.join(workdir, "anchor.npz"))
    aidx = R.index_of(anchor)
    import sqlite3
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro", uri=True)
    vmap = {str(v): p for v, p in con.execute("select id, stored_path from videos")}
    con.close()

    # 盲顺序：每行随机排甲乙丙（固定种子，重跑一样）
    rng = np.random.RandomState(3407)
    plan = []
    for i, r in enumerate(need_review):
        order = list(MODELS)
        rng.shuffle(order)
        plan.append({"row": i, "src": r, "order": order})

    byvid = collections.defaultdict(list)
    for p in plan:
        byvid[str(p["src"]["video_id"])].append(p)

    made = 0
    for vid, ps in sorted(byvid.items()):
        vp = vmap.get(vid)
        if not vp or not os.path.isfile(vp):
            print("缺视频 %s" % vid); continue
        frames, _ = R.read_frames(vp, {int(p["src"]["frame"]) for p in ps})
        for p in ps:
            f = int(p["src"]["frame"])
            img = frames.get(f)
            if img is None:
                continue
            fn = "%s_%06d.jpg" % (vid, f)
            ai = aidx.get(fn)
            if ai is None:
                c = [x for x in anchor["files"] if x.startswith("%s_%06d" % (vid, f))]
                ai = anchor["files"].index(c[0]) if c else None
            if ai is None:
                continue
            box = R.crop_box(anchor["k"][ai], anchor["s"][ai], img.shape[1], img.shape[0])
            if box is None:
                continue
            imgs, _ = R.render_one(img, box, cands_data, anchor, anchor["files"][ai])
            for k in range(3):
                pth = os.path.join(imgdir, "r%03d_%s.jpg" % (p["row"], "abc"[k]))
                cv2.imencode(".jpg", imgs[p["order"][k]],
                             [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(pth)
            made += 1
        print("  渲染 %s：%d 帧" % (vid, len(ps)), flush=True)
    print("渲染完成 %d 帧" % made, flush=True)

    # ---------- 页面 ----------
    body = []
    for p in plan:
        i = p["row"]; r = p["src"]
        k = key_of(r)
        note_bits = []
        for name, j in vjudges.items():
            rec = j.get(k)
            if rec and rec["reason"]:
                note_bits.append("%s：%s" % (name, rec["reason"][:80]))
        if tjudge.get(k, {}).get("reason"):
            note_bits.append("老师：%s" % tjudge[k]["reason"][:100])
        note = " ｜ ".join(note_bits) or "（这一帧两条路线都没给答案）"
        cells = "".join('<div class="p"><img src="%s/r%03d_%s.jpg"><div class="lab">%s</div></div>'
                        % (IMG_SUB, i, "abc"[k2], ZH[k2]) for k2 in range(3))
        btns = "".join('<button class="m" data-m="%s">%s最准</button>' % (ZH[k2], ZH[k2])
                       for k2 in range(3))
        body.append("""<div class="row" data-i="%d">
<div class="head"><b>%s</b> · v%s · f%s · %ss</div>
<div class="panels">%s</div>
<div class="why">模型怎么说（只供参考）：%s</div>
<div class="ctl">%s<button class="m" data-m="tie">都差不多</button>
<button class="m" data-m="bad">都不准</button>
<input class="note" placeholder="备注（可选）"></div></div>"""
                    % (i, r["category"], r["video_id"], r["frame"], r.get("t", ""),
                       cells, note, btns))

    page = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>任务-034 待复核（%d 张，盲判）</title><style>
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
.why{font-size:12px;color:#7a5b00;background:#fffbe6;border:1px solid #ffe58f;border-radius:6px;padding:5px 8px;margin-top:6px}
.ctl{margin-top:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.note{flex:1;min-width:180px;font-size:12px;padding:5px 8px;border:1px solid #ccc;border-radius:6px}
</style></head><body>
<header><h1>任务-034 · 待复核 %d 张（看不到模型名）</h1>
<div class="bar"><span><b>模型的话只供参考，请以你看到的为准。</b>判完点「导出」，把 <b>骨架判断_复核_raw.csv</b> 放进 <code>E:\\pingpong_data\\_wb_034\\</code>。</span>
<button class="primary" onclick="exp()">导出 骨架判断_复核_raw.csv</button>
<button onclick="clr()">清空</button><span id="stat" style="color:#666"></span></div></header>
__BODY__
<script>
const KEY='pp034_review';let S={};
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
 const out=['category,video_id,frame,t,choice,note,blind'];
 document.querySelectorAll('.row').forEach(r=>{
  const i=+r.dataset.i,v=S[i]||{},d=MAP[i];
  out.push([d.category,d.video_id,d.frame,d.t,(v.sel||''),(v.note||'').replace(/,/g,'，'),1].join(','));
 });
 const b=new Blob(['\\ufeff'+out.join('\\n')],{type:'text/csv;charset=utf-8'});
 const a=document.createElement('a');a.href=URL.createObjectURL(b);
 a.download='骨架判断_复核_raw.csv';a.click();
}
paint();
</script></body></html>""" % (len(plan), len(plan))
    page = page.replace("__BODY__", "\n".join(body)).replace("__MAP__", json.dumps(
        [{"category": p["src"]["category"], "video_id": p["src"]["video_id"],
          "frame": p["src"]["frame"], "t": p["src"].get("t", "")} for p in plan],
        ensure_ascii=False))
    hp = os.path.join(args.out, "待复核.html")
    with open(hp, "w", encoding="utf-8") as f:
        f.write(page)

    # 页面自检
    import re
    srcs = re.findall(r'<img[^>]+src="([^"]+)"', page)
    missing = [s for s in srcs if not os.path.isfile(os.path.join(args.out, s.replace("/", os.sep)))]
    leaked = len(re.findall(r"balanced|performance|wholebody", page))
    print(json.dumps({"html": hp, "rows": len(plan), "img_refs": len(srcs),
                      "missing": len(missing), "模型名泄漏": leaked}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
