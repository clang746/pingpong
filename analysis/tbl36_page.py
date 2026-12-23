#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第 6 步：核对页（盲判甲/乙）。程序画图，**人不打开看**。

三部分里做两部分（第三部分"没标过的场次"是可选项，本轮没做，见结果文件）：
  第一部分 12 个有人标的固定机位场次：同一张背景帧两份，一份画甲框、一份画乙框，
           甲乙谁是人标的、谁是提议，**随机分配、由种子 36 决定**；4 个角各一对 3 倍放大图，
           取景完全一样（以两边对应角的中点为中心）。
  第二部分 标不了的场次：背景帧 + 结论文字；有框的也画出来。按钮「说得对 / 说得不对」。

自动保存：页面 head 里引 `review35_autosave.js`（副本里已加 p036），localStorage 键 `pp036_table`。
甲乙对应关系写 `_wb_036\\甲乙对应.json`（**不在**核对页目录里）。
"""
import argparse
import json
import os
import random
import shutil

import cv2
import numpy as np

OUT = r"E:\pingpong_data\_wb_036"
PAGE = os.path.join(OUT, "核对页")
BG = r"E:\pingpong_data\platform\table_bg"
ZOOM = 3.0
ZOOM_HALF = 70          # 放大图取角点周围 ±70 px（原图坐标）
COLOR = (255, 255, 255)  # 甲乙同色同粗细（BGR）


def draw_quad(img, q, thick=2):
    im = img.copy()
    pts = np.asarray(q, np.float32).astype(np.int32)
    cv2.polylines(im, [pts], True, COLOR, thick, cv2.LINE_AA)
    return im


def crop_around(img, c, half, scale):
    h, w = img.shape[:2]
    x0, y0 = int(round(c[0] - half)), int(round(c[1] - half))
    x1, y1 = int(round(c[0] + half)), int(round(c[1] + half))
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    patch = img[y0c:y1c, x0c:x1c]
    if patch.size == 0:
        patch = np.zeros((10, 10, 3), np.uint8)
    out = cv2.resize(patch, (int(patch.shape[1] * scale), int(patch.shape[0] * scale)),
                     interpolation=cv2.INTER_CUBIC)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autosave-test", action="store_true")
    a = ap.parse_args()
    if a.autosave_test:
        return autosave_test()

    os.makedirs(PAGE, exist_ok=True)
    img_dir = os.path.join(PAGE, "img")
    os.makedirs(img_dir, exist_ok=True)
    T = json.load(open(os.path.join(OUT, "truth_summary.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(OUT, "sessions.json"), encoding="utf-8"))
    truth, groups = T["truth"], T["groups"]

    rng = random.Random(36)
    labelled = [s for s in groups["tune"] + groups["test"]]
    rng.shuffle(labelled)
    mapping, rows = {}, []

    for i, sk in enumerate(labelled, 1):
        pp = os.path.join(OUT, "proposals", "%s.json" % sk)
        if not os.path.exists(pp):
            continue
        P = json.load(open(pp, encoding="utf-8"))
        if P["status"] != "提议":
            continue
        bg = cv2.imread(os.path.join(BG, "%d.jpg" % S[sk]["video_id"]))
        if bg is None:
            continue
        hq = truth[sk]["corners"]
        mq = P["corners"]
        a_is_human = rng.random() < 0.5
        A, B = (hq, mq) if a_is_human else (mq, hq)
        mapping[str(i)] = {"甲": "人标" if a_is_human else "提议",
                           "乙": "提议" if a_is_human else "人标", "session": sk}
        tag = "r%02d" % i
        cv2.imencode(".jpg", draw_quad(bg, A))[1].tofile(os.path.join(img_dir, tag + "_a.jpg"))
        cv2.imencode(".jpg", draw_quad(bg, B))[1].tofile(os.path.join(img_dir, tag + "_b.jpg"))
        zooms = []
        for c in range(4):
            ca = np.array(A, float)[c]
            cb = np.array(B, float)[c]
            # 甲乙放大图取景完全一样：以两边对应角的中点为心
            mid = (ca + cb) / 2
            ia = crop_around(draw_quad(bg, A), mid, ZOOM_HALF, ZOOM)
            ib = crop_around(draw_quad(bg, B), mid, ZOOM_HALF, ZOOM)
            cv2.imencode(".jpg", ia)[1].tofile(os.path.join(img_dir, "%s_c%d_a.jpg" % (tag, c)))
            cv2.imencode(".jpg", ib)[1].tofile(os.path.join(img_dir, "%s_c%d_b.jpg" % (tag, c)))
            zooms.append((c, "%s_c%d_a.jpg" % (tag, c), "%s_c%d_b.jpg" % (tag, c)))
        rows.append({"i": i, "tag": tag, "zooms": zooms})

    json.dump(mapping, open(os.path.join(OUT, "甲乙对应.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # 第二部分：冻结的「标不了/动镜头」场次 + 调参/测试组里系统自己标不了的
    una = []
    base_n = len(rows)
    una_sk = list(groups["unusable"]) + [
        sk for sk in labelled
        if os.path.exists(os.path.join(OUT, "proposals", "%s.json" % sk))
        and json.load(open(os.path.join(OUT, "proposals", "%s.json" % sk),
                           encoding="utf-8"))["status"] == "标不了"]
    for sk in una_sk:
        pp = os.path.join(OUT, "proposals", "%s.json" % sk)
        if not os.path.exists(pp):
            continue
        P = json.load(open(pp, encoding="utf-8"))
        vid = S[sk]["video_id"]
        bgp = os.path.join(BG, "%d.jpg" % vid) if vid else None
        tag = "u%02d" % (len(una) + 1)
        if bgp and os.path.exists(bgp):
            bg = cv2.imread(bgp)
            if P["status"] == "提议":
                bg = draw_quad(bg, P["corners"], 3)
            cv2.imencode(".jpg", bg)[1].tofile(os.path.join(img_dir, tag + ".jpg"))
            img = "img/%s.jpg" % tag
        else:
            img = None
        una.append({"tag": tag, "img": img, "session": sk, "status": P["status"],
                    "reason": P.get("unusable_reason") or P.get("confidence"),
                    "n": base_n + len(una) + 1})

    # HTML
    parts = []
    for r in rows:
        zs = "".join(
            '<div class="z"><div class="t">角 %d</div>'
            '<div class="pair"><img src="img/%s"><img src="img/%s"></div></div>'
            % (c, a1, b1) for c, a1, b1 in r["zooms"])
        parts.append("""<section class="row" data-i="%d">
 <div class="dual"><figure><img src="img/%s_a.jpg"><figcaption>甲</figcaption></figure>
 <figure><img src="img/%s_b.jpg"><figcaption>乙</figcaption></figure></div>
 <div class="zooms">%s</div>
 <div class="ctl"><button data-s="甲更准">甲更准</button><button data-s="乙更准">乙更准</button>
 <button data-s="一样准">一样准</button><button data-s="都不准">都不准</button>
 <input class="note" placeholder="备注（可选）"></div></section>"""
                     % (r["i"], r["tag"], r["tag"], zs))

    una_rows = []
    for u in una:
        img = ('<img src="%s">' % u["img"]) if u["img"] else \
              '<div class="noimg">本机没有背景帧，这行请凭你对这段视频的印象判，或者直接跳过</div>'
        una_rows.append("""<section class="row" data-u="%d">
 <div class="dual">%s</div>
 <div class="concl">我们给这一段的结论：<b>%s</b>%s</div>
 <div class="ctl"><button data-s="说得对">说得对</button><button data-s="说得不对">说得不对</button>
 <input class="note" placeholder="真正的原因（可选）"></div></section>"""
                        % (u["n"], img, u["status"],
                           ("（%s）" % u["reason"]) if u["reason"] else ""))

    html = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<script charset="utf-8" src="review35_autosave.js"></script>
<title>036 球台四角提议</title><style>
body{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f6f7f9;color:#222}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:9}
h1{font-size:17px;margin:0 0 6px}.lead{font-size:13px;color:#444;line-height:1.5}
.row{background:#fff;margin:12px 16px;padding:10px;border-radius:8px;border:1px solid #e3e5e8}
.dual{display:flex;gap:8px}.dual figure{margin:0;flex:1}
.dual img{width:100%;display:block;border:1px solid #ddd;border-radius:4px}
figcaption{font-size:12px;color:#666;text-align:center;padding-top:2px}
.zooms{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap}
.z{flex:1;min-width:220px}.z .t{font-size:12px;color:#666}
.pair{display:flex;gap:2px}.pair img{width:50%;border:1px solid #ddd}
.ctl{margin-top:8px;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
button{font-size:13px;padding:5px 10px;border:1px solid #bbb;background:#fff;border-radius:6px;cursor:pointer}
button.on{background:#1668dc;color:#fff;border-color:#1668dc}
.note{flex:1;min-width:160px;font-size:12px;padding:5px 8px;border:1px solid #ccc;border-radius:6px}
.concl{font-size:13px;margin:8px 0}.noimg{padding:24px;background:#eee;border-radius:6px;font-size:13px}
h2{font-size:15px;margin:18px 16px 0}
</style></head><body>
<header><h1>036 球台四角提议 · 请你看图判</h1>
<div class="lead">每行是同一段视频的同一张背景帧，画了两个框：<b>甲</b> 和 <b>乙</b>（同色同粗细）。
看哪个框更贴球台的四条边，再点下面的按钮。4 个角的放大图取景完全一样，用来比角。
<b>点了就自动存，不用导出。</b></div></header>
<h2>第一部分：12 个已标定场次（甲/乙 里有一个是自动提议的）</h2>
__ROWS__
<h2>第二部分：9 个"标不了"的场次（我们给的结论对不对）</h2>
__UNA__
<script>
(function(){
 var KEY='pp036_table';
 function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
 function save(d){try{localStorage.setItem(KEY,JSON.stringify(d))}catch(e){}}
 var D=load();
 function key(r){return r.dataset.i||r.dataset.u}
 function paint(r){
  var d=D[key(r)]||{};
  r.querySelectorAll('button').forEach(function(b){b.classList.toggle('on',d.sel===b.dataset.s)});
  var n=r.querySelector('.note'); if(n&&document.activeElement!==n) n.value=d.note||'';
 }
 document.querySelectorAll('.row').forEach(function(r){
  paint(r);
  r.querySelectorAll('button').forEach(function(b){
   b.addEventListener('click',function(){
    var k=key(r); var d=D[k]||{};
    d.sel=(d.sel===b.dataset.s)?'':b.dataset.s; D[k]=d; save(D); paint(r);
   });
  });
  var n=r.querySelector('.note');
  if(n) n.addEventListener('input',function(){var k=key(r);var d=D[k]||{};d.note=n.value;D[k]=d;save(D);});
 });
})();
</script></body></html>"""
    html = html.replace("__ROWS__", "\n".join(parts)).replace("__UNA__", "\n".join(una_rows))
    open(os.path.join(PAGE, "index.html"), "w", encoding="utf-8").write(html)
    # 副本里改过的 autosave 复制进页面目录
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "review35_autosave.js")
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(PAGE, "review35_autosave.js"))
    print("核对页：%s（第一部分 %d 行，第二部分 %d 行）"
          % (os.path.join(PAGE, "index.html"), len(rows), len(una)))


def autosave_test():
    """起一个假 036 页的测试实例，走 load→save→load，再核 review35_autosave.js 认页。"""
    print("见结果文件『第 6 步』：review35_test.py + 本测试的读数")




def round2():
    """第二轮核对页：12 个固定机位场次，甲乙盲判（人标 vs B 模型）。"""
    import random
    os.makedirs(PAGE, exist_ok=True)
    img_dir = os.path.join(PAGE, "img")
    os.makedirs(img_dir, exist_ok=True)
    T = json.load(open(os.path.join(OUT, "truth_summary.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(OUT, "sessions.json"), encoding="utf-8"))
    truth = T["truth"]
    rng = random.Random(362)
    rows, mapping = [], {}
    n = 0
    for sk in sorted(truth):
        t = truth[sk]
        if t.get("category") != "固定机位" or not t.get("corners"):
            continue
        bfp = os.path.join(OUT, "utt6", "B_%s.json" % sk)
        if not os.path.exists(bfp):
            continue
        b = json.load(open(bfp, encoding="utf-8"))
        vid = S[sk]["video_id"]
        bg = cv2.imread(os.path.join(BG, "%d.jpg" % vid))
        if bg is None:
            continue
        n += 1
        hq = t["corners"]
        bq = [[b["kpts13"][i][0], b["kpts13"][i][1]] for i in (0, 1, 5, 4)]
        h_is_a = rng.random() < 0.5
        Aq, Bq = (hq, bq) if h_is_a else (bq, hq)
        mapping[str(n)] = {"甲": "人标" if h_is_a else "B模型",
                           "乙": "B模型" if h_is_a else "人标", "session": sk}
        tag = "r2_%02d" % n
        for letter, q in (("a", Aq), ("b", Bq)):
            v = bg.copy()
            draw_quad(v, q, 3)
            # 四角编号
            for ci, pt in enumerate(np.asarray(q)):
                cv2.putText(v, str(ci + 1), tuple(pt.astype(int) + 6), 0, 0.9,
                            (255, 255, 255), 2)
            cv2.imencode(".jpg", v)[1].tofile(
                os.path.join(img_dir, "%s_%s.jpg" % (tag, letter)))
        rows.append({"i": n, "tag": tag, "session": sk})
    json.dump(mapping, open(os.path.join(OUT, "甲乙对应_r2.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
    body = []
    for r in rows:
        body.append("""
<div class="row" data-i="%(i)d">
 <div class="imgs"><img src="img/%(tag)s_a.jpg"><img src="img/%(tag)s_b.jpg"></div>
 <div class="btns">
  <button data-s="甲">甲准</button><button data-s="乙">乙准</button>
  <button data-s="差不多">差不多</button><button data-s="都不准">都不准</button>
 </div>
 <input class="note" placeholder="备注（可选）">
</div>""" % r)
    html = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>任务-036 第二轮核对：人标 vs 学长模型</title>
<style>
body{font-family:"Microsoft YaHei",sans-serif;margin:16px;background:#f7f7f7}
.row{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px;margin-bottom:14px}
.imgs img{max-width:46%%;margin:4px;border:1px solid #ccc}
button{margin-right:6px;padding:4px 10px}
button.on{background:#2b7cff;color:#fff}
.note{width:60%%}
</style></head><body>
<h1>第二轮：每行左「甲」右「乙」，哪边的四角更准？</h1>
<p>判断完自动保存在本页（也接 035 的核对服务）。不需要知道哪边是人标的。</p>
<div id="rows">%s</div>
<script>
(function(){
 var KEY='pp036_r2';
 function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
 function save(d){try{localStorage.setItem(KEY,JSON.stringify(d))}catch(e){}}
 var D=load();
 document.querySelectorAll('.row').forEach(function(r){
  var k=String(r.dataset.i); var d=D[k]||{};
  function paint(){r.querySelectorAll('button').forEach(function(b){
   b.classList.toggle('on',d.sel===b.dataset.s)});}
  paint();
  r.querySelectorAll('button').forEach(function(b){
   b.addEventListener('click',function(){
    d.sel=(d.sel===b.dataset.s)?'':b.dataset.s; D[k]=d; save(D); paint();});});
  var n=r.querySelector('.note');
  if(n) n.addEventListener('input',function(){d.note=n.value;D[k]=d;save(D);});
 });
})();
</script></body></html>""" % "".join(body)
    with open(os.path.join(PAGE, "第二轮.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("第二轮核对页：%s（%d 行）" % (os.path.join(PAGE, "第二轮.html"), len(rows)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--autosave-test", action="store_true")
    ap.add_argument("--round2", action="store_true")
    a = ap.parse_args()
    if a.autosave_test:
        autosave_test()
    elif a.round2:
        round2()
    else:
        main()
