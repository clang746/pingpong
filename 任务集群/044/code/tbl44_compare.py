# -*- coding: utf-8 -*-
"""036（13 点模型） vs 千问（Qwen3-VL + SAM2） vs 人工标注 —— 三图并列。

用户 2026-11-11 23:08：线太多，只保留人工标注 / 千问最终标注 / 036 标注，
分三张图并列展示；且之前把人标画在千问的清晰帧上，部分场次人标跑到台面外。

修正：每个标注画在**它自己对应的那张底图**上——
  · 人工标注 : tbl44_index.json 的 bg 字段（标注时的底图）
  · 036      : _wb_036/upload_bg/<video_id>.jpg（b36 四角所在图）
  · 千问     : 各自跑的那张图；两版（清晰帧/中值背景）都算残差，
               取贴白线残差更小的一版作为「千问最终标注」，只画一条绿线。

用法：python analysis/tbl44_compare.py
"""
import base64
import html as H
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G      # noqa: E402
import tbl44_index as IDX   # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
CI = [0, 1, 4, 5]


def jload(p, default=None):
    if not os.path.exists(p):
        return default if default is not None else []
    return json.load(open(p, encoding="utf-8"))


def line_resid(gray, q, search=5.0):
    d, w, _ = G.edge_residuals(gray, q, search=search, n_per_edge=26)
    m = w > 0
    if m.sum() < 8:
        return None, float(w.mean())
    return float(np.median(np.abs(d[m]))), float(w.mean())


def scale(q, src_wh, dst_wh):
    p = np.asarray(q, float).copy()
    p[:, 0] *= dst_wh[0] / src_wh[0]
    p[:, 1] *= dst_wh[1] / src_wh[1]
    return p


def load_anno(path, quad, rec_wh):
    """载入底图，把四角从记录坐标缩放到实际图尺寸。返回 (img, quad) 或 (None, None)。"""
    img = G.imread_safe(path)
    if img is None:
        return None, None
    h, w = img.shape[:2]
    if rec_wh and (rec_wh[0] != w or rec_wh[1] != h):
        quad = scale(quad, rec_wh, (w, h))
    return img, np.asarray(quad, float)


def panel(im, quads, pts=None, max_w=560):
    """quads: [(BGR 颜色, 四边形, 线宽)]；pts: (13点, 四角下标)"""
    out = im.copy()
    if pts is not None:
        k, ci = pts
        for i, (x, y) in enumerate(k):
            c = (0, 235, 90) if i in ci else (185, 185, 185)
            cv2.circle(out, (int(x), int(y)), 4 if i in ci else 2, c, -1)
    for col, q, th in quads:
        cv2.polylines(out, [np.asarray(q, np.int32)], True, col, th)
    if out.shape[1] > max_w:
        s = max_w / out.shape[1]
        out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


CSS = """
:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8ee;--dim:#8b93a7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
 font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(15,17,21,.96);
 backdrop-filter:blur(8px);border-bottom:1px solid #262b36;padding:12px 20px}
h1{margin:0 0 6px;font-size:18px;font-weight:600}
.stat{color:var(--dim);font-size:13px}.stat b{color:var(--fg)}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:12.5px}
.sw{width:11px;height:11px;border-radius:2px;display:inline-block;margin-right:4px}
main{padding:16px 20px 60px;display:grid;gap:16px;
 grid-template-columns:repeat(auto-fill,minmax(1040px,1fr))}
.card{background:var(--card);border:1px solid #262b36;border-radius:10px;overflow:hidden}
.hd{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:8px 12px;flex-wrap:wrap}
.badge{font-size:12px;padding:2px 9px;border-radius:999px;white-space:nowrap}
.b-q{background:rgba(34,211,238,.15);color:#22d3ee}
.b-b{background:rgba(52,211,153,.15);color:#34d399}
.b-dim{background:rgba(139,147,167,.15);color:var(--dim)}
.three{display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px;background:#000}
.tile{position:relative;cursor:zoom-in;line-height:0}
.tile img{width:100%;display:block}
.tile span{position:absolute;left:0;bottom:0;background:rgba(0,0,0,.7);
 color:#fff;font-size:11px;padding:2px 7px;line-height:1.4}
table{width:100%;border-collapse:collapse;font-size:12.5px;color:var(--dim);padding:6px 12px}
td{padding:2px 12px}td:last-child{text-align:right;color:var(--fg);font-variant-numeric:tabular-nums}
#lb{position:fixed;inset:0;background:#000;z-index:99;display:none;overflow:auto;cursor:zoom-out}
#lb.on{display:block}#lb img{width:100%;display:block}
"""


def main():
    idx = jload(os.path.join(OUT, "tbl44_index.json"), {})
    b36 = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "b36.json"))}
    qwen_new = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "qwen_sharp.json"))
                if r.get("ok")}
    qwen_old = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "qwen_sam.json"))
                if r.get("ok")}
    print("036 %d 场 / 千问(清晰帧) %d 场 / 千问(中值背景) %d 场"
          % (len(b36), len(qwen_new), len(qwen_old)))

    cards = []
    win_q = win_b = tie = 0
    for sk in sorted(k for k in idx if idx[k].get("corners")):
        v = idx[sk]
        rb = b36.get(sk)

        # ---- 人工标注：画在标注时的底图上 ----
        hum_img = hum_q = None
        hum_res = None
        if v.get("bg") and os.path.exists(v["bg"]):
            hum_img, hum_q = load_anno(v["bg"], v["corners"], (v["W"], v["H"]))
            if hum_img is not None:
                gray = cv2.cvtColor(hum_img, cv2.COLOR_BGR2GRAY)
                hum_res, _ = line_resid(gray, hum_q)

        # ---- 036：画在 upload_bg 上 ----
        b_img = b_q = None
        b_kpts = None
        b_res = None
        ar_b = None
        ok_b = False
        if rb:
            bp = os.path.join(DATA_ROOT + "/_wb_036/upload_bg",
                              "%s.jpg" % rb["video_id"])
            if os.path.exists(bp):
                b_img, b_q = load_anno(bp, rb["quad"], (rb["W"], rb["H"]))
                if b_img is not None:
                    gray = cv2.cvtColor(b_img, cv2.COLOR_BGR2GRAY)
                    b_res, _ = line_resid(gray, b_q)
            q = np.asarray(rb["quad"], float)
            area = abs(cv2.contourArea(q.astype(np.float32))) / (rb["W"] * rb["H"])
            L = np.array([np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)])
            ar_b = float(max(L[0], L[2]) / max(min(L[0], L[2]), 1e-6))
            ok_b = bool(1.35 <= ar_b <= 2.35 and area >= 0.04
                        and v.get("kind") == "fixed")
            if b_img is not None:
                b_kpts = scale(np.asarray(rb["kpts"], float)[:, :2],
                               (rb["W"], rb["H"]),
                               (b_img.shape[1], b_img.shape[0]))

        # ---- 千问：两版各算残差（各自底图），取更小者为「最终标注」 ----
        cand = []
        for tag, rec in (("清晰帧重跑版", qwen_new.get(sk)),
                         ("中值背景版", qwen_old.get(sk))):
            if not rec:
                continue
            if tag == "清晰帧重跑版":
                sf = jload(os.path.join(OUT, "diag", "sharp_filter.json"))
                sfm = {os.path.basename(r["dir"]): r for r in sf}
                p = (sfm.get(G.dir_of(sk)) or {}).get("best", {}).get("path")
            else:
                p = os.path.join(OUT, "data", G.dir_of(sk), "_medbg.jpg")
            if not p or not os.path.exists(p):
                continue
            img, qq = load_anno(p, rec["best"]["quad"], (rec["W"], rec["H"]))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            res, _ = line_resid(gray, qq)
            cand.append(dict(tag=tag, img=img, quad=qq, res=res, path=p))
        cand = [c for c in cand if c["res"] is not None]
        qw = min(cand, key=lambda c: c["res"]) if cand else None

        # ---- 裁决（036 vs 千问最终版，各自底图上的贴白线残差） ----
        if b_res is not None and qw is not None:
            if qw["res"] < b_res - 0.15:
                verdict, vcls = "千问更贴白线", "b-q"
                win_q += 1
            elif b_res < qw["res"] - 0.15:
                verdict, vcls = "036 更贴白线", "b-b"
                win_b += 1
            else:
                verdict, vcls = "基本持平", "b-dim"
                tie += 1
        else:
            verdict, vcls = "证据不足", "b-dim"

        # ---- 三张并列图：各自底图，各一条标注 ----
        tiles = []
        if hum_img is not None:
            t = panel(hum_img, [((60, 60, 255), hum_q, 2)])
            tiles.append('<div class="tile" onclick="zoom(this)">'
                         '<img src="data:image/jpeg;base64,%s">'
                         '<span>① 人工标注（红 · 标注时底图）</span></div>' % t)
        else:
            tiles.append('<div class="tile"><span>① 人工标注：底图缺失</span></div>')
        if qw is not None:
            t = panel(qw["img"], [((0, 235, 0), qw["quad"], 2)])
            tiles.append('<div class="tile" onclick="zoom(this)">'
                         '<img src="data:image/jpeg;base64,%s">'
                         '<span>② 千问最终（绿 · %s，残差最小）</span></div>'
                         % (t, qw["tag"]))
        else:
            tiles.append('<div class="tile"><span>② 千问：无有效结果</span></div>')
        if b_img is not None and ok_b:
            t = panel(b_img, [((0, 255, 255), b_q, 2)], pts=(b_kpts, CI))
            note = "③ 036（黄线四角 + 绿点13关键点 · 其底图）"
        elif b_img is not None:
            t = panel(b_img, [], pts=(b_kpts, CI))
            note = "③ 036（未检出台面，不画四角；绿点=13关键点）"
        else:
            t = None
            note = "③ 036：底图缺失"
        tiles.append('<div class="tile"%s><img src="data:image/jpeg;base64,%s">'
                     '<span>%s</span></div>'
                     % (' onclick="zoom(this)"' if t else "",
                        t or "", note))

        fmt = lambda x: "—" if x is None else "%.2f px" % x
        cards.append(
            '<div class="card"><div class="hd"><b>%s</b>'
            '<span class="badge b-dim">%s</span><span class="badge %s">%s</span></div>'
            '<div class="three">%s</div>'
            '<table>'
            '<tr><td>贴白线残差 · 人工标注（各自底图）</td><td>%s</td></tr>'
            '<tr><td>贴白线残差 · 千问最终标注</td><td>%s</td></tr>'
            '<tr><td>贴白线残差 · 036</td><td>%s</td></tr>'
            '<tr><td>036 自洽判据</td><td>%s</td></tr>'
            '</table></div>'
            % (H.escape(sk), v.get("kind") or "-", vcls, verdict,
               "".join(tiles), fmt(hum_res),
               fmt(qw["res"]) if qw else "—", fmt(b_res),
               ("✓ 长宽比 %.2f" % ar_b if ok_b else
                "✗ 长宽比 %.1f（未检出）" % ar_b if ar_b is not None else "—")))
        print("  %-28s 人标=%s  千问=%s  036=%s  → %s"
              % (sk, fmt(hum_res),
                 fmt(qw["res"]) if qw else "—", fmt(b_res), verdict))

    head = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>036 vs 千问 vs 人工标注 · 三图并列</title><style>%s</style></head><body>
<header><h1>036（13 点模型） vs 千问（Qwen3-VL + SAM2） vs 人工标注
 <span class="stat">— %d 场，三图并列</span></h1>
<div class="stat">每张图各画在<b>该标注自己对应的底图</b>上（人标用标注时底图、036 用它的
 upload_bg、千问用它跑的那张图），不会再出现「人标跑到台面外」的错位。
 每张图只有一条标注。裁决用「贴白线残差」，越小越贴台面，不依赖人工标注。</div>
<div class="stat" style="margin-top:5px">结果：千问更贴 <b>%d</b> 场 · 036 更贴 <b>%d</b> 场 · 持平 <b>%d</b> 场</div>
<div class="legend">
 <span><i class="sw" style="background:#ff3b30"></i>红=人工标注</span>
 <span><i class="sw" style="background:#00eb5a"></i>绿=千问最终标注（两版中残差更小者）</span>
 <span><i class="sw" style="background:#fbbf24"></i>黄=036 四角</span>
 <span><i class="sw" style="background:#00ff00"></i>绿点=036 的 13 关键点</span>
 <span class="stat">点图放大</span></div></header><main>""" % (
        CSS, len(cards), win_q, win_b, tie)
    tail = """</main><div id="lb" onclick="this.classList.remove('on')"></div>
<script>function zoom(el){var lb=document.getElementById('lb');
lb.innerHTML='<div>'+el.innerHTML+'</div>';lb.classList.add('on')}</script></body></html>"""
    html = head + "".join(cards) + tail
    d = os.path.join(OUT, "对比台")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "index.html")
    open(p, "w", encoding="utf-8").write(html)
    print("\n页面 → %s（%.1f KB）" % (p, os.path.getsize(p) / 1024))
    print("千问更贴 %d / 036 更贴 %d / 持平 %d" % (win_q, win_b, tie))


if __name__ == "__main__":
    main()
