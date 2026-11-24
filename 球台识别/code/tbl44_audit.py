# -*- coding: utf-8 -*-
"""球台标注大样本验收页：每场抽首/中/末 3 帧画最终四角。

固定机位场次：同一四角画在 3 个不同时刻——三帧都贴边才算真的准。
012/014（相机在动）：显示全部逐帧手标推算结果。
017 无效 / wang_demo 缺视频：单独说明。
输出 _wb_044/验收页/index.html。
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
import tbl44_geom as G  # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
FRAMES = os.path.join(OUT, "点角页", "frames")


def jload(p, default=None):
    try:
        with io_open(p) as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}


import io as _io  # noqa: E402


def io_open(p):
    return _io.open(p, encoding="utf-8")


def b64(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def tile(img_b64, cap):
    return ('<div class="t" onclick="zoom(this)">'
            '<img src="data:image/jpeg;base64,%s"><span>%s</span></div>'
            % (img_b64, H.escape(cap)))


def draw_quad(img, quad, color=(0, 235, 0)):
    q = np.asarray(quad, float)
    cv2.polylines(img, [q.astype(np.int32)], True, color, 2)
    for p in q:
        cv2.circle(img, (int(p[0]), int(p[1])), 4, color, -1)
    return img


CSS = """
body{font-family:'Segoe UI',system-ui,sans-serif;background:#f2f4f8;margin:0;padding:20px}
header{background:#fff;border-radius:10px;padding:16px 20px;margin-bottom:16px;
 box-shadow:0 1px 4px rgba(0,0,0,.08)}
h1{font-size:20px;margin:0 0 8px}
h2{font-size:16px;margin:22px 0 10px;color:#333}
.stat{font-size:13px;color:#555;line-height:1.7}
.legend{font-size:13px;color:#444;margin-top:8px}
.sw{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:4px}
.card{background:#fff;border-radius:10px;padding:12px 14px;margin-bottom:14px;
 box-shadow:0 1px 4px rgba(0,0,0,.08)}
.hd{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.hd b{font-size:14px}
.badge{font-size:11px;padding:2px 8px;border-radius:10px;background:#eef;color:#335}
.b-good{background:#e2f7e8;color:#177a3d}
.b-warn{background:#fdf1e2;color:#a05a00}
.b-dim{background:#eee;color:#666}
.row{display:flex;gap:10px;flex-wrap:wrap}
.t{flex:1 1 30%;min-width:240px;cursor:zoom-in;position:relative}
.t img{width:100%;border-radius:6px;border:1px solid #ddd;display:block}
.t span{font-size:11px;color:#666;display:block;margin-top:3px}
#ov{display:none;position:fixed;inset:0;background:rgba(0,0,0,.82);z-index:99;
 align-items:center;justify-content:center;cursor:zoom-out}
#ov img{max-width:96vw;max-height:94vh}
.dim{font-size:12px;color:#777}
"""


def main():
    final_raw = jload(os.path.join(OUT, "diag", "final_corners.json"))
    final = ({r["sk"]: r for r in final_raw} if isinstance(final_raw, list)
             else final_raw)
    sharp = {r["sk"]: r for r in jload(os.path.join(OUT, "diag", "sharp_filter.json"), [])}
    manual = jload(os.path.join(OUT, "diag", "manual_infer.json"))
    invalid = jload(os.path.join(OUT, "diag", "invalid_sessions.json"))

    manual_sks = set(manual.keys())
    invalid_sks = set(invalid.keys())

    fixed_cards, manual_cards, other_cards = [], [], []
    n_img = 0

    for sk in sorted(final.keys()):
        x = final[sk]
        if sk in manual_sks:
            continue                     # 逐帧场次单独出卡
        if not x.get("annotated") or not x.get("quad"):
            other_cards.append(
                '<div class="card"><div class="hd"><b>%s</b>'
                '<span class="badge b-dim">无标注（候选全被覆盖度门禁拒绝）</span></div>'
                '<div class="dim">%s —— 可在点角页拖线补标。</div></div>'
                % (H.escape(sk),
                   H.escape(str(x.get("source") or x.get("note") or "无通过门禁的候选"))))
            continue
        keep = sorted((sharp.get(sk, {}).get("keep") or []),
                      key=lambda k: os.path.basename(k.get("path") or ""))
        picks = []
        if keep:
            idxs = sorted({0, len(keep) // 2, len(keep) - 1})
            picks = [keep[i] for i in idxs]
        tiles = []
        for k in picks:
            im = G.imread_safe(k.get("path"))
            if im is None:
                continue
            draw_quad(im, x["quad"])          # 先在全分辨率坐标上画
            h0, w0 = im.shape[:2]
            if w0 > 720:                      # 再缩放用于展示（顺序不能反）
                s = 720 / w0
                im = cv2.resize(im, None, fx=s, fy=s,
                                interpolation=cv2.INTER_AREA)
            fb = os.path.basename(k["path"])
            tiles.append(tile(b64(im), "帧 %s" % fb[1:7] if fb.startswith("f") else fb))
            n_img += 1
        if not tiles:
            continue
        warn = ('<span class="badge b-warn">⚠ 极端视角 AR=%.2f</span>' % x["ar"]
                if x.get("ar_warn") else
                '<span class="badge b-good">AR=%.2f ✓</span>' % x["ar"]
                if x.get("ar") else "")
        cov = x.get("cover")
        cov_badge = ('<span class="badge %s">台面覆盖度 %.0f%%</span>'
                     % ("b-good" if cov >= 0.75 else "b-warn", cov * 100)
                     if cov is not None else "")
        res = x.get("res_holdout")
        fixed_cards.append(
            '<div class="card"><div class="hd"><b>%s</b>%s%s'
            '<span class="badge">留出残差 %s px</span>'
            '<span class="badge b-dim">%s</span></div>'
            '<div class="dim">同一四角画在首/中/末三帧——固定机位下三帧都应贴边。</div>'
            '<div class="row">%s</div></div>'
            % (H.escape(sk), warn, cov_badge,
               ("%.2f" % res) if res else "—",
               H.escape(str(x.get("source") or ""))[:36],
               "".join(tiles)))

    for sk in sorted(manual_sks):
        rows = manual[sk]
        tiles = []
        for r in rows:
            fp = os.path.join(FRAMES, r["frame"])
            im = G.imread_safe(fp)
            if im is None:
                continue
            draw_quad(im, r["quad"])
            tiles.append(tile(b64(im), "%s · %s" % (r["frame"].split("__f")[-1][:6], r["mode"])))
            n_img += 1
        if tiles:
            manual_cards.append(
                '<div class="card"><div class="hd"><b>%s</b>'
                '<span class="badge b-good">逐帧手标 %d 帧 ✓</span></div>'
                '<div class="dim">相机在动，逐帧单应推算（点角/拖线）。</div>'
                '<div class="row">%s</div></div>'
                % (H.escape(sk), len(rows), "".join(tiles)))

    for sk in sorted(invalid_sks):
        other_cards.append(
            '<div class="card"><div class="hd"><b>%s</b>'
            '<span class="badge b-dim">无效场次</span></div>'
            '<div class="dim">%s</div></div>' % (H.escape(sk), H.escape(invalid[sk])))
    if "wang_demo" not in invalid_sks:
        other_cards.append(
            '<div class="card"><div class="hd"><b>wang_demo</b>'
            '<span class="badge b-dim">无法处理</span></div>'
            '<div class="dim">视频文件丢失且无底图，需恢复源文件。</div></div>')

    head = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>球台标注验收 · 多帧抽检</title><style>%s</style></head><body>
<header><h1>球台标注验收（多帧抽检）</h1>
<div class="stat">固定机位 %d 场 × 首/中/末 3 帧：同一四角画在不同时刻，<b>三帧都贴边才算真的准</b>；
逐帧手标 %d 场（相机在动）全帧展示；共 %d 张图。点任意一张可放大。
发现哪场哪帧不贴边，报场次名+帧号给我。</div>
<div class="legend"><span><i class="sw" style="background:#00eb00"></i>绿=最终四角</span>
<span class="dim">首帧 / 中段 / 末帧</span></div></header>
<h2>固定机位场次（%d）</h2>%s
<h2>逐帧手标场次（%d）</h2>%s
<h2>其他</h2>%s
<div id="ov" onclick="this.style.display='none'">
<img id="ovimg"></div><script>
function zoom(t){document.getElementById('ovimg').src=
 t.getElementsByTagName('img')[0].src;
 document.getElementById('ov').style.display='flex';}
</script></body></html>""" % (
        CSS, len(fixed_cards), len(manual_cards), n_img,
        len(fixed_cards), "".join(fixed_cards),
        len(manual_cards), "".join(manual_cards),
        "".join(other_cards))

    dst = os.path.join(OUT, "验收页")
    os.makedirs(dst, exist_ok=True)
    with _io.open(os.path.join(dst, "index.html"), "w", encoding="utf-8") as f:
        f.write(head)
    print("场次 固定=%d 逐帧=%d 图=%d → %s"
          % (len(fixed_cards), len(manual_cards), n_img,
             os.path.join(dst, "index.html")))


if __name__ == "__main__":
    main()
