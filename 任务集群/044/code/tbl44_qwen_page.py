# -*- coding: utf-8 -*-
"""任务-044 路线 J 的核对页：Qwen3-VL 定位球台（含白线自洽度裁决）。

页面刻意**不把"相对人标的误差"当主角**，因为已经证实人标本身有偏差：
  固定机位 12 场里，算法四角比人标更贴白线的有 7 场、人标更贴 4 场、持平 1 场。
所以卡片首要指标是「贴白线残差（px）」——它完全不依赖任何人工标注。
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
MEDBG = lambda sk: os.path.join(OUT, "data", G.dir_of(sk), "_medbg.jpg")


def line_resid(gray, q, search=5.0):
    d, w, _ = G.edge_residuals(gray, q, search=search, n_per_edge=26)
    m = w > 0
    if m.sum() < 8:
        return None, float(w.mean())
    return float(np.median(np.abs(d[m]))), float(w.mean())


def build():
    rows = [r for r in json.load(open(os.path.join(OUT, "diag", "qwen_sam.json"),
                                     encoding="utf-8")) if r.get("ok")]
    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    cards = []
    for r in rows:
        sk = r["sk"]
        p = MEDBG(sk)
        if not os.path.exists(p):
            continue
        bgr = G.imread_safe(p)
        if bgr is None:
            continue
        if bgr.shape[1] > 960:
            s = 960 / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        Hh, Ww = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        v = idx[sk]
        qt = IDX.canon(np.asarray(v["corners"], float) *
                       np.array([Ww / v["W"], Hh / v["H"]]))
        qa = np.asarray(r["best"]["quad"], float)
        Lpx = float(np.mean([np.linalg.norm(qt[(i + 1) % 4] - qt[i]) for i in (0, 2)]))
        rt, ct = line_resid(gray, qt)
        ra, ca = line_resid(gray, qa)
        if rt is not None and ra is not None:
            verdict = "算法更贴白线" if ra < rt - 0.15 else (
                "人标更贴白线" if rt < ra - 0.15 else "基本持平")
        else:
            verdict = "证据不足"
        err = float(G.corner_err_px(qt, qa)[0])
        # 掩膜（来自 qwen_sam 的候选里没有存掩膜，这里重跑太贵，用 IoU 数值即可）
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
        b64 = base64.b64encode(buf).decode()
        cards.append(dict(
            sk=sk, kind=v.get("kind") or "-", W=Ww, H=Hh, img=b64,
            box=r["box"], truth=qt.tolist(), quad=qa.tolist(),
            tag=r["best"]["tag"], iou=r["best"]["iou_mask"],
            white=r["best"]["white"], res=rt, cov_t=ct, res_a=ra, cov_a=ca,
            verdict=verdict, err=err, err_pct=err / max(Lpx, 1) * 100, Lpx=Lpx))
    return cards


CSS = """
:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8ee;--dim:#8b93a7}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
header{position:sticky;top:0;z-index:20;background:rgba(15,17,21,.95);
       backdrop-filter:blur(8px);border-bottom:1px solid #262b36;padding:12px 20px}
h1{margin:0 0 6px;font-size:17px;font-weight:600}
.stat{color:var(--dim);font-size:13px}.stat b{color:var(--fg)}
.ctrl{display:flex;gap:16px;flex-wrap:wrap;margin-top:9px;font-size:13px}
.ctrl label{display:flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
.sw{width:11px;height:11px;border-radius:2px;display:inline-block}
main{padding:16px 20px 60px;display:grid;gap:16px;
     grid-template-columns:repeat(auto-fill,minmax(430px,1fr))}
.card{background:var(--card);border:1px solid #262b36;border-radius:10px;overflow:hidden}
.card.win{border-color:#1e5a3a}
.wrap{position:relative;cursor:zoom-in;background:#000;line-height:0}
.wrap img{width:100%;display:block}
.wrap svg{position:absolute;inset:0;width:100%;height:100%}
.ln{fill:none;vector-effect:non-scaling-stroke}
.truth{stroke:#ff3b30;stroke-width:2}
.fit{stroke:#fbbf24;stroke-width:2}
.qbox{stroke:#22d3ee;stroke-width:1.5;stroke-dasharray:6 4;opacity:.85}
.meta{padding:10px 12px}
.hd{display:flex;justify-content:space-between;gap:8px;margin-bottom:6px;align-items:center}
.badge{font-size:12px;padding:2px 8px;border-radius:999px;white-space:nowrap}
.b-ok{background:rgba(34,211,238,.15);color:#22d3ee}
.b-dim{background:rgba(139,147,167,.15);color:var(--dim)}
table{width:100%;border-collapse:collapse;font-size:12.5px;color:var(--dim)}
td{padding:2px 0}td:last-child{text-align:right;color:var(--fg);
  font-variant-numeric:tabular-nums}
.v-win{color:#34d399}.v-lose{color:#fbbf24}
body.hide-truth .truth{display:none}
body.hide-fit .fit{display:none}
body.hide-box .qbox{display:none}
#lb{position:fixed;inset:0;background:#000;z-index:99;display:none;overflow:auto;cursor:zoom-out}
#lb.on{display:block}#lb img{width:100%;display:block}#lb .wrap{position:relative}
"""

HEAD = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Qwen3-VL 球台定位核对台</title><style>%s</style></head><body>
<header>
  <h1>Qwen3-VL 球台定位核对台 <span class="stat">— 共 <b>@N@</b> 场</span></h1>
  <div class="stat">链路：千问给外接框 → SAM2 分割 → 标准球台位姿配准 → 白线精配准。
    &nbsp;|&nbsp; 青虚框=千问框 &nbsp; 黄=算法四角 &nbsp; 红=人工标注</div>
  <div class="stat" style="margin-top:6px">
    以「贴白线残差」为准（不依赖标注）：算法胜 <b>@WA@</b> · 人标胜 <b>@WT@</b> · 持平 <b>@TI@</b>
  </div>
  <div class="ctrl">
    <label><input type="checkbox" checked onchange="tg('hide-truth',!this.checked)">
      <span class="sw" style="background:#ff3b30"></span>人工标注</label>
    <label><input type="checkbox" checked onchange="tg('hide-fit',!this.checked)">
      <span class="sw" style="background:#fbbf24"></span>算法四角</label>
    <label><input type="checkbox" checked onchange="tg('hide-box',!this.checked)">
      <span class="sw" style="background:#22d3ee"></span>千问框</label>
    <label><input type="checkbox" onchange="onlyWin(this.checked)">只看算法更贴白线的</label>
    <span class="stat">点图片放大，再点关闭</span>
  </div>
</header><main>"""

TAIL = """</main>
<div id="lb" onclick="this.classList.remove('on')"></div>
<script>
function tg(c,on){document.body.classList.toggle(c,!!on)}
function onlyWin(on){document.querySelectorAll('.card').forEach(function(c){
  c.style.display=(on&&!c.classList.contains('win'))?'none':''})}
function zoom(el){var lb=document.getElementById('lb');
  lb.innerHTML='<div class="wrap">'+el.innerHTML+'</div>';lb.classList.add('on')}
</script></body></html>"""


def main():
    cards = build()
    rows = []
    for c in cards:
        pts = lambda q: " ".join("%.1f,%.1f" % (p[0], p[1]) for p in q)
        b = c["box"]
        cls = "win" if c["verdict"] == "算法更贴白线" else ""
        vcls = "v-win" if c["verdict"] == "算法更贴白线" else "v-lose"
        rows.append(
            '<div class="card %s">'
            '<div class="wrap" onclick="zoom(this)"><img src="data:image/jpeg;base64,%s">'
            '<svg viewBox="0 0 %d %d" preserveAspectRatio="none">'
            '<polygon class="ln qbox" points="%.1f,%.1f %.1f,%.1f %.1f,%.1f %.1f,%.1f"/>'
            '<polygon class="ln truth" points="%s"/>'
            '<polygon class="ln fit" points="%s"/></svg></div>'
            '<div class="meta"><div class="hd"><b>%s</b>'
            '<span class="badge b-dim">%s</span>'
            '<span class="badge b-ok">%s</span></div>'
            '<table>'
            '<tr><td>贴白线残差 · 算法</td><td>%s px（覆盖 %s）</td></tr>'
            '<tr><td>贴白线残差 · 人标</td><td>%s px（覆盖 %s）</td></tr>'
            '<tr><td>相对人标误差</td><td>%.1f px / %.1f%% 台长</td></tr>'
            '<tr><td>掩膜 IoU · 白线证据</td><td>%.3f · %.2f</td></tr>'
            '</table></div></div>'
            % (cls, c["img"], c["W"], c["H"],
               b[0], b[1], b[2], b[1], b[2], b[3], b[0], b[3],
               pts(c["truth"]), pts(c["quad"]),
               H.escape(c["sk"]), c["kind"], c["verdict"],
               "—" if c["res_a"] is None else "%.2f" % c["res_a"],
               "%.2f" % c["cov_a"],
               "—" if c["res"] is None else "%.2f" % c["res"],
               "%.2f" % c["cov_t"],
               c["err"], c["err_pct"], c["iou"], c["white"]))
    wa = sum(1 for c in cards if c["verdict"] == "算法更贴白线")
    wt = sum(1 for c in cards if c["verdict"] == "人标更贴白线")
    ti = len(cards) - wa - wt
    head = (HEAD % CSS).replace("@N@", str(len(cards))).replace("@WA@", str(wa)) \
                       .replace("@WT@", str(wt)).replace("@TI@", str(ti))
    html = head + "".join(rows) + TAIL
    d = os.path.join(OUT, "千问核对台")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "index.html")
    open(p, "w", encoding="utf-8").write(html)
    print("写入 %s（%d 场，%.1f KB）" % (p, len(cards), os.path.getsize(p) / 1024))
    print("算法更贴白线 %d 场 / 人标 %d 场 / 持平 %d 场" % (wa, wt, ti))


if __name__ == "__main__":
    main()
