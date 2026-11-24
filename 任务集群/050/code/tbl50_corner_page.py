# -*- coding: utf-8 -*-
"""任务-050 角点核对页：表格 + 逐帧叠加（参考四角/精配准/可见边）+ 筛选。

数据：本目录 corner_batch.json / ablate_visible.json / fdiag.json / truth_sens.json / labels_ext.json
图片：overlay/<frame_id>.jpg（服务器生成，AI 不看）
输出：任务-050-角点核对页.html
"""
import base64
import json
import os
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_050/角点核对页"
OUT = os.path.join(D, "任务-050-角点核对页.html")
IMG = os.path.join(D, "overlay")

CB = json.load(open(os.path.join(D, "corner_batch.json"), encoding="utf-8"))
AB = json.load(open(os.path.join(D, "ablate_visible.json"), encoding="utf-8"))
FD = json.load(open(os.path.join(D, "fdiag.json"), encoding="utf-8"))
TS = json.load(open(os.path.join(D, "truth_sens.json"), encoding="utf-8"))
LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(D, "labels_ext.json"), encoding="utf-8"))}


def bk(sk):
    if not sk:
        return ""
    p = sk.rsplit("_", 1)
    return p[0] if len(p) == 2 and len(p[1]) == 6 and all(c in "0123456789abcdef" for c in p[1]) else sk


# ---- 表 1：四角口径复评 ----
rows1 = []
for r in CB:
    if r["tag"].startswith("主模型") or r["tag"].startswith("视频"):
        continue
    rows1.append(
        "<tr><td>%s</td><td class='n'>%d</td><td class='n'>%d</td><td class='n'>%d</td>"
        "<td class='n'>%.2f</td><td class='n b'>%.2f</td><td class='n'>%.2f</td>"
        "<td class='n'>%.2f</td><td class='n'>%.2f</td><td class='n'>%d/%d</td></tr>"
        % (r["tag"], r["n_ref"], r["n_paired"], r["n_missing"],
           r["line"].get("median", 0), r["mean"].get("median", 0), r["mean"].get("p90", 0),
           r["worst"].get("median", 0), r["worst"].get("p90", 0), r["all_le5"], r["n_valid"]))
rows1 = "".join(rows1)

# ---- 表 2：消融 ----
name = {"coarse": "粗定位（未精配准）", "refine": "044 精配准", "vis": "可见边反向项（f 固定）",
        "vis7": "可见边反向项（f 自由）", "visR": "可见边（精配准初值）"}
rows2 = []
for k in ("coarse", "refine", "vis", "vis7", "visR"):
    s = AB["summary"][k]
    rows2.append("<tr><td>%s</td><td class='n'>%.2f</td><td class='n'>%.2f</td>"
                 "<td class='n'>%.2f</td><td class='n'>%.2f</td><td class='n'>%d/%d</td></tr>"
                 % (name[k], s["mean"]["median"], s["mean"]["p90"],
                    s["worst"]["median"], s["worst"]["p90"], s["all_le5"], s["mean"]["n"]))
rows2 = "".join(rows2)

# ---- 表 3：f 诊断 / 真值敏感性 ----
rows3 = ("<tr><td>基线（粗定位四角）</td><td class='n'>%.2f</td><td class='n'>%.2f</td>"
         "<td class='n'>%.2f</td><td class='n'>%.2f</td><td class='n'>%d/%d</td></tr>"
         "<tr><td><b>f 固定为 056 标定值</b></td><td class='n'>%.2f</td><td class='n'>%.2f</td>"
         "<td class='n'>%.2f</td><td class='n'>%.2f</td><td class='n'>%d/%d</td></tr>"
         % (FD["base"]["median"], FD["base"]["p90"], FD["base"]["worst_med"], FD["base"]["worst_p90"],
            FD["base"]["all_le5"], FD["base"]["n"],
            FD["f_fixed_056"]["median"], FD["f_fixed_056"]["p90"],
            FD["f_fixed_056"]["worst_med"], FD["f_fixed_056"]["worst_p90"],
            FD["f_fixed_056"]["all_le5"], FD["f_fixed_056"]["n"]))

s1, s2 = TS["sig1"], TS["sig2"]

# ---- 逐帧卡片 ----
ab = {r["frame_id"]: r for r in AB["rows"]}
cards = []
for fid, r in ab.items():
    p = os.path.join(IMG, fid + ".jpg")
    if not os.path.exists(p):
        continue
    e_ref = r["refine"].get("mean")
    e_vis = r["vis7"].get("mean")
    if e_ref is None and e_vis is None:
        continue
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    d = (e_vis - e_ref) if (e_ref is not None and e_vis is not None) else 0
    cls = "good" if d < -1 else ("bad" if d > 1 else "")
    lab = LAB.get(fid, {})
    cards.append(
        '<div class="card" data-ref="%.2f" data-vis="%.2f" data-d="%.2f">'
        '<img src="data:image/jpeg;base64,%s">'
        '<div class="cap"><b>%s</b> <span class="dim">v%s · %s</span><br>'
        '精配准 <b>%.1f%%</b> → 可见边 <b class="%s">%.1f%%</b> '
        '<span class="dim">(%+.1f pp)</span></div></div>'
        % (e_ref if e_ref is not None else 999, e_vis if e_vis is not None else 999, d, b64,
           fid, lab.get("video_id", "?"), bk(lab.get("session_key")),
           e_ref if e_ref is not None else -1, cls, e_vis if e_vis is not None else -1, d))

tpl = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>任务-050 角点核对</title><style>
body{font-family:"Microsoft YaHei",sans-serif;margin:20px;background:#fafafa;color:#222}
h1{font-size:20px;margin:0 0 6px} h2{font-size:16px;margin:24px 0 8px}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0;background:#fff}
td,th{border:1px solid #d8dde3;padding:4px 8px;text-align:left}
td.n{text-align:right;font-variant-numeric:tabular-nums} td.b{font-weight:700}
.note{background:#fff8e1;border-left:4px solid #f0b429;padding:8px 12px;font-size:13px;line-height:1.65;margin:10px 0}
.dim{color:#888}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;overflow:hidden}
.card img{width:100%;display:block}
.cap{padding:5px 9px;font-size:12px;line-height:1.6}
.good{color:#1a7f37} .bad{color:#c62828}
.bar{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #e3e3e3;z-index:9;font-size:13px}
label{margin-right:14px;cursor:pointer}
legend{font-size:12.5px;line-height:1.8}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-1px;margin-right:4px}
</style></head><body>
<h1>任务-050 · 角点核对（参考四角 / 精配准 / 可见边）</h1>
<div class="note">
<b>颜色：</b><span class="sw" style="background:#5ac8fa"></span>绿细线 = 组员画的线；
<span class="sw" style="background:#ffd700"></span>黄框 = 组员线交出的参考四角（<b>真值</b>）；
<span class="sw" style="background:#e62828"></span>红框 = 044 精配准后的四角；
<span class="sw" style="background:#0082e6"></span>蓝框 = 加「预测边→掩膜」反向项的拟合（f 自由）。<br>
<b>主指标是四角位置</b>（不是线）：每帧标了两个角误差，<b>百分比 = 四角平均距离 ÷ 参考最长边</b>。
红框只有 5/162 帧四角全在 5% 内；蓝框改善到 8/163，但离达标还远。
</div>
<h2>1. 四角口径复评（已有预测，未重跑）</h2>
<table><tr><th>评测面</th><th>参考帧</th><th>配对</th><th>缺</th><th>线中位%</th>
<th>角中位%</th><th>角 p90%</th><th>最差角中位%</th><th>最差角 p90%</th><th>四角全≤5%</th></tr>__T1__</table>
<div class="note">线口径的 0.89%/88% 不能推出四角达标：CV 合并四角中位 <b>19.45%</b>、全≤5% 只有 <b>5/99</b>。
场次等权中位：CV 21.25%、新场次 15.16%（帧级 19.45% / 15.35%）。</div>
<h2>2. 同一批 166 帧的消融</h2>
<table><tr><th>变体</th><th>角中位%</th><th>角 p90%</th><th>最差角中位%</th><th>最差角 p90%</th><th>四角全≤5%</th></tr>__T2__</table>
<div class="note"><b>粗定位→精配准，四角没变好</b>（17.12→17.23），而线误差 1.23→0.87：044 精配准只优化线残差。
加「预测边→掩膜」反向项后中位 17.2→12.4~13.9、最差角 p90 84→52，<b>114/161 帧变好</b>。</div>
<h2>3. 焦距与真值：两个辅助诊断</h2>
<table><tr><th>焦距诊断</th><th>角中位%</th><th>角 p90%</th><th>最差角中位%</th><th>最差角 p90%</th><th>四角全≤5%</th></tr>__T3__</table>
<div class="note">
把 f 钉在 056 标定值：中位不变、尾部收敛（最差角 p90 81→63，全≤5% 1→9 帧）→ 焦距是大错的主因之一。
<br><b>真值敏感性</b>（端点加噪声重求四线交点，30 次）：σ=1px → 四角动 __S1__%；σ=2px → <b>__S2__%</b>（p90 __S2P__%，无解率 0）。
<br>→ <b>参考只晃 1–2%，模型偏 17%</b>，17% 是真实误差，不是尺子的问题。
</div>
<h2>4. 逐帧叠加（共 __N__ 帧）</h2>
<div class="bar">
<label><input type="checkbox" id="fgood"> 只看可见边改好（&lt;−1pp）</label>
<label><input type="checkbox" id="fbad"> 只看可见边改差（&gt;+1pp）</label>
<label><input type="checkbox" id="f20"> 只看精配准角误差 &gt;20%</label>
<span id="cnt"></span>
</div>
<div class="grid" id="all">__CARDS__</div>
<script>
var cards=[].slice.call(document.querySelectorAll('#all .card'));
function upd(){
  var a=document.getElementById('fgood').checked, b=document.getElementById('fbad').checked,
      c=document.getElementById('f20').checked, n=0;
  cards.forEach(function(el){
    var d=parseFloat(el.dataset.d), r=parseFloat(el.dataset.ref);
    var show=(!a||d<-1)&&(!b||d>1)&&(!c||r>20);
    el.style.display=show?'':'none'; if(show)n++;
  });
  document.getElementById('cnt').textContent='显示 '+n+' / '+cards.length;
}
['fgood','fbad','f20'].forEach(function(id){document.getElementById(id).addEventListener('change',upd)});
upd();
</script>
</body></html>"""

html = (tpl.replace("__T1__", rows1).replace("__T2__", rows2).replace("__T3__", rows3)
       .replace("__CARDS__", "".join(cards)).replace("__N__", str(len(cards)))
       .replace("__S1__", "%.2f" % s1["median"])
       .replace("__S2__", "%.2f" % s2["median"])
       .replace("__S2P__", "%.2f" % s2["p90"]))
open(OUT, "w", encoding="utf-8").write(html)
print("PAGE_OK", OUT, os.path.getsize(OUT) // 1024, "KB 帧", len(cards))
