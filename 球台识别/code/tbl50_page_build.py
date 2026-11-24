# -*- coding: utf-8 -*-
"""任务-050 核对页：把服务器生成的叠加图打成单文件 HTML（图片 base64 内嵌）。

AI 不看画面；这里只做打包和统计。用占位符替换，避免 CSS 里的 % 和 python 格式化冲突。
输入  <DATA_ROOT>/_wb_050/核对页/overlay/*.jpg
      eval_al40_ref.json、labels_ext.json、eval_curve2_40.json
输出  <DATA_ROOT>/_wb_050/核对页/任务-050-主台核对页.html
"""
import base64
import json
import os
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_050/核对页"
IMG = os.path.join(D, "overlay")
OUT = os.path.join(D, "任务-050-主台核对页.html")

ev = {r["frame_id"]: float(r["pct"]) for r in json.load(open(os.path.join(D, "eval_al40_ref.json"), encoding="utf-8"))}
lab = {r["frame_id"]: r for r in json.load(open(os.path.join(D, "labels_ext.json"), encoding="utf-8"))}
try:
    held = {r["frame_id"] for r in json.load(open(os.path.join(D, "eval_curve2_40.json"), encoding="utf-8"))}
except Exception:
    held = set()


def bk(sk):
    if not sk:
        return "(无场次)"
    p = sk.rsplit("_", 1)
    if len(p) == 2 and len(p[1]) == 6 and all(c in "0123456789abcdef" for c in p[1]):
        return p[0]
    return sk


def stat(rows):
    if not rows:
        return "—"
    v = sorted(rows)
    n = len(v)
    md = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0
    return "n={} 中位 {:.2f}% · ≤3% {} · ≤5% {}（{:.0f}%）· 均值 {:.2f}%".format(
        n, md, sum(1 for x in v if x <= 3), sum(1 for x in v if x <= 5),
        100.0 * sum(1 for x in v if x <= 5) / n, sum(v) / n)


def card(f, with_session=True):
    e = ev[f]
    r = lab.get(f, {})
    b64 = base64.b64encode(open(os.path.join(IMG, f + ".jpg"), "rb").read()).decode()
    c = "#1a7f37" if e <= 3 else ("#c77700" if e <= 5 else "#c62828")
    extra = ("<br><span class=\"dim\">v{} · 场次 {} · 第 {} 帧</span>".format(
        r.get("video_id", "?"), bk(r.get("session_key")), r.get("frame_no", "?")) if with_session else "")
    return ('<div class="card" data-e="{:.2f}" data-held="{}">'
            '<img src="data:image/jpeg;base64,{}">'
            '<div class="cap"><b>{}</b> <span style="color:{}">{:.2f}%</span> '
            '<span class="tag {}">{}</span>{}</div></div>').format(
        e, 1 if f in held else 0, b64, f, c, e,
        "ho" if f in held else "in", "held-out" if f in held else "in-sample", extra)


fids = [f for f in ev if os.path.exists(os.path.join(IMG, f + ".jpg"))]
allv = [ev[f] for f in fids]
heldv = [ev[f] for f in fids if f in held]
inrv = [ev[f] for f in fids if f not in held]
worst = sorted(fids, key=lambda f: -ev[f])[:12]
ordered = sorted(fids, key=lambda f: (bk(lab.get(f, {}).get("session_key")),
                                      int(lab.get(f, {}).get("frame_no") or 0)))

tpl = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>任务-050 主台核对页</title><style>
body{font-family:"Microsoft YaHei",sans-serif;margin:22px;background:#fafafa;color:#222}
h1{font-size:21px;margin:0 0 6px} h2{font-size:16px;margin:26px 0 8px}
table{border-collapse:collapse;font-size:13px;margin:6px 0}
td,th{border:1px solid #ccc;padding:4px 9px;text-align:left}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;overflow:hidden}
.card img{width:100%;display:block}
.cap{padding:5px 9px;font-size:12px;line-height:1.55}
.dim{color:#777}
.tag{font-size:11px;padding:0 5px;border-radius:3px}
.ho{background:#e8f1ff;color:#1b4f9c} .in{background:#f0f0f0;color:#666}
.note{background:#fff8e1;border-left:4px solid #f0b429;padding:8px 12px;font-size:13px;margin:10px 0;line-height:1.65}
.bar{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #e3e3e3;z-index:9;font-size:13px}
label{margin-right:14px;cursor:pointer}
</style></head><body>
<h1>任务-050 · 主台四角核对页（主模型 curve40 + 近处优先 + 视频级锁定 + 精配准）</h1>
<div class="note">
<b>怎么看：</b>绿细线 = 组员在 /edge 画的球台线（考卷）；彩框 = 系统最终采用的四角；红点 = 四个角。<br>
框色按误差：<span style="color:#1a7f37">绿 ≤3% 台长</span>、<span style="color:#c77700">橙 3–5%</span>、<span style="color:#c62828">红 &gt;5%</span>（红框请重点看）。<br>
标签 <span class="tag ho">held-out</span> = 这一帧所在场次主模型训练时没见过（真实泛化）；
<span class="tag in">in-sample</span> = 见过。<b>两种要分开看，in-sample 那部分不能当成绩。</b><br>
误差定义：组员每条线的两个端点到「最近的那条预测台边」的距离中位 ÷ 预测长边。
</div>
<h2>1. 总账</h2>
<table>
<tr><th>面</th><th>统计</th></tr>
<tr><td>全部（本页 __N__ 帧 / __NS__ 场次）</td><td>__ALL__</td></tr>
<tr><td>其中 held-out</td><td>__HELD__</td></tr>
<tr><td>其中 in-sample</td><td>__IN__</td></tr>
<tr><td>&gt;5% 的帧（需人工/兜底）</td><td>__NBAD__ 帧：__BADL__</td></tr>
</table>
<div class="note">这是<b>交付链路的最终四角</b>（近处=主台、视频级锁定、精配准），不是「多模型投票」那种实验口径。
泛化成绩以 held-out 那行为准；完整交叉验证数字见 <code>交接/任务-050-结果.md</code> 第十六节。</div>
<h2>2. 最需要看的 12 帧（误差最大）</h2>
<div class="grid">__WORST__</div>
<h2>3. 全部帧（按场次排序）</h2>
<div class="bar">
<label><input type="checkbox" id="f5"> 只看 &gt;5%</label>
<label><input type="checkbox" id="f3"> 只看 &gt;3%</label>
<label><input type="checkbox" id="ho"> 只看 held-out</label>
<span id="cnt"></span>
</div>
<div class="grid" id="all">__CARDS__</div>
<script>
var cards=[].slice.call(document.querySelectorAll('#all .card'));
function upd(){
  var a=document.getElementById('f5').checked, b=document.getElementById('f3').checked,
      h=document.getElementById('ho').checked, n=0;
  cards.forEach(function(c){
    var e=parseFloat(c.dataset.e), ho=c.dataset.held==='1';
    var show=(!a||e>5)&&(!b||e>3)&&(!h||ho);
    c.style.display=show?'':'none'; if(show)n++;
  });
  document.getElementById('cnt').textContent='显示 '+n+' / '+cards.length;
}
['f5','f3','ho'].forEach(function(id){document.getElementById(id).addEventListener('change',upd)});
upd();
</script>
</body></html>"""

bad = [f for f in worst if ev[f] > 5]
rep = {
    "__N__": str(len(fids)),
    "__NS__": str(len({bk(lab.get(f, {}).get("session_key")) for f in fids})),
    "__ALL__": stat(allv),
    "__HELD__": stat(heldv),
    "__IN__": stat(inrv),
    "__NBAD__": str(sum(1 for x in allv if x > 5)),
    "__BADL__": "、".join("{} {:.1f}%".format(f, ev[f]) for f in
                          sorted(fids, key=lambda f: -ev[f]) if ev[f] > 5) or "无",
    "__WORST__": "".join(card(f) for f in worst),
    "__CARDS__": "".join(card(f) for f in ordered),
}
html = tpl
for k, v in rep.items():
    html = html.replace(k, v)
open(OUT, "w", encoding="utf-8").write(html)
print("PAGE_OK", OUT, os.path.getsize(OUT) // 1024, "KB", "帧数", len(fids), "| bad>5%", len(bad))
