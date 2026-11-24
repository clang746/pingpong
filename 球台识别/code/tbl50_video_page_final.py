# -*- coding: utf-8 -*-
"""任务-050 视频核对页：视频播放 + 框烧在画面里（用户 11-21 要的版式）。

框来自「视频级持续标注」那一轮（结果文档第十五节，58 段、逐帧），
已经在服务器上烧进 mp4（tbl50_render_video.py，640 宽、约 10 fps、H.264）。

本脚本只做：读元信息 + 组 HTML（单页、视频用相对路径 videos/、判断走 localStorage 自动存盘）。
输出 <DATA_ROOT>/_wb_050/video核对页/任务-050-主台视频核对页.html
"""
import json
import os
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_044/最终标注/050视频"
SRC = DATA_ROOT + "/_wb_044/最终标注/050视频"          # eval_al40_ref.json / labels_ext.json 从哪读
OUT = os.path.join(D, "050终版视频.html")

meta = {r["video_id"]: r for r in json.load(open(DATA_ROOT + "/_wb_050/核对页/vid_meta.json", encoding="utf-8"))} \
    if os.path.exists(DATA_ROOT + "/_wb_050/核对页/vid_meta.json") else {}
ev = {r["frame_id"]: float(r["pct"]) for r in json.load(open(os.path.join(SRC, "eval_al40_ref.json"), encoding="utf-8"))}
lab = {r["frame_id"]: r for r in json.load(open(os.path.join(SRC, "labels_ext.json"), encoding="utf-8"))}
try:
    held = {r["frame_id"] for r in json.load(open(os.path.join(SRC, "eval_curve2_40.json"), encoding="utf-8"))}
except Exception:
    held = set()
try:
    stab = json.load(open(os.path.join(SRC, "final_stats.json"), encoding="utf-8"))
except Exception:
    stab = {}
try:
    FE = json.load(open(os.path.join(SRC, "eval_final.json"), encoding="utf-8"))
except Exception:
    FE = {}

# 每个视频上有哪些组员标注帧（仅作为参考口径，不是这段视频的框）
byvid = {}
for f, r in lab.items():
    if f in ev:
        byvid.setdefault(str(r.get("video_id")), []).append((f, ev[f], f in held))

vids = sorted((f[1:-4] for f in os.listdir(os.path.join(D, "videos"))
               if f.startswith("v") and f.endswith(".mp4")), key=int)
if not vids:
    raise SystemExit("没有 videos/*.mp4，先跑 tbl50_render_video.py 并拷回来")


def m(vid):
    return meta.get(int(vid), {})


rows = []
for vid in vids:
    fs = sorted(byvid.get(vid, []), key=lambda t: t[1])
    if fs:
        vals = sorted(x[1] for x in fs)
        med = vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2.0
        badge = "标注 %d 帧 · 中位 %.2f%%" % (len(fs), med)
        cls = "b-good" if med <= 3 else ("b-mid" if med <= 5 else "b-bad")
        fdet = " ".join("%s(%.1f%%)%s" % (f, e, "★" if h else "") for f, e, h in fs[:6])
    else:
        badge, cls, fdet = "无组员标注帧", "b-mid", ""
    st = stab.get(vid, {})
    hf = st.get("hidden_frac")
    rows.append(dict(vid=vid, dur=m(vid).get("dur"), n=m(vid).get("n"),
                     W=m(vid).get("W"), H=m(vid).get("H"), badge=badge, cls=cls, fdet=fdet,
                     nlabel=len(fs), worst=(max(x[1] for x in fs) if fs else None),
                     hf=hf, st=bool(st.get("static"))))

li = []
for i, r in enumerate(rows):
    li.append('<div class="item" data-i="%d" data-vid="%s">'
              '<div class="t">v%s <span class="dim">%s</span></div>'
              '<div class="badge %s">%s</div>'
              '<div class="fdet dim">%s</div>%s</div>'
              % (i, r["vid"], r["vid"],
                 ("%.0f 秒" % r["dur"]) if r["dur"] else "", r["cls"], r["badge"], r["fdet"],
                 ('<div class="fdet dim">%s · 隐藏 %.0f%% 帧（低一致不画）</div>'
                  % ("机位没动 → 整段冻结" if r["st"] else "2–3 秒采样 + 帧间插值", 100 * r["hf"]))
                 if r["hf"] is not None else ''))

data = json.dumps([{ "vid": r["vid"], "dur": r["dur"], "nlabel": r["nlabel"],
                     "badge": r["badge"], "fdet": r["fdet"], "worst": r["worst"]} for r in rows],
                  ensure_ascii=False)

tpl = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>任务-050 主台视频核对</title><style>
*{box-sizing:border-box}
body{font-family:"Microsoft YaHei",sans-serif;margin:0;background:#f6f7f9;color:#222}
header{padding:14px 20px 10px;background:#fff;border-bottom:1px solid #e3e6ea}
h1{font-size:18px;margin:0 0 6px}
.note{font-size:12.5px;line-height:1.65;color:#444;background:#fff8e1;border-left:4px solid #f0b429;padding:8px 11px;margin:8px 0 0}
.wrap{display:flex;gap:14px;padding:14px 20px 40px;align-items:flex-start}
.list{width:330px;flex:0 0 330px;max-height:calc(100vh - 150px);overflow:auto;background:#fff;border:1px solid #e3e6ea;border-radius:8px}
.item{padding:8px 10px;border-bottom:1px solid #f0f2f5;cursor:pointer;font-size:13px}
.item:hover{background:#f4f8ff}
.item.on{background:#e8f1ff;box-shadow:inset 3px 0 0 #1b4f9c}
.item .t{font-weight:600;font-size:13.5px}
.dim{color:#888;font-weight:400}
.badge{display:inline-block;margin-top:3px;font-size:11.5px;padding:1px 6px;border-radius:10px}
.b-good{background:#e6f4ea;color:#1a7f37}.b-mid{background:#fff4e5;color:#b26a00}.b-bad{background:#fdecea;color:#c62828}
.fdet{margin-top:3px;font-size:11px;line-height:1.45;word-break:break-all}
.main{flex:1;min-width:0}
.player{position:relative;background:#000;border-radius:8px;overflow:hidden}
video{width:100%;display:block;max-height:66vh;background:#000}
.head{display:flex;align-items:center;gap:10px;margin:0 0 8px;font-size:14px}
.head b{font-size:16px}
.pill{font-size:12px;background:#eef1f5;color:#445;padding:2px 8px;border-radius:10px}
.judge{margin-top:12px;background:#fff;border:1px solid #e3e6ea;border-radius:8px;padding:12px}
.judge .row{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px}
button{font-size:13px;padding:6px 12px;border:1px solid #cfd6df;background:#fff;border-radius:6px;cursor:pointer}
button:hover{background:#f2f6ff}
button.on{background:#1b4f9c;color:#fff;border-color:#1b4f9c}
button.bad.on{background:#c62828;border-color:#c62828}
textarea{width:100%;min-height:52px;font-size:13px;padding:7px;border:1px solid #cfd6df;border-radius:6px;font-family:inherit}
.hint{font-size:12px;color:#666;margin-top:4px}
.kbd{font-size:11.5px;color:#777;margin-top:8px}
</style></head><body>
<header>
<h1>任务-050 · 主台视频核对（框跟着视频走）</h1>
<div class="note">
<b>这一页是终版：每 2–3 秒取一帧跑「近处=主台 + 锁定 + 可见边反向项」拟合，帧间线性插值，框烧进画面</b>，所以拖动进度条框也会跟着走——
要判断的是：<b>框有没有在某一段跳到别的台子、或突然歪掉</b>。<br>
<b>门控</b>：相邻两个采样点的四角跳变 &gt;8% 画面宽 → 这一段<b>不画框</b>（宁缺毋滥）；
机位没动的段整段冻结成同一个四角。左侧每条写了隐藏比例。<br>
组员标注帧上的四角成绩（另一套口径，只作参考）：__FE__
左侧每条后面写的是<b>组员标注帧</b>的误差（那是「近处优先 + 视频级锁定 + 精配准」交付链路的口径，只作参考，<b>不是这一段框的分数</b>）；★ = 该帧所在场次主模型没训过。<br>
判断按钮一按就自动存盘（不用导出）。选中条目后可以用 <b>←/→</b> 切上/下一个视频。
</div>
</header>
<div class="wrap">
  <div class="list" id="list">__LIST__</div>
  <div class="main">
    <div class="head"><b id="title">—</b><span class="pill" id="pill"></span></div>
    <div class="player"><video id="v" controls preload="metadata" playsinline></video></div>
    <div class="judge">
      <div class="row">
        <button data-k="ok">框一直贴在主台上</button>
        <button data-k="swap" class="bad">中途跳到别的台</button>
        <button data-k="tilt" class="bad">框歪了 / 抖动</button>
        <button data-k="blocked">台被挡、看不清（不算错）</button>
      </div>
      <textarea id="note" placeholder="自由批注（哪里开始不对、第几秒、长什么样）"></textarea>
      <div class="hint" id="saved">—</div>
      <div class="kbd">← → 切换视频；判断自动存进 <DATA_ROOT>/_wb_041\判断_自动保存.json（页 p050v）</div>
    </div>
  </div>
</div>
<script>
var DATA = __DATA__;
var KEY = 'pp050v_judge';
var cur = -1;
function load(){ try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch(e) { return {}; } }
function save(o){ try { localStorage.setItem(KEY, JSON.stringify(o)); } catch(e) {} }
var J = load();

function paintList(){
  document.querySelectorAll('.item').forEach(function(el, i){
    var j = J[DATA[i].vid];
    el.classList.toggle('done', !!(j && (j.v || j.note)));
    if (j && j.v) el.querySelector('.badge').textContent = '已判：' + ({ok:'贴在主台',swap:'跳到别的台',tilt:'歪/抖',blocked:'被挡'}[j.v] || j.v);
  });
}
function show(i){
  if (i < 0 || i >= DATA.length) return;
  cur = i;
  var d = DATA[i];
  document.querySelectorAll('.item').forEach(function(el){ el.classList.toggle('on', +el.dataset.i === i); });
  var el = document.querySelector('.item[data-i="' + i + '"]'); if (el) el.scrollIntoView({block:'nearest'});
  document.getElementById('title').textContent = 'v' + d.vid;
  document.getElementById('pill').textContent = (d.dur ? Math.round(d.dur) + ' 秒 · ' : '') + d.badge;
  var v = document.getElementById('v');
  v.src = 'videos/v' + d.vid + '.mp4';
  v.currentTime = 0;
  var j = J[d.vid] || {};
  document.getElementById('note').value = j.note || '';
  document.querySelectorAll('button[data-k]').forEach(function(b){ b.classList.toggle('on', j.v === b.dataset.k); });
  document.getElementById('saved').textContent = (j.v || j.note) ? '已保存：' + (j.v ? ({ok:'贴在主台',swap:'跳到别的台',tilt:'歪/抖',blocked:'被挡'}[j.v] || j.v) : '') + (j.note ? '｜' + j.note : '') : '还没判';
}
function setJudge(k){
  if (cur < 0) return;
  var vid = DATA[cur].vid;
  J[vid] = J[vid] || {};
  J[vid].v = (J[vid].v === k) ? '' : k;
  save(J); show(cur); paintList();
}
document.querySelectorAll('button[data-k]').forEach(function(b){
  b.addEventListener('click', function(){ setJudge(b.dataset.k); });
});
document.getElementById('note').addEventListener('input', function(){
  if (cur < 0) return;
  var vid = DATA[cur].vid;
  J[vid] = J[vid] || {};
  J[vid].note = this.value;
  save(J);
  document.getElementById('saved').textContent = (J[vid].v || J[vid].note) ? '已保存' : '还没判';
  paintList();
});
document.querySelectorAll('.item').forEach(function(el){
  el.addEventListener('click', function(){ show(+el.dataset.i); });
});
document.addEventListener('keydown', function(e){
  if (e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'ArrowRight') { show(cur + 1); e.preventDefault(); }
  if (e.key === 'ArrowLeft') { show(cur - 1); e.preventDefault(); }
});
paintList();
show(0);
</script>
</body></html>"""

_ok = [x for x in FE.get("rows", []) if x.get("mean") is not None] if FE else []
fe_txt = ("终版轨迹在 %d 个标注帧上：角中位 %.2f%%、最差角中位 %.2f%%、四角全≤5%% %d/%d"
          % (FE.get("n_paired", 0), (FE.get("mean") or {}).get("median", -1),
             (FE.get("worst") or {}).get("median", -1), FE.get("all_le5", 0), len(_ok))) if FE else "（未评）"
html = tpl.replace("__LIST__", "".join(li)).replace("__DATA__", data).replace("__FE__", fe_txt)
open(OUT, "w", encoding="utf-8").write(html)
print("PAGE_OK", OUT, os.path.getsize(OUT) // 1024, "KB", "视频", len(vids))
