# -*- coding: utf-8 -*-
"""任务-056 第二步：生成 v2 核对页（单文件、图片内嵌、离线可开）。"""
import base64
import json
import os
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_056"
cal = json.load(open(D + "/calib_edge_v2.json", encoding="utf-8"))
thr = json.load(open(D + "/核对页_v2/threshold.json", encoding="utf-8"))
st = cal["stats"]

# ---- 逐帧卡片：low 在前，方便先看差的 ----
order = {"low": 0, "ok": 1, "good": 2}
cells = []
for c in sorted(cal["calibrated"], key=lambda x: x["video_id"]):
    for fr in sorted(c["frames"], key=lambda f: order.get(f["quality"], 3)):
        p = D + "/核对页_v2/overlays_v2/" + fr["frame_id"] + ".jpg"
        if not os.path.exists(p):
            continue
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        col = {"good": "#1a7f37", "ok": "#b26a00", "low": "#c62828"}[fr["quality"]]
        flag = []
        if c.get("moving"):
            flag.append("⚠动机位")
        if c.get("line_inconsistent"):
            flag.append("⚠画线不一致")
        if fr.get("wide_angle"):
            flag.append("超广角")
        if fr.get("agree") is False:
            flag.append("两法不一致")
        cells.append(
            '<div class="card"><img src="data:image/jpeg;base64,' + b64 + '">'
            '<div class="cap"><b>v' + str(c["video_id"]) + ' · ' + fr["frame_id"] + '</b> '
            '<span style="color:' + col + ';font-weight:bold">' + fr["quality"].upper() + '</span> '
            + fr["method"] + ' ' + " ".join(flag) +
            '<br>σ(f)/f <b>' + ("%.1f%%" % fr["sigma_f_pct"] if fr["sigma_f_pct"] is not None else "—") +
            '</b> · σ(c) <b>' + ("%.2f m" % fr["sigma_c_m"] if fr["sigma_c_m"] is not None else "—") +
            '</b> · 线残差 ' + ("%.2f px" % fr["line_res_px"] if fr["line_res_px"] is not None else "—") +
            ' · f/W ' + ("%.2f" % fr["f_over_w"]) + '</div></div>')

# ---- 逐视频表 ----
vrows = []
for c in sorted(cal["calibrated"], key=lambda x: x["video_id"]):
    sf = [f["sigma_f_pct"] for f in c["frames"] if f["sigma_f_pct"] is not None]
    sc = [f["sigma_c_m"] for f in c["frames"] if f["sigma_c_m"] is not None]
    qs = [f["quality"] for f in c["frames"]]
    q = "good" if all(x == "good" for x in qs) else ("low" if "low" in qs else "ok")
    vrows.append(
        "<tr><td>v%d</td><td>%d</td><td>%s</td><td>%s</td><td>%.1f%%</td><td>%.2f</td>"
        "<td>%.2f</td><td>%s</td><td>%s</td></tr>"
        % (c["video_id"], c["n_frames"],
           "both" if all(f["method"] == "both" for f in c["frames"]) else
           ("ident_v2" if all(f["method"] == "ident_v2" for f in c["frames"]) else "混合"),
           q, sum(sf) / len(sf), sum(sc) / len(sc), c["f_orig"] / c["orig_size"][0],
           "是" if c.get("moving") else "", "是" if c.get("line_inconsistent") else ""))

unc = "".join("<li>v%d（%s）</li>" % (u["video_id"], u["why"]) for u in cal["uncalibratable"])

html = """<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>任务-056 第二步 · 相机标定 v2 核对页</title><style>
body{font-family:"Microsoft YaHei",sans-serif;margin:24px;background:#fafafa;color:#222;line-height:1.6}
h1{font-size:22px} h2{font-size:17px;margin-top:30px;border-left:4px solid #1565c0;padding-left:8px}
table{border-collapse:collapse;font-size:13px;margin:8px 0}
td,th{border:1px solid #ccc;padding:4px 8px} th{background:#f0f4f8}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:14px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;overflow:hidden}
.card img{width:100%;display:block}
.cap{padding:6px 10px;font-size:12px;line-height:1.5}
.note{background:#fff8e1;border-left:4px solid #f0b429;padding:8px 12px;font-size:13px;margin:10px 0}
.key{background:#eef4fb;border-left:4px solid #1565c0;padding:8px 12px;font-size:13px;margin:10px 0}
.good{color:#1a7f37;font-weight:bold} .warn{color:#c62828;font-weight:bold}
</style></head><body>
<h1>任务-056 第二步 · 组员球台线相机标定 v2（93 段视频 / 167 帧）</h1>
<div class="note"><b>怎么看</b>：绿框=good、橙框=ok、红框=low；黄线=台面中线；红点=四角。
画面下方标注每帧的 σ(f)/f、σ(c)、线残差。AI 不看画面，判断只靠数字——
<b>请重点核对四边是否贴住组员画的线</b>；若发现台子被摆到画面另一侧（矩形 4 重角序歧义），告诉我，我加一步用网的位置消歧。</div>

<h2>1. 总账</h2>
<table>
<tr><th>项</th><th>值</th></tr>
<tr><td>标定视频</td><td><b>__NV__</b> 段（v1 是 __NV1__ 段，本轮新增 <b>__NADD__</b> 段）</td></tr>
<tr><td>标定帧</td><td><b>__NF__</b> 帧（both __NB__ / ident_v2 __NI__；新增 __NFA__ 帧）</td></tr>
<tr><td>质量分档</td><td>good <span class="good">__QG__</span> / ok __QO__ / low <span class="warn">__QL__</span></td></tr>
<tr><td>σ(f)/f 中位</td><td>__SF__ %（剖面似然 Δχ²=9 区间）</td></tr>
<tr><td>σ(c) 中位</td><td>__SC__ m</td></tr>
<tr><td>两法一致（f 差≤10% 且高度差≤15cm）</td><td><b>__AG__</b></td></tr>
<tr><td>超广角 f/W&lt;0.6</td><td>__WA__ 帧，线残差中位 __WL__ px（其余 __WN__ px）</td></tr>
<tr><td>机位动过 / 画线不一致</td><td>__MV__ 段 / __LI__</td></tr>
<tr><td>不能标定</td><td>__NU__ 段（只有 3 线帧：3 线单独解不唯一，050 第十七轮已证 25/60 指派都能精确拟合）</td></tr>
</table>

<h2>2. 门槛怎么定的（先报分布，再定）</h2>
<div class="key">
<b>σ(f)/f（剖面）</b>：p10 __P10__% / 中位 __P50__% / p90 __P90__% / max __PMAX__%<br>
累计：≤5% __C5__ 帧、≤10% <b>__C10__ 帧</b>、≤15% __C15__ 帧、≤20% __C20__ 帧<br><br>
<b>σ(c)</b>：p10 __S10__ m / 中位 __S50__ m / p90 __S90__ m / max __SMAX__ m<br>
累计：≤0.15 m __D15__ 帧、≤0.20 m __D20__ 帧、≤0.30 m <b>__D30__ 帧</b>、≤0.50 m __D50__ 帧
</div>
<div class="note">
负责人建议起点是 σ(f)/f ≤10% 且 σ(c) ≤0.20 m。按分布看 σ(c) ≤0.20 m 只放行 __D20RT__%，
太严（会把一半能用的帧砍掉）；而两法互证的<b>实测</b>高度差 p90 是 0.14 m，说明 0.30 m 是实测水平的 2 倍、留了余量。
所以定：
<b>good = σ(f)/f ≤10% 且 σ(c) ≤0.30 m</b>；<b>ok = ≤20% 且 ≤0.50 m</b>；其余 low。
视频级再叠两条降档规则：<b>moving</b>（同视频位姿差 &gt;2° 或 &gt;0.2 m）与
<b>line_inconsistent</b>（背景 ORB 确认机位没动、但同视频 f 差 &gt;15% = 画线不一致）。
</div>

<h2>3. v10 专项（负责人点名：f/W 0.45 vs 0.65、高度 1.65 vs 2.24 m）</h2>
<div class="note">
背景 ORB 对齐只有 <b>0.89 px</b> 位移（内点 407/500，内点率 0.81）→ <b>机位确实没动</b>。
两帧的 σ(f)/f 分别是 5.36% / 5.70%，却解出 f=435 / 624（差 43%）、高度 1.65 / 2.24 m。
结论：<b>不是定不住（σ 小），是组员两帧画的线本身不一致</b>——两帧同名线的端点差 3–16 px
（帧175 的线0 (425,232)-(351,381) vs 帧533 (412,231)-(354,385)）。
σ 只量随机噪声，量不到这种系统偏差。同类还有 v105（f 1.10k vs 0.83k）、v148（851 vs 707），
这三个视频整段标 <code>line_inconsistent</code>。
</div>
<div class="note">
<b>另外查清一件事</b>：多模式枚举发现「把某条线判给中线（网）」也能把残差压到 &lt;1 px，
但 f 会差 2 倍（例：v0001_f0000050 的 f=2183 vs 4403）。这些解在初值下那条线到中线的距离是 99 px、
到边的距离是 0.37 px —— 物理上可排除。v2 的指派因此加了「初值下每条线到所指派边 ≤20 px」的约束，
167 帧里 161 帧的指派唯一。
</div>

<h2>4. 逐视频</h2>
<table><tr><th>video</th><th>帧数</th><th>method</th><th>最差档</th><th>σ(f)/f 均值</th>
<th>σ(c) 均值</th><th>f/W</th><th>动机位</th><th>画线不一致</th></tr>
__VROWS__
</table>

<h2>5. 不能标定的视频（__NU__ 段）</h2><ul>__UNC__</ul>

<h2>6. 逐帧叠加（__NCELLS__ 张，low 排在最前）</h2>
<div class="grid">__CELLS__</div>
</body></html>"""


def rt(n, d):
    return "%.0f" % (100.0 * n / max(d, 1))


sf = sorted(f["sigma_f_pct"] for f in
            [x for c in cal["calibrated"] for x in c["frames"] if x["sigma_f_pct"] is not None])
sc = sorted(f["sigma_c_m"] for f in
            [x for c in cal["calibrated"] for x in c["frames"] if x["sigma_c_m"] is not None])


def pc(v, p):
    if not v:
        return 0.0
    k = (len(v) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


rep = {
    "__NV__": str(st["videos_calibrated"]), "__NV1__": str(st["videos_v1"]),
    "__NADD__": str(st["videos_added"]), "__NF__": str(st["frames_total"]),
    "__NB__": str(st["by_method"].get("both", 0)), "__NI__": str(st["by_method"].get("ident_v2", 0)),
    "__NFA__": str(st["frames_added"]),
    "__QG__": str(st["by_quality"].get("good", 0)), "__QO__": str(st["by_quality"].get("ok", 0)),
    "__QL__": str(st["by_quality"].get("low", 0)),
    "__SF__": "%.2f" % st["sigma_f_pct_median"], "__SC__": "%.3f" % st["sigma_c_m_median"],
    "__AG__": "%d/%d" % (st["agree_rate"]["n"], st["agree_rate"]["of"]),
    "__WA__": str(st["wide_angle_frames"]),
    "__WL__": "%.2f" % (st["line_res_wide_px"] or -1),
    "__WN__": "%.2f" % (st["line_res_normal_px"] or -1),
    "__MV__": str(st["moving_videos"]),
    "__LI__": ("、".join("v%d" % v for v in st["line_inconsistent_videos"]) +
               "（%d 段）" % len(st["line_inconsistent_videos"]))
              if st["line_inconsistent_videos"] else "无",
    "__NU__": str(len(cal["uncalibratable"])),
    "__P10__": "%.2f" % pc(sf, 10), "__P50__": "%.2f" % pc(sf, 50),
    "__P90__": "%.2f" % pc(sf, 90), "__PMAX__": "%.2f" % (sf[-1] if sf else 0),
    "__C5__": str(sum(1 for x in sf if x <= 5)), "__C10__": str(sum(1 for x in sf if x <= 10)),
    "__C15__": str(sum(1 for x in sf if x <= 15)), "__C20__": str(sum(1 for x in sf if x <= 20)),
    "__S10__": "%.3f" % pc(sc, 10), "__S50__": "%.3f" % pc(sc, 50),
    "__S90__": "%.3f" % pc(sc, 90), "__SMAX__": "%.3f" % (sc[-1] if sc else 0),
    "__D15__": str(sum(1 for x in sc if x <= 0.15)), "__D20__": str(sum(1 for x in sc if x <= 0.20)),
    "__D30__": str(sum(1 for x in sc if x <= 0.30)), "__D50__": str(sum(1 for x in sc if x <= 0.50)),
    "__D20RT__": rt(sum(1 for x in sc if x <= 0.20), len(sc)),
    "__VROWS__": "".join(vrows), "__UNC__": unc,
    "__NCELLS__": str(len(cells)), "__CELLS__": "".join(cells),
}
for k, v in rep.items():
    html = html.replace(k, v)

out = D + "/核对页_v2/任务-056-相机标定核对页-v2.html"
open(out, "w", encoding="utf-8").write(html)
print("PAGE_OK", out, os.path.getsize(out) // 1024, "KB", "图", len(cells), "张")
