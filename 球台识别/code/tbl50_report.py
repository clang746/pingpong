# -*- coding: utf-8 -*-
"""任务-050：把结果做成单页 HTML（图片 base64 内嵌，断网可看），给用户/Claude 在预览面板里直接看。

用法（服务器）：
  /gemini/code/envs/tbl36/bin/python tbl50_report.py
"""
import argparse
import base64
import json
import os
from string import Template

import numpy as np

D = "/gemini/data-1/tbl50_human"
VIS = os.path.join(D, "vis")


def stats(name):
    path = os.path.join(D, name)
    try:
        rows = json.load(open(path, encoding="utf-8"))
    except Exception:
        return None
    p = np.array([r["pct"] for r in rows])
    return dict(n=len(p), med=float(np.median(p)), m3=int((p <= 3).sum()),
                m5=int((p <= 5).sum()), mean=float(p.mean()))


def b64(path):
    if not os.path.exists(path):
        return ""
    return base64.b64encode(open(path, "rb").read()).decode("ascii")


def row(name, s, cls=""):
    if not s:
        return "<tr><td>%s</td><td colspan='5' style='color:#999'>无数据</td></tr>" % name
    return ("<tr class='%s'><td>%s</td><td class='num'>%d</td><td class='num'>%.2f%%</td>"
            "<td class='num'>%d/%d</td><td class='num'>%d/%d（%d%%）</td><td class='num'>%.1f%%</td></tr>"
            % (cls, name, s["n"], s["med"], s["m3"], s["n"], s["m5"], s["n"],
               round(100.0 * s["m5"] / max(s["n"], 1)), s["mean"]))


HTML = Template("""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>任务-050 球台识别 · 结果</title>
<style>
:root{--fg:#1a1a1a;--muted:#666;--line:#e3e3e3;--accent:#0a6cff;--good:#0a8a3a}
body{margin:0;padding:32px 40px;background:#fff;color:var(--fg);
 font:15px/1.7 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
h1{font-size:24px;margin:0 0 6px}
h2{font-size:18px;margin:34px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);font-size:13px;margin-bottom:22px}
table{border-collapse:collapse;width:100%;margin:8px 0 6px;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left}
th{background:#fafafa;font-weight:600;color:#333}
td.num{font-variant-numeric:tabular-nums;text-align:right}
tr.hi td{background:#f3f9f4;font-weight:600}
.good{color:var(--good);font-weight:600}
figure{margin:16px 0} img{width:100%;border:1px solid var(--line);border-radius:6px}
figcaption{color:var(--muted);font-size:12.5px;margin-top:6px}
.note{background:#f7f9fc;border-left:3px solid var(--accent);padding:10px 14px;margin:12px 0;font-size:14px}
code{background:#f4f4f4;padding:1px 5px;border-radius:3px;font-size:13px}
</style></head><body>
<h1>任务-050 球台识别：从「零人工」到能交付的起点</h1>
<div class="sub">真值＝组员在 /edge 页画的线（101 帧 / 58 段视频 / 43 个场次）；只和同一帧的线比，绝不跨视频。
留出场次一张都不进训练。误差单位＝台面长边的百分比，越小越好。</div>

<h2>一、整条链路（全量 101 帧）</h2>
<table><tr><th>链路</th><th class="num">帧数</th><th class="num">中位</th>
<th class="num">≤3%</th><th class="num">≤5%</th><th class="num">均值</th></tr>
$r_zs$r_seg$r_seg_ref$r_960$r_960_ref$r_mf$r_anchor$r_vtrack$r_vtrack_ref</table>
<div class="note">门槛：中位 ≤3% 且 ≥80% 的帧 ≤5%。<b class="good">单帧 960 微调 + 精配准两条都过。</b>
前八轮的角点模型是 35–74%，这轮零样本第一步就 3.7%。</div>
<div class="note" style="border-left-color:#c62828;background:#fdf5f5">
<b>视频级持续标注要单独看</b>：全量 58 段跑完后，它和<b>同链路</b>的单帧（都不接精配准）打平偏好
（0.83%→0.79%、均值 2.66%→1.97%），但比<b>单帧+精配准</b>还差一点（0.68% vs 0.64%，
留出 ≤5% 17/19 vs 18/19）。
它换来的是「大错变少」（最大误差 48.3%→29.0%），代价是 6 帧好帧被弄坏。详见第六节。</div>

<h2>二、留出场次（没见过的地方）</h2>
<table><tr><th>链路</th><th class="num">帧数</th><th class="num">中位</th>
<th class="num">≤3%</th><th class="num">≤5%</th><th class="num">均值</th></tr>
$r_960ho$r_960refho</table>
<div class="note">留出 = <code>front_side</code>(14 帧) + <code>school_team__closeup</code>(4 帧)
+ <code>matches__004</code>(1 帧)。matches__004 因 session_key 不带哈希、前缀没命中，那 1 帧漏进了训练
→ <b>严格留出是 18 帧</b>，量级不变。</div>

<h2>三、看图（绿＝组员画的线，红＝模型四角）</h2>
$figs

<h2>四、真正起作用的三件事</h2>
<table><tr><th>改动</th><th>效果</th></tr>
<tr><td>底子换通用大模型（YOLO-World + SAM2.1，零样本）</td><td>中位 3.7%、覆盖 86%（前八轮 35–74%）</td></tr>
<tr><td>微调 YOLO11-seg（Roboflow 1543 张真掩膜 + 我们 82 张，576 px）</td><td>中位 1.5%、覆盖 100%</td></tr>
<tr class="hi"><td>训练/推理分辨率 576 → 960</td><td>中位 0.83%；接 044 精配准后 <b>0.64%</b>，留出 0.6% 且 95% 的帧 ≤5%</td></tr>
</table>

<h2>五、负结果（同样重要）</h2>
<ul>
<li><b>044 精配准不免费</b>：起点 3.7% 时只能到 3.4%，起点 ≤3% 的 39 帧里 19 帧被它弄差。
它配的是「白带→台面」内沿，而掩膜边界是台面可见轮廓，差半条白线；起点到 1.5% 后才真正起作用。</li>
<li><b>把握度第一版是反向的</b>：按拟合残差筛，中位从 3.7% 涨到 9–34%。换成「边上的图像梯度 + 里外颜色差」
后 Spearman 0.41，方向对了但召回不够。</li>
<li><b>多帧合议两种做法都没赢</b>：直接取中位 ≤5% 94→86、留出 17/19→13/19（<code>school_team__closeup</code>
0.6% → 28%）；改成「锚定本帧、只在低把握时救援」后 92/101、留出 17/19，仍低于单帧+精配准的 95/101、18/19。
本帧本来准时，邻居的差异只会拖走结果。</li>
<li><b>第九轮怎么废的</b>：同时改四角编号口径 + σ + 重置输出头 → val 73.8%。一次只能动一个会改标签语义的东西。</li>
</ul>

<div class="note" style="border-left-color:#c62828;background:#fdf5f5">
<b>样本偏差（必须说明）</b>：这 101 帧是 048 抽帧时按 <b>清晰度门槛</b>（<code>SHARP_MIN=350</code>）筛过的，
天然偏向「拍得清楚」的帧。所以 0.64% 只代表<b>清楚帧</b>，不能当作任意视频的期望精度；
真实场景的糊帧、遮挡帧在这个集合里几乎没有样本。</div>

<h2>六、视频级持续标注（按用户 11-18 口径重做）</h2>
<div class="sub">不合格的帧整帧作废，用最近的合格帧覆盖；合格帧密度不够就二分法找。</div>
<table><tr><th>合格标准</th><th>好帧保留</th><th>坏帧拒掉</th></tr>
<tr><td>conf ≥ 0.55</td><td class="num">89/94</td><td class="num">4/7</td></tr>
<tr class="hi"><td>conf ≥ 0.55 且 in5 ≥ 0.50 且 med ≤ 6（采用）</td><td class="num">77/94（82%）</td><td class="num">6/7</td></tr>
<tr><td>综合分（不带 conf）</td><td class="num">87/94</td><td class="num">0/7</td></tr></table>
<div class="note">**必须带 conf**：4 个最差的帧 in5 高达 0.95–0.98、med 只有 1.3–2.1，
但 conf 只有 0.27–0.52——它们「自洽地框住了另一张台子」（馆里有 3 张台）。
取舍是用 18% 的好帧换 86% 的坏帧，被放弃的由覆盖补回来。</div>
<table><tr><th>帧</th><th class="num">单帧 960</th><th class="num">视频级</th></tr>
<tr><td>v0029_f0000032</td><td class="num">28.3%</td><td class="num">0.4%</td></tr>
<tr><td>v0038_f0000741</td><td class="num">51.0%</td><td class="num">0.1%</td></tr>
<tr><td>v0056_f0000039</td><td class="num">46.6%</td><td class="num">0.8%</td></tr>
<tr><td>v0037_f0000632</td><td class="num">5.2%</td><td class="num">1.8%</td></tr>
<tr><td>v0061_f0000370</td><td class="num">8.0%</td><td class="num">12.5%</td></tr>
<tr><td>v0040_f0000124</td><td class="num">28.6%</td><td class="num">29.0%</td></tr>
<tr class="hi"><td>9 帧中位</td><td class="num">8.0%</td><td class="num">0.8%</td></tr></table>
<div class="note">没救回来的两类：①整段没有合格的大台子（v40：284 帧只有 3 个锚、全是远处小台）
→ 该标「低把握」进 /edge，不该硬给；②机位在动 + 采样太稀（v37：3406 帧 4 个锚、缺口 425 帧）。
关键改动是**实例选择改成面积优先**——坏帧里 4/7 的预测面积只有真值的 4%–24%。</div>

<h3 style="font-size:16px;margin:26px 0 8px">全量 58 段跑完之后的真实结果（11-18 深夜）</h3>
<div class="sub">58/58 段跑完；57 段有合格锚点（v13 整段没有），57 段逐帧覆盖 0..n-1 无缺；101 帧出结果 99 帧（98%）。</div>
<table><tr><th>链路</th><th class="num">帧数</th><th class="num">中位</th>
<th class="num">≤3%</th><th class="num">≤5%</th><th class="num">均值</th></tr>
$r_vtrack_ho$r_vtrack_ref_ho</table>
<div class="note"><b>结论要改口</b>：全量上它<b>没有</b>超过单帧 + 精配准（0.68% vs 0.64%，留出 ≤5% 17/19 vs 18/19），
逐帧是「变好 24 / 变差 39 / 不变 35」，5% 门槛净账 <b>坏→好 4、好→坏 6</b>。
收益全在坏帧：单帧 &gt;5% 的 5 帧里 4 帧修好，这批中位 21.6%→0.4%；最大误差 48.3%→29.0%，均值 2.66%→1.97%。</div>
<table><tr><th>被弄坏的帧</th><th class="num">单帧</th><th class="num">视频级</th><th>原因（看图核对）</th></tr>
<tr><td>v0018_f0000260</td><td class="num">0.41%</td><td class="num">14.5%</td><td>锚点框到了<b>隔壁那张台</b></td></tr>
<tr><td>v0084_f0000061</td><td class="num">0.93%</td><td class="num">12.3%</td><td>锚点四角<b>旋转</b>约 10–15°</td></tr>
<tr><td>v0014_f0000077</td><td class="num">1.92%</td><td class="num">14.2%</td><td>漂移（机位/人物走动）</td></tr>
<tr><td>v0061_f0000370</td><td class="num">4.04%</td><td class="num">12.5%</td><td>已知难帧，锚点也不合格</td></tr>
<tr><td>v0084_f0000318</td><td class="num">1.90%</td><td class="num">5.08%</td><td>同 v0084 的旋转锚点</td></tr>
<tr><td>v0068_f0000072</td><td class="num">1.55%</td><td class="num">5.65%</td><td>轻微漂移</td></tr></table>
<div class="note">病根：<code>conf/in5/med</code> 挑得出「掩膜不像台面」，挑不出「掩膜很漂亮但框的是另一张台/框歪了」。
单帧错一帧只错一帧，覆盖会把这个错误放大到邻近帧。</div>
<div class="note" style="border-left-color:#c62828;background:#fdf5f5">
<b>「低把握」出口还没做成</b>：用「锚≤6 / 最大缺口&gt;15% / 面积离群&gt;5%」筛出 20 段，
拿 101 帧真值回验精确率 <b>2/19</b>、召回 <b>2/6</b>（真差的 v14/v18/v68/v84 全漏），不能用。
要做得先把每个锚点的 <code>t/conf/in5/med/面积</code> 存下来，再用相邻锚点的几何一致性判。</div>

<h2>七、下一步</h2>
<ol>
<li><b>先决定视频级要不要上</b>：a) 补「锚点一致性」判据再评；b) 只在单帧低把握时用它兜底（最保守）；
c) 提高采样密度，让被标帧附近有自己的检测。三个都要负责人/Claude 拍。</li>
<li><b>低把握出口</b>：先把每个锚点的 <code>t/conf/in5/med/面积</code> 存进 <code>tracks_all.json</code>，
再做一致性判据；覆盖率类规则已证伪（精确率 2/19）。</li>
<li>补「难帧」标注（糊帧、挡台、极斜视角）——现在 101 帧是按清晰度筛过的。</li>
<li>1280 分辨率（掩膜边界 ±2–3px 仍是 0.64% 的地板）。</li>
<li>修 <code>matches__004</code> 留出命名泄漏后重训确认；阈值改在非留出场次上标定。</li>
</ol>
</body></html>""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(D, "球台识别-结果.html"))
    a = ap.parse_args()
    figs = ""
    for cap, fn in [("960 微调 + 精配准：最准的一批", "pred_seg960_3.jpg"),
                    ("960 微调 + 精配准：最准的一批（续）", "pred_seg960_2.jpg"),
                    ("960 微调 + 精配准：最差的一批", "pred_seg960_4.jpg"),
                    ("960 微调 + 精配准：最差的一批（续）", "pred_seg960_1.jpg")]:
        d = b64(os.path.join(VIS, fn))
        if d:
            figs += ("<figure><img src='data:image/jpeg;base64,%s'><figcaption>%s</figcaption></figure>"
                     % (d, cap))
    html = HTML.substitute(
        r_zs=row("零样本：YOLO-World + SAM2.1 + 矩形拟合", stats("eval_zs.json")),
        r_seg=row("微调 YOLO11-seg（576 px）", stats("eval_seg_e5.json")),
        r_seg_ref=row("　└ 接 044 精配准", stats("eval_final.json")),
        r_960=row("微调 YOLO11-seg（960 px）", stats("eval_seg960.json")),
        r_960_ref=row("　└ 接 044 精配准", stats("eval_seg960_ref.json"), "hi"),
        r_mf=row("多帧合议：±12 帧取中位（+精配准）", stats("eval_mf_ref.json") or stats("eval_mf.json")),
        r_anchor=row("多帧合议：锚定本帧+救援（+精配准）", stats("eval_anchor_ref.json")),
        r_960ho=row("960 微调（留出 19 帧）", stats("eval_seg960_ho.json")),
        r_960refho=row("960 + 精配准（留出 19 帧）", stats("eval_seg960_ref_ho.json"), "hi"),
        r_vtrack=row("视频级持续标注（58 段全量）", stats("eval_track_all.json")),
        r_vtrack_ref=row("　└ 接 044 精配准", stats("eval_track_all_ref.json")),
        r_vtrack_ho=row("视频级（留出 19 帧）", stats("eval_track_all_ho.json")),
        r_vtrack_ref_ho=row("视频级 + 精配准（留出 19 帧）", stats("eval_track_all_ref_ho.json")),
        figs=figs)
    open(a.out, "w", encoding="utf-8").write(html)
    print("REPORT_OK → %s（%.0f KB）" % (a.out, os.path.getsize(a.out) / 1024.0))


if __name__ == "__main__":
    main()
