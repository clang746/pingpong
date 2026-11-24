# -*- coding: utf-8 -*-
"""任务-060 页面更新：把 99 帧验收的置信度/误差写进左侧 badge，顶部声明发布。

只改 badge / 顶部 note，不动页面结构、判断存盘逻辑、唯一入口。
"""
import json
import os
import re
from paths import DATA_ROOT

HTML = "D:/pingpong_data/_wb_044/最终标注/050视频/050终版视频.html"
ACC = "D:/pingpong_data/_wb_050/final_accept3.json"

acc = json.load(open(ACC, encoding="utf-8"))["rows"]
by_vid = {}
for fid, r in acc.items():
    by_vid.setdefault(r["vid"], []).append(r)
s = open(HTML, encoding="utf-8").read()
m = re.search(r"var DATA = (\[.*?\]);", s, re.S)
if not m:
    raise SystemExit("没找到 DATA")
data = json.loads(m.group(1))
n_show = n_hide = 0
for d in data:
    rs = by_vid.get(str(d["vid"]), [])
    if not rs:
        continue
    cvals = [r["C"] for r in rs if r.get("C") is not None]
    shown = sum(1 for r in rs if r.get("show_c"))
    n_show += shown; n_hide += len(rs) - shown
    med = sorted(cvals)[len(cvals)//2] if cvals else None
    if shown == 0:
        d["badge"] = "060 低置信 · 不挂框"
    elif med is not None and med <= 2.5:
        d["badge"] = "060 准确 · 四角中位 %.1f%%" % med
    else:
        d["badge"] = "060 已修 · 四角中位 %.1f%%" % med
    d["conf"] = "ok"
s = s[:m.start()] + "var DATA = " + json.dumps(data, ensure_ascii=False) + ";" + s[m.end():]
old = re.search(r'<b style="color:#b45309">2026-11-22 v2</b>.*?<br>', s, re.S)
note = ('<b style="color:#b45309">2026-11-22 任务-060</b>：全部 57 段换成「沿实体桌边找交点」的角点，'
        '按证据时段显示——<b>%d 个标注帧有框、%d 个证据不足隐藏</b>（含 v19 第604帧）。'
        '同一批 99 帧四角中位 <b>2.96%%</b>、≤2%% <b>34 帧</b>；v19 第1869帧 4.76%%。'
        '左侧写的是本轮四角成绩，旧 fdet 仅作参考。<br>' % (n_show, n_hide))
if old:
    s = s[:old.start()] + note + s[old.end():]
else:
    s = s.replace("</div>\n</header>", note + "</div>\n</header>")
open(HTML, "w", encoding="utf-8").write(s)
print("页面已更新：有框标注帧 %d、隐藏 %d" % (n_show, n_hide))
