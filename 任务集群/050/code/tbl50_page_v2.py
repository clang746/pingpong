# -*- coding: utf-8 -*-
"""050 页面：把左侧列表的 badge 换成「本轮置信度」，并更新顶部说明。

只改 DATA 里的 badge / fdet 和顶部 note，不动页面结构（唯一入口不变）。
"""
import json
import os
import re
from paths import DATA_ROOT

HTML = DATA_ROOT + "/_wb_044/最终标注/050视频/050终版视频.html"
REPORT = DATA_ROOT + "/_wb_050/pipeline_v2_report.json"

rep = json.load(open(REPORT, encoding="utf-8"))
s = open(HTML, encoding="utf-8").read()

m = re.search(r"var DATA = (\[.*?\]);", s, re.S)
if not m:
    raise SystemExit("没找到 DATA")
data = json.loads(m.group(1))
n_high = n_mid = n_low = 0
for d in data:
    r = rep.get(str(d["vid"])) or {}
    conf = r.get("conf")
    sc = r.get("edge_score")
    if conf == "高":
        n_high += 1
        d["badge"] = "置信 高 · 边贴合 %s px" % sc
        d["conf"] = "high"
    elif conf == "中":
        n_mid += 1
        d["badge"] = "置信 中 · 边贴合 %s px（不挂框）" % sc
        d["conf"] = "mid"
    else:
        n_low += 1
        d["badge"] = "低置信 %s px · 不挂框" % sc
        d["conf"] = "low"
new_json = json.dumps(data, ensure_ascii=False)
s = s[:m.start()] + "var DATA = " + new_json + ";" + s[m.end():]

# 顶部说明：替换上一轮那段
old_note = re.search(r'<b style="color:#b45309">2026-11-22 更新</b>.*?<br>', s, re.S)
note = ('<b style="color:#b45309">2026-11-22 v2</b>：57 段全部换成「掩膜边界 → 透视四边形」的新拟合'
        '（不再用 minAreaRect）。<b>%d 段高置信挂框、%d 段中置信不挂框、%d 段低置信不挂框</b>——'
        '按「宁缺毋滥」，没把握就不画。左侧写的是<b>本轮置信度和边贴合度</b>，不是旧口径的线误差。<br>'
        % (n_high, n_mid, n_low))
if old_note:
    s = s[:old_note.start()] + note + s[old_note.end():]
else:
    s = s.replace("</div>\n</header>", note + "</div>\n</header>")

open(HTML, "w", encoding="utf-8").write(s)
print("改好：高 %d、中 %d、低 %d" % (n_high, n_mid, n_low))
