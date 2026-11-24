# -*- coding: utf-8 -*-
"""对比镜像解修复前后的 ident.json（v1 vs v2）。"""
import json
import sys

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import numpy as np  # noqa: E402
from tbl50_ident import rodrigues  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
old = json.load(open(A + "/ident_v1_镜像解.json", encoding="utf-8"))
new = json.load(open(A + "/ident.json", encoding="utf-8"))


def cz(v):
    R = rodrigues(np.array(v["theta"][:3]))
    t = np.array(v["theta"][3:6])
    return float((-R.T @ t)[2])


o4 = [v for v in old.values() if v.get("ok") and v["tier"] == "4线"]
n4 = [v for v in new.values() if v.get("ok") and v["tier"] == "4线"]
oz = np.array([cz(v) for v in o4])
nz = np.array([cz(v) for v in n4])
of = np.array([v["f"] for v in o4])
nf = np.array([v["f"] for v in n4])
oi = np.array([v["ident_pct"] for v in o4 if v.get("ident_pct") is not None])
ni = np.array([v["ident_pct"] for v in n4 if v.get("ident_pct") is not None])
print("旧版 4 线 ok=%d：cam_z<=0 的 %d，f<200 或 >6000 的 %d；ident 中位 %.2f%% p90 %.2f%%"
      % (len(o4), (oz <= 0).sum(), ((of < 200) | (of > 6000)).sum(),
         np.median(oi), np.percentile(oi, 90)))
print("新版 4 线 ok=%d：cam_z<=0 的 %d，f<200 或 >6000 的 %d；ident 中位 %.2f%% p90 %.2f%%"
      % (len(n4), (nz <= 0).sum(), ((nf < 200) | (nf > 6000)).sum(),
         np.median(ni), np.percentile(ni, 90)))
print("新版 cam_z：min %.2f p50 %.2f max %.2f m；f 中位 %.0f px"
      % (nz.min(), np.median(nz), nz.max(), np.median(nf)))
diff = sum(1 for k in set(old) & set(new)
           if old[k].get("ok") and new[k].get("ok")
           and old[k]["tier"] == "4线" and new[k]["tier"] == "4线"
           and abs(cz(old[k]) - cz(new[k])) > 0.5)
print("位姿被守卫改掉的帧（|Δcam_z|>0.5m）：%d" % diff)
