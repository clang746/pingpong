# -*- coding: utf-8 -*-
"""换归一化口径（分母=组员线长边）后，把所有已报数字重算一遍，并与旧数字并列。

只读现有预测 + 真值，不重跑推理。输出 /gemini/data-1/tbl50_human_all/metric_cmp.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl50_lineeval import frame_err  # noqa: E402

CV = "/gemini/data-1/tbl50_cv"
A = "/gemini/data-1/tbl50_human_all"
LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}


def load_frames(p):
    j = json.load(open(p, encoding="utf-8"))
    return j["frames"] if isinstance(j, dict) and "frames" in j else {}


def new_pcts(pred_path, fids):
    P = load_frames(pred_path)
    out = {}
    for f in fids:
        q = P.get(f)
        if q is None or f not in LAB:
            continue
        pct, _L, _n = frame_err(q, LAB[f]["lines"])
        if pct is not None:
            out[f] = pct
    return out


def summ(v):
    a = np.array(sorted(v), float)
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), median=round(float(np.median(a)), 3),
                le3=int((a <= 3).sum()), le5=int((a <= 5).sum()),
                le5pct=round(100.0 * float((a <= 5).mean()), 1),
                mean=round(float(a.mean()), 3), max=round(float(a.max()), 2))


jobs = [
    ("主模型 167 帧（area+lock+refine）", os.path.join(A, "eval_al40_ref.json"), os.path.join(A, "pred_al40_ref.json")),
    ("CV 合并 101 帧", os.path.join(CV, "eval_cv_all_ref.json"), os.path.join(CV, "pred_cv_all_ref.json")),
    ("原留出 2 场馆", os.path.join(CV, "eval_seg960_ref_ho.json"), os.path.join(CV, "pred_seg960_ho_ref.json")),
    ("A 旧 score（同模型 165 帧）", os.path.join(A, "eval_abscore.json"), os.path.join(A, "pred_abscore_ref.json")),
    ("B 面积+锁定（同模型）", os.path.join(A, "eval_arealock.json"), os.path.join(A, "pred_arealock_ref.json")),
    ("新场次 64 帧", os.path.join(A, "eval_ext_new.json"), os.path.join(A, "pred_ext_fold0_ref.json")),
]
for N in (0, 10, 20, 30, 40):
    jobs.append(("学习曲线 N=%d（留出集）" % N,
                 os.path.join(CV, "eval_curve2_%d.json" % N),
                 os.path.join(CV, "pred_curve2_%d_ho_ref.json" % N)))

res = {}
print("%-32s %-28s %-28s" % ("评测面", "旧口径（分母=预测长边）", "新口径（分母=组员线长边）"))
for name, evp, predp in jobs:
    if not (os.path.exists(evp) and os.path.exists(predp)):
        print("%-32s （缺文件）%s" % (name, os.path.basename(predp)))
        continue
    old = {r["frame_id"]: r["pct"] for r in json.load(open(evp, encoding="utf-8"))}
    new = new_pcts(predp, list(old))
    so, sn = summ(list(old.values())), summ(list(new.values()))
    diff = sorted(((f, old[f], new[f]) for f in new if f in old and abs(new[f] - old[f]) > 0.5),
                  key=lambda t: -(t[2] - t[1]))
    print("%-32s 中位%6.2f ≤5%%%4d/%3d 均值%6.2f | 中位%6.2f ≤5%%%4d/%3d 均值%6.2f | 改动>0.5pp %d 帧"
          % (name, so["median"], so["le5"], so["n"], so["mean"],
             sn["median"], sn["le5"], sn["n"], sn["mean"], len(diff)))
    if diff[:3]:
        print("     变动最大：", ["%s %.1f→%.1f" % (f, a, b) for f, a, b in diff[:3]])
    res[name] = dict(old=so, new=sn, n_changed=len(diff),
                     worst=[dict(frame=f, old=round(a, 2), new=round(b, 2)) for f, a, b in diff[:6]])

json.dump(res, open(os.path.join(A, "metric_cmp.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nMETRIC_CMP_OK ->", os.path.join(A, "metric_cmp.json"))
