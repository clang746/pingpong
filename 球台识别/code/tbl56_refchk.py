# -*- coding: utf-8 -*-
"""查精配准为什么丢掉新场次的帧。"""
import json
import os
from collections import Counter

A = "/gemini/data-1/tbl50_human_all"
tier = json.load(open(os.path.join(A, "tier.json"), encoding="utf-8"))
new4 = {f for f, v in tier.items() if v.get("tier") == "4线" and not v.get("old_session", True)}

raw = json.load(open(os.path.join(A, "pred_ext_fold0.json"), encoding="utf-8"))["frames"]
ref = json.load(open(os.path.join(A, "pred_ext_fold0_ref.json"), encoding="utf-8"))
refd = json.load(open(os.path.join(A, "pred_ext_fold0_ref.json"), encoding="utf-8"))["diag"]
ref_f = set(ref["frames"])
diag = {d["frame_id"]: d for d in refd}

print("原始 %d 帧，精配准后 %d 帧" % (len(raw), len(ref_f)))
print("refine diag 条数 %d" % len(refd))
lost = [f for f in raw if f not in ref_f]
print("丢失 %d 帧：其中新场次 %d" % (len(lost), sum(1 for f in lost if f in new4)))

print("\n丢失帧在 diag 里的原因分布：")
c = Counter()
for f in lost:
    d = diag.get(f)
    if d is None:
        c["refine 没处理（不在 diag）"] += 1
    else:
        keys = []
        if d.get("ok_refine") is False:
            keys.append("ok_refine=false")
        if d.get("res_med") is None:
            keys.append("res_med=None")
        if not keys:
            keys.append("其他:" + json.dumps({k: v for k, v in d.items() if k != "frame_id"}, ensure_ascii=False)[:80])
        c[" / ".join(keys)] += 1
for k, v in c.most_common(6):
    print("   %-40s %d" % (k, v))

print("\n新场次里 refine 成功的帧：")
ok_new = [f for f in new4 if f in ref_f]
print("   %d/%d" % (len(ok_new), len(new4)))

print("\n样例丢失帧的 diag：")
for f in lost[:5]:
    print("  ", f, "新" if f in new4 else "老", json.dumps(diag.get(f), ensure_ascii=False)[:160])
