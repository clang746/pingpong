# -*- coding: utf-8 -*-
"""查 pred_ext_fold0.json 的结构与覆盖。"""
import json
import os

A = "/gemini/data-1/tbl50_human_all"
for name in ("pred_ext_fold0.json", "pred_ext_fold0_ref.json"):
    p = os.path.join(A, name)
    if not os.path.exists(p):
        print(name, "不存在")
        continue
    d = json.load(open(p, encoding="utf-8"))
    print("\n===", name, "type", type(d).__name__)
    if isinstance(d, dict):
        for k, v in list(d.items())[:6]:
            n = len(v) if hasattr(v, "__len__") else ""
            print("   key=%r type=%s len=%s" % (k, type(v).__name__, n))
            if isinstance(v, dict) and v:
                kk = list(v)[0]
                print("      样例 %s -> %s" % (kk, json.dumps(v[kk], ensure_ascii=False)[:150]))
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                print("      样例", json.dumps(v[0], ensure_ascii=False)[:150])
    else:
        print("   list len", len(d), json.dumps(d[0], ensure_ascii=False)[:150] if d else "")
