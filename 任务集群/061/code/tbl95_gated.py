# -*- coding: utf-8 -*-
"""事后门槛分析：只用本次运行的内部量（不看 GT）决定「借框/合并」是否生效，再报误差。

M3' 借框门槛：参考帧四边形面积 >= 1.10 × 目标帧自己（M1）四边形面积（参考帧确实看到更多台面）
M4' 合并门槛：并集/单帧面积 >= 1.35 且 并集四边形/目标四边形 <= 1.50 且 填充 >= 0.90
"""
import json
import os

import cv2
import numpy as np
from paths import DATA_ROOT

D = "D:/pingpong_data/_wb_050"
C = json.load(open(os.path.join(D, "d_compare2.json"), encoding="utf-8"))
ORDER = ["1", "39", "45", "16", "17", "18", "22", "53", "55"]


def area(q):
    return abs(cv2.contourArea(np.asarray(q, np.float64).astype(np.float32)))


rows = []
for vid in ORDER:
    d = C[vid]
    for key, g in sorted(d["gt"].items(), key=lambda kv: int(kv[0].split("_f")[1])):
        k = str(int(key.split("_f")[1]))
        fr = d["frames"].get(k) or {}
        m1 = fr.get("M1") or {}
        a1 = area(m1["q"]) if m1.get("q") else None
        # M3'
        m3 = fr.get("M3") or {}
        if m3.get("q") and m3.get("ref") is not None and a1:
            ref = (d["frames"].get(str(m3["ref"])) or {}).get("M2") or {}
            ar = area(ref["q"]) if ref.get("q") else 0
            ev = m3.get("ev") or {}
            # 参考帧确实看得更多（面积>=1.10倍）且借来的框把目标掩膜包住（spill<=0.06）
            if ar >= 1.10 * a1 and ev.get("spill", 1) <= 0.06:
                rows.append((vid, k, "M3'", (g.get("M3") or {}).get("err"), round(ar / a1, 2)))
            else:
                rows.append((vid, k, "M3'", (g.get("M1") or {}).get("err"), round(ar / a1, 2)))
        else:
            rows.append((vid, k, "M3'", (g.get("M1") or {}).get("err"), None))
        # M4'
        m4 = fr.get("M4") or {}
        if m4.get("q") and a1:
            a4 = area(m4["q"])
            ok = ((m4.get("union_ratio") or 0) >= 1.35 and a4 / a1 <= 1.50
                  and (m4.get("fill") or 0) >= 0.90)
            rows.append((vid, k, "M4'", (g.get("M4") or {}).get("err") if ok else (g.get("M1") or {}).get("err"),
                         (round(m4.get("union_ratio") or 0, 2), round(a4 / a1, 2), m4.get("fill"))))
        else:
            rows.append((vid, k, "M4'", (g.get("M1") or {}).get("err"), None))

print("%-4s %-14s %-4s %8s %s" % ("vid", "帧", "方法", "误差%", "门槛量"))
for r in rows:
    print("%-4s %-14s %-4s %8s %s" % (r[0], r[1], r[2],
                                      "-" if r[3] is None else "%.2f" % r[3], r[4]))
print()
for tag in ("M3'", "M4'"):
    errs = [r[3] for r in rows if r[2] == tag and r[3] is not None]
    print("%s: 有效帧 %d  中位 %.2f%%  最差 %.2f%%  >10%% %d" % (
        tag, len(errs), np.median(errs) if errs else -1, max(errs) if errs else -1,
        sum(1 for e in errs if e > 10)))
