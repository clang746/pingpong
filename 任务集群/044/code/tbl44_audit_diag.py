# -*- coding: utf-8 -*-
"""审计诊断：区分「真固定」「相机平移」「标错」三种情况。

对每个固定机位场次的最终四角：
- 在首/中/末三帧上算贴白线残差（raw）
- 用相位相关估帧间平移，平移补偿后再算残差（comp）
  - comp 恢复 → 四角本身对，是画面挪了（相机在动）
  - comp 仍差 → 四角真错（或台面被遮挡）
输出 diag/audit_diag.json + 控制台分组表。
"""
import io
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G          # noqa: E402
from tbl44_refine import line_resid   # noqa: E402

OUT = DATA_ROOT + "/_wb_044"


def main():
    final_raw = json.load(io.open(OUT + "/diag/final_corners.json", encoding="utf-8"))
    final = {r["sk"]: r for r in final_raw}
    sharp = {r["sk"]: r for r in
             json.load(io.open(OUT + "/diag/sharp_filter.json", encoding="utf-8"))}
    manual = json.load(io.open(OUT + "/diag/manual_infer.json", encoding="utf-8"))

    rows = []
    for sk in sorted(final.keys()):
        x = final[sk]
        if sk in manual or not x.get("annotated") or not x.get("quad"):
            continue
        q0 = np.asarray(x["quad"], float)
        anchor = G.imread_safe(x.get("frame_best"))
        if anchor is None:
            continue
        ag = cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY)
        keep = sorted(sharp.get(sk, {}).get("keep") or [],
                      key=lambda k: os.path.basename(k.get("path") or ""))
        if not keep:
            continue
        idxs = sorted({0, len(keep) // 2, len(keep) - 1})
        fr = []
        for i in idxs:
            k = keep[i]
            im = G.imread_safe(k["path"])
            if im is None:
                continue
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            f = G.EdgeField(g)
            r0 = line_resid(f, q0)
            s = 0.5
            a = cv2.resize(ag, None, fx=s, fy=s).astype(np.float32)
            b = cv2.resize(g, None, fx=s, fy=s).astype(np.float32)
            dx = dy = 0.0
            resp = 0.0
            try:
                (dx, dy), resp = cv2.phaseCorrelate(a, b)
                dx, dy = dx / s, dy / s
            except Exception:
                pass
            best = (r0, 0.0, 0.0)
            for sx, sy in ((dx, dy), (-dx, -dy)):
                if sx == 0 and sy == 0:
                    continue
                r1 = line_resid(f, q0 + np.array([sx, sy]))
                if r1 is not None and (best[0] is None or r1 < best[0]):
                    best = (r1, sx, sy)
            fr.append(dict(frame=os.path.basename(k["path"]),
                           res_raw=r0, res_comp=best[0],
                           shift=[round(best[1], 1), round(best[2], 1)],
                           resp=round(float(resp), 2)))
        rows.append(dict(sk=sk, res_holdout=x.get("res_holdout"), frames=fr))

    json.dump(rows, io.open(OUT + "/diag/audit_diag.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    A, B, C = [], [], []          # 真固定 / 相机动 / 标错
    for e in rows:
        comps = [d["res_comp"] for d in e["frames"] if d["res_comp"] is not None]
        raws = [d["res_raw"] for d in e["frames"] if d["res_raw"] is not None]
        if not comps:
            C.append(e)
            continue
        if max(comps) < 4:
            A.append(e)           # 三帧都贴（补偿前后都低）
        elif max(comps) < 12:
            B.append(e)           # 补偿后贴 → 相机动
        else:
            C.append(e)           # 补偿也差 → 标错/遮挡

    def fmt(e):
        parts = []
        for d in e["frames"]:
            r0 = "—" if d["res_raw"] is None else "%.1f" % d["res_raw"]
            r1 = "—" if d["res_comp"] is None else "%.1f" % d["res_comp"]
            parts.append("%s raw=%s comp=%s 平移=%s"
                         % (d["frame"][1:7], r0, r1, tuple(d["shift"])))
        return "  " + " | ".join(parts)

    print("=== A. 真固定且准（%d 场，三帧全贴 <4px）===" % len(A))
    for e in A:
        print(fmt(e))
    print("\n=== B. 相机在动（%d 场，平移补偿后贴边 → 四角本身对）===" % len(B))
    for e in B:
        print(fmt(e))
    print("\n=== C. 补偿也差（%d 场 → 真错或台面不可见，需逐场修）===" % len(C))
    for e in C:
        print(fmt(e))


if __name__ == "__main__":
    main()
