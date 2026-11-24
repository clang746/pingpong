# -*- coding: utf-8 -*-
"""诊断：把焦距钉在 056 标定值（由组员线拟合）上再拟合矩形，看角点误差降不降。

若降很多 → 17% 的主因是「焦距与深度耦合」，不是多帧能解决的；
若几乎不变 → 焦距不是主因，问题在掩膜/位姿本身。
输出 /gemini/data-1/tbl50_human_all/fdiag.json
"""
import json
import os
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl44_maskfit import mask_edge_points  # noqa: E402
from tbl50_ablate_visible import OBJ, fit  # noqa: E402
from tbl50_corner_eval import frame_metrics  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"
MASKS = os.path.join(A, "masks")
CAL = "/gemini/data-1/tbl56/calib_edge_v2.json"


def main():
    GT = json.load(open(os.path.join(A, "gt_quad_all.json"), encoding="utf-8"))
    LAB = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    P0 = json.load(open(os.path.join(A, "pred_al40.json"), encoding="utf-8"))["frames"]
    C = json.load(open(CAL, encoding="utf-8"))
    f056 = {}
    for c in C["calibrated"]:
        sc = c["edge_size"][0] / float(c["orig_size"][0])
        for fr in c["frames"]:
            if fr.get("f_orig"):
                f056[fr["frame_id"]] = float(fr["f_orig"]) * sc

    rows = []
    for fid, r in LAB.items():
        if fid not in GT or fid not in P0 or fid not in f056:
            continue
        mp = os.path.join(MASKS, fid + ".npz")
        if not os.path.exists(mp):
            continue
        z = np.load(mp)
        mk, W, H = z["mask"], int(z["W"]), int(z["H"])
        cpts = mask_edge_points(mk, n=240)
        if cpts is None:
            continue
        tree = cKDTree(cpts)
        q0 = np.asarray(P0[fid], float).reshape(4, 2)
        f0 = f056[fid] if f056[fid] > 50 else 1.1 * W
        ok, rv, tv = cv2.solvePnP(OBJ, q0.copy(),
                                  np.array([[f0, 0, W / 2.], [0, f0, H / 2.], [0, 0, 1.]]), None,
                                  flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        sol = fit(dict(rvec=rv.reshape(3), tvec=tv.reshape(3)), f0, W, H, cpts, tree, 1.0, free_f=False)
        rows.append(dict(frame_id=fid, f056=round(f0, 1),
                         base=frame_metrics(P0[fid], GT[fid], r["lines"]),
                         fdin=frame_metrics(sol["quad"], GT[fid], r["lines"])))

    def agg(sub):
        v = np.array([x[sub]["mean"] for x in rows if x[sub].get("mean") is not None], float)
        w = np.array([x[sub]["worst"] for x in rows if x[sub].get("worst") is not None], float)
        return dict(n=len(v), median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2),
                    worst_med=round(float(np.median(w)), 2), worst_p90=round(float(np.percentile(w, 90)), 2),
                    all_le5=int(sum(1 for x in w if x <= 5.0)))

    out = dict(n=len(rows), base=agg("base"), f_fixed_056=agg("fdin"), rows=rows)
    json.dump(out, open(os.path.join(A, "fdiag.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("帧数", len(rows))
    for k in ("base", "f_fixed_056"):
        s = out[k]
        print("%-12s 角中位 %6.2f  p90 %6.2f  最差角中位 %6.2f p90 %6.2f  全≤5%% %d/%d"
              % (k, s["median"], s["p90"], s["worst_med"], s["worst_p90"], s["all_le5"], s["n"]))
    print("FDIAG_OK")


if __name__ == "__main__":
    main()
