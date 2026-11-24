# -*- coding: utf-8 -*-
"""任务-050 · 双链路合议：044 路线 I 的四角和 050 模型的四角各当一次初值，
按**白线证据**（残差 + 覆盖率，refine 内部指标，不看任何真值）选一个当最终初值。

性质上和 044 refine_from_quad 的「撒候选按证据选」一样，只是候选来自两条独立链路——
语义来源不同（SAM2 分割 vs 自训分割），错的地方往往不重合。选出来的初值再交给
tbl50_eval 统一精配准+门控（同一把尺）。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = r"E:/乒乓球动作识别"
for p in (MAIN + "/analysis", MAIN + "/backend", os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import tbl44_geom as G       # noqa: E402
import tbl44_pipeline as PL  # noqa: E402
from tbl44_posegrid import load_grays  # noqa: E402

OUT50 = DATA_ROOT + "/_wb_050"


def evidence_score(info):
    """refine 内部证据分：残差越小、锁上的边越多越好。和 fit_pose_f 的打分同款。"""
    res = info.get("res_med")
    okr = info.get("ok_ratio") or 0.0
    if res is None or not np.isfinite(res) or res >= 998:
        res = 8.0
    return -min(float(res), 8.0) + 3.0 * float(okr), float(res)


def refine_one(gs, q0):
    H, W = gs[0].shape
    ff = G.fit_pose_f(gs[0], np.asarray(q0, float), W, H)
    f = ff["f"] if ff is not None else None
    q, pose, info, f2 = PL.refine_from_quad(gs, np.asarray(q0, float), f, multi=True)
    if q is None:
        return None, None, None, dict(res_med=None, ok_ratio=0.0)
    sc, res = evidence_score(info)
    return q, pose, f2, dict(res_med=res, ok_ratio=info.get("ok_ratio"), sc=sc,
                             white=info.get("white_score"), f_fit=(ff["f"] if ff else None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=os.path.join(OUT50, "eval", "quads_baseI.json"),
                    help="路线 A 四角 json（list rows with sk/ok/quad）")
    ap.add_argument("--b", default=os.path.join(OUT50, "eval", "quads_model.json"))
    a = ap.parse_args()

    def load(path):
        d = json.load(open(path, encoding="utf-8"))
        out = {}
        for r in (d if isinstance(d, list) else [dict(sk=k, **v) for k, v in d.items()]):
            q = r.get("quad")
            out[r["sk"]] = None if (r.get("ok") is False or q is None) else np.asarray(q, float)
        return out

    qa, qb = load(a.a), load(a.b)
    idx = json.load(open(DATA_ROOT + "/_wb_044/tbl44_index.json", encoding="utf-8"))
    sks = sorted(k for k, v in idx.items() if v.get("corners"))
    rows = []
    print("%-26s %8s %8s %8s %6s %6s" % ("场次", "A证据分", "B证据分", "选", "A残差", "B残差"))
    for sk in sks:
        gs = load_grays(sk, 5)
        if not gs:
            rows.append(dict(sk=sk, ok=False, reason="无帧"))
            continue
        ra = refine_one(gs, qa.get(sk)) if qa.get(sk) is not None else None
        rb = refine_one(gs, qb.get(sk)) if qb.get(sk) is not None else None
        sa = ra[3].get("sc") if ra and ra[0] is not None else -99
        sb = rb[3].get("sc") if rb and rb[0] is not None else -99
        pick = "A" if sa >= sb else "B"
        src = ra if pick == "A" else rb
        if src is None or src[0] is None:
            rows.append(dict(sk=sk, ok=False, reason="两条链路都没出可用四角"))
            print("%-26s %8s %8s %8s" % (sk, "-", "-", "无"))
            continue
        q, pose, f, info = src
        rows.append(dict(sk=sk, ok=True, W=gs[0].shape[1], H=gs[0].shape[0],
                         pick=pick, sc_a=sa, sc_b=sb,
                         res_a=(ra[3].get("res_med") if ra else None),
                         res_b=(rb[3].get("res_med") if rb else None),
                         quad=q.tolist(), f=float(f), how="fuse%s" % pick))
        print("%-26s %8.2f %8.2f %8s %6.2f %6.2f"
              % (sk, sa, sb, pick,
                 ra[3].get("res_med") if ra and ra[0] is not None else -1,
                 rb[3].get("res_med") if rb and rb[0] is not None else -1), flush=True)
    pj = os.path.join(OUT50, "eval", "quads_fuse.json")
    json.dump(rows, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    n_ok = sum(1 for r in rows if r.get("ok"))
    print("FUSE_OK %d/%d → %s" % (n_ok, len(rows), pj))


if __name__ == "__main__":
    main()
