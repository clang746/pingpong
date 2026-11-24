# -*- coding: utf-8 -*-
"""任务-050 第十七轮：把「可辨识度」用到**自动链路**上，验证它能不能当合格判据（负责人第 3 条）。

思路：对每帧的**预测四角**做 4 点 PnP（已知矩形 + 主点，f 由该帧单应解出），
得到角点不确定度（% 台长）。它量的是「这个视角下，贴得再好也定不定得住」——
只露两条边的帧 J 奇异、不确定度大；正面视角哪怕只露一部分也定得住。

验证：拿扩展真值上的单帧预测（in-sample 960+精配准），看
  ① ident 与实际误差的 Spearman 相关；
  ② 以 ident≤X 当门槛，和旧门槛（conf≥0.55 且 in5≥0.50 且 med≤6）谁拦坏帧更准。

用法（CPU，stage4 之后跑）：
  python tbl50_ident_gate.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_ident import fit_4line, identifiability, corner_fn_factory  # noqa: E402

A = "/gemini/data-1/tbl50_human_all"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=A + "/pred_ext_insample_ref.json")
    ap.add_argument("--eval", default=A + "/eval_ext_insample.json")
    ap.add_argument("--human", default=A + "/labels_ext.json")
    ap.add_argument("--out", default=A + "/ident_gate.json")
    a = ap.parse_args()
    pred = json.load(open(a.pred, encoding="utf-8"))
    pq = pred["frames"] if isinstance(pred, dict) and "frames" in pred else pred
    rows = json.load(open(a.eval, encoding="utf-8"))
    lab = {r["frame_id"]: r for r in json.load(open(a.human, encoding="utf-8"))}

    recs = []
    for i, r in enumerate(rows):
        fid = r["frame_id"]
        q = pq.get(fid)
        if q is None:
            continue
        meta = lab.get(fid, {})
        W, H = meta.get("W", 1920), meta.get("H", 1080)
        sol = fit_4line(q, W, H)
        if sol is None:
            continue
        th = np.array(sol["theta"])

        def res(t, q2=np.array(sol["proj"]).reshape(4, 2), cx=W / 2.0, cy=H / 2.0):
            p = project_local(CORNERS_import(), rodrigues_local(t[:3]), t[3:6], t[6], cx, cy)
            return (p - q2).reshape(-1)
        cf = corner_fn_factory(0.0, W / 2.0, H / 2.0, use_f=True)
        ident = identifiability(res, cf, th, sol["side_px"])
        recs.append(dict(frame_id=fid, pct=r["pct"], ident_pct=ident,
                         fit_med=sol["med"], f=sol["f"]))
        if i % 25 == 0:
            print("  %4d/%d %s ident %.2f%%  err %.2f%%" % (i, len(rows), fid[:16],
                  (ident or -1), r["pct"]), flush=True)

    ids = np.array([x["ident_pct"] for x in recs if x["ident_pct"] is not None])
    errs = np.array([x["pct"] for x in recs if x["ident_pct"] is not None])
    from scipy.stats import spearmanr
    rho, p = spearmanr(ids, errs)
    print("Spearman(ident, 误差) = %.3f（p=%.2g，n=%d）——正数=不确定度大的帧确实更差"
          % (rho, p, len(ids)))
    print("\n门槛对比（目标：拦住误差 >5%% 的帧，尽量少伤好帧）")
    for thr in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        keep = ids <= thr
        print("  ident≤%.1f%%：拦掉 %d 帧（其中真差 %d / 全部真差 %d），误伤好帧 %d"
              % (thr, int((~keep).sum()), int((errs[~keep] > 5).sum()),
                 int((errs > 5).sum()), int((errs[~keep] <= 5).sum())))
    json.dump(recs, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("IDENTGATE_OK → %s" % a.out)


def CORNERS_import():
    from tbl50_ident import CORNERS
    return CORNERS


def rodrigues_local(w):
    from tbl50_ident import rodrigues
    return rodrigues(w)


def project_local(X, rot, t, f, cx, cy):
    from tbl50_ident import project
    return project(X, rot, t, f, cx, cy)


if __name__ == "__main__":
    main()
