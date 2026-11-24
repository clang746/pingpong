# -*- coding: utf-8 -*-
"""任务-050 第十一轮：多帧合议的**锚定+救援**规则（离线跑，不占 GPU）。

为什么不再用"直接取中位"
------------------------
实测（11-18）：±12 帧直接取中位，中位误差仍是 0.8%，但 ≤5% 的帧从 94/101 掉到 86/101，
留出从 17/19 掉到 13/19（`school_team__closeup` 0.6% → 28%）。
原因是本帧本来就很准时，邻居帧的差异（球员移动、机位微漂）反而把结果拖走。

规则
----
1. **锚定**：先看标签帧自己的那一帧（`base`）质量——边界解释率 `in5` 高、拟合残差 `med` 小
   → 直接用 base，不信邻居；
2. **救援**：base 质量差（被挡/糊）时，才用邻居的中位，但要求邻居彼此一致
   （离散度 ≤ 3% 台长），否则还是用 base；
3. 规则的两个阈值**只在非留出帧上选**，留出帧只用来报数（避免调参泄漏）。

用法（CPU）：
  /gemini/code/envs/tbl36/bin/python tbl50_anchor.py --pred /gemini/data-1/tbl50_human/pred_mf2.json
"""
import argparse
import json
import sys

import numpy as np

D = "/gemini/data-1/tbl50_human"
HOLDOUT = ["ball_trajectory__front_side", "school_team__closeup", "matches__004"]


def is_ho(name):
    return any(name.startswith(h) for h in HOLDOUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=D + "/pred_mf2.json")
    ap.add_argument("--out", default=D + "/pred_anchor.json")
    a = ap.parse_args()
    j = json.load(open(a.pred, encoding="utf-8"))
    diag = {d["frame_id"]: d for d in j["diag"] if d.get("ok")}
    lab = {r["frame_id"]: r for r in json.load(open(D + "/labels.json", encoding="utf-8"))}

    def pick(d, T1, T2, T3):
        base = d.get("base")
        if base is None:
            return None
        if float(d.get("base_in5", 0)) >= T1 and float(d.get("base_med", 99)) <= T2:
            return base                      # 锚定：本帧够好
        side = float(d.get("spread_in", 99))
        if side <= T3 * 1.0 and d.get("n_keep", 0) >= 3:
            return j["frames"][d["frame_id"]]  # 救援：邻居一致
        return base

    # ---- 在非留出帧上选阈值 ----
    tr = [f for f in diag if not is_ho(lab.get(f, {}).get("session_key", ""))]

    def score_of(vals):
        v = np.array(vals)
        return float(np.median(v)), int((v <= 5).sum())

    sys.path.insert(0, ".")
    from tbl50_lineeval import frame_err        # 复用同一把尺子
    best = None
    for T1 in (0.25, 0.3, 0.35, 0.4, 0.45):
        for T2 in (6.0, 8.0, 10.0, 12.0):
            for T3 in (2.0, 3.0, 4.0):
                pcts = []
                for fid in tr:
                    q = pick(diag[fid], T1, T2, T3)
                    if q is None:
                        continue
                    p, _, _ = frame_err(q, lab[fid]["lines"])
                    if p is not None:
                        pcts.append(p)
                med, n5 = score_of(pcts)
                key = (n5, -med)                 # 先要 ≤5% 帧多，再要中位小
                if best is None or key > best[0]:
                    best = (key, T1, T2, T3, med, n5, len(pcts))
    _, T1, T2, T3, med, n5, n = best
    print("在非留出帧上选到：in5≥%.2f 且 med≤%.0f 用本帧；否则邻居离散≤%.0f%% 才救援"
          % (T1, T2, T3))
    print("  训练帧 %d：中位 %.2f%%  ≤5%% %d/%d" % (n, med, n5, n))
    out = {}
    for fid, d in diag.items():
        q = pick(d, T1, T2, T3)
        if q is not None:
            out[fid] = q
    json.dump(dict(frames=out, diag=j["diag"]), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    # 留出帧单独报（只用，不参与选阈值）
    ho = [f for f in diag if is_ho(lab.get(f, {}).get("session_key", ""))]
    if ho:
        pcts = []
        for fid in ho:
            q = pick(diag[fid], T1, T2, T3)
            if q is None:
                continue
            p, _, _ = frame_err(q, lab[fid]["lines"])
            if p is not None:
                pcts.append(p)
        m, k = score_of(pcts)
        print("  留出帧 %d：中位 %.2f%%  ≤5%% %d/%d" % (len(pcts), m, k, len(pcts)))
    print("ANCHOR_OK → %s（阈值 T1=%.2f T2=%.0f T3=%.0f）" % (a.out, T1, T2, T3))


if __name__ == "__main__":
    main()
