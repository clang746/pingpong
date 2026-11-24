# -*- coding: utf-8 -*-
"""任务-050 第九轮：角点模型**绝对值评分**（只用 044 位姿当尺子，不用人标）。

口径（第九轮开跑前定死）
------------------------
label = `final.json` 里该场的 044 位姿四角（外沿 2.74×1.525，960 宽空间）。
pred  = 角点模型的预测四角（同空间、同 canon 顺序）。
  err_px = 4 个角点到 label 对应角点的平均欧氏距离
  err_pct = err_px / 台面长边像素宽        ← 产品口径：「框住了没有」看这个
分档：≤10% 可用 / 10–25% 接近 / 25–50% 偏 / >50% 严重偏。

同时给「朝向是否翻转」诊断：把 pred 的 4 个点与 label 做 8 种排列匹配（含对角翻转），
取最小误差的排列；如果不是恒等排列，说明模型把长边起点/方向搞反了（这会让下游配准崩）。

用法：
  /gemini/code/envs/tbl36/bin/python tbl50_kpeval.py --pred /gemini/data-1/tbl50_kp/quads_kp5.json
"""
import argparse
import itertools
import json
import os

import numpy as np

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
FINAL = "/gemini/data-1/tbl50_track/final.json"


def canon(q):
    """与训练同一个口径：极角排序（顺时针）+ x+y 最小的角当起点。见 tbl50_kptrain.canon。"""
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]
    return np.roll(q, -int(np.argmin(q[:, 0] + q[:, 1])), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="/gemini/data-1/tbl50_kp/quads_kp.json")
    ap.add_argument("--final", default=FINAL)
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = {r["sk"]: r for r in json.load(open(a.final, encoding="utf-8"))}
    preds = json.load(open(a.pred, encoding="utf-8"))
    out = []
    print("%-24s %-7s %8s %8s %7s %6s %s"
          % ("场次", "机位", "误差px", "台面宽px", "占比", "排列", "抖动px"))
    print("-" * 78)
    for p in preds:
        sk = p["sk"]
        r = rows.get(sk)
        if not p.get("ok") or not r or not r.get("timeline"):
            continue
        vw = r.get("video_w") or 960
        s = 960.0 / float(vw)
        lab = canon(np.asarray(r["timeline"][0]["quad"], float) * s)
        pr = canon(np.asarray(p["quad"], float))
        side = float(np.mean([np.linalg.norm(lab[1] - lab[0]), np.linalg.norm(lab[2] - lab[3])]))
        best = None
        for k, perm in enumerate(itertools.permutations(range(4))):
            d = float(np.mean(np.linalg.norm(pr[list(perm)] - lab, axis=1)))
            if best is None or d < best[0]:
                best = (d, perm)
        err, perm = best
        ident = tuple(range(4))
        tag = "恒等" if perm == ident else ("反序" if perm == (3, 2, 1, 0) else "错序")
        out.append(dict(sk=sk, kind=p.get("kind"), err_px=err, side_px=side,
                        pct=err / max(side, 1.0) * 100.0, perm=list(perm), perm_tag=tag,
                        spread=p.get("spread_px"), conf=p.get("conf")))
        print("%-24s %-7s %8.2f %8.1f %6.1f%% %6s %6.1f"
              % (sk[:24], p.get("kind"), err, side, err / max(side, 1.0) * 100, tag,
                 p.get("spread_px") or 0.0))
    if not out:
        print("没有可评的场次")
        return
    pcts = np.array([r["pct"] for r in out])
    errs = np.array([r["err_px"] for r in out])
    b = [(pcts <= 10).sum(), ((pcts > 10) & (pcts <= 25)).sum(),
         ((pcts > 25) & (pcts <= 50)).sum(), (pcts > 50).sum()]
    print()
    print("汇总 %s：%d 场" % (a.tag or os.path.basename(a.pred), len(out)))
    print("  中位 误差 %.1f px = %.1f%% 台面宽 | 均值 %.1f%% | p90 %.1f%%"
          % (np.median(errs), np.median(pcts), pcts.mean(), np.percentile(pcts, 90)))
    print("  ≤10%% %d 场 | 10–25%% %d 场 | 25–50%% %d 场 | >50%% %d 场" % tuple(b))
    print("  排列异常（非恒等）%d 场" % sum(1 for r in out if r["perm_tag"] != "恒等"))
    print("  误差最优 3 场：" + ", ".join("%s %.1f%%" % (r["sk"][:18], r["pct"])
                                          for r in sorted(out, key=lambda x: x["pct"])[:3]))
    print("  误差最差 3 场：" + ", ".join("%s %.1f%%" % (r["sk"][:18], r["pct"])
                                          for r in sorted(out, key=lambda x: -x["pct"])[:3]))
    if a.out:
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("KPEVAL_OK → %s" % a.out)


if __name__ == "__main__":
    main()
