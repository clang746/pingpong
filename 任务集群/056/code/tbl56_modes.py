# -*- coding: utf-8 -*-
"""任务-056 第二步 · 阶段三：多模式（全局）搜索——局部 σ 低估了 f 的真实不确定度。

v10 反例（已确认，背景 ORB 位移 0.5 px = 机位没动）
--------------------------------------------------
v0010_f0000175：120 种指派里 4 种线残差 ≤1.0 px，f = 436 / 935（差 2.1 倍），高度 1.65 / 0.89 m；
v0010_f0000533：3 种 ≤1.0 px，f = 626 / 1337（差 2.1 倍），高度 2.25 / 1.20 m。
而这两种解的局部 σ(f)/f 都只有 5%。**σ 是固定指派下的局部量，看不到远处的另一个极小值。**

所以真实可信度必须用「多模式散布」量：
  · 保留 120 种指派中「初值残差小」的前若干种，各自做 7 参数线残差拟合；
  · 取残差 ≤ max(1.0 px, 2×最优) 的那些解，按 f 聚类（15% 内算同一模式）；
  · n_modes = 模式数，f_spread = 模式间 f 的 max/min。
**f_spread ≈ 1 才说明 f 定得住；f_spread ≥ 1.3 基本等于「f 只知道个量级」。**

用法：
  /gemini/code/envs/zs10/bin/python tbl56_modes.py [--limit N]
"""
import argparse
import itertools
import json
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl56_sigma import (EDGES_C, assign, cam_center, resid, seg_dist,  # noqa: E402
                         sigma_of)

LBL = "/gemini/data-1/tbl50_human_all/labels.json"
IDENT = "/gemini/data-1/tbl50_human_all/ident.json"
OUT = "/gemini/data-1/tbl56/modes_frames.json"
TOP_K = 12


def fit(th0, segs, sel, cx, cy):
    try:
        r = least_squares(resid, np.asarray(th0, float), args=(segs, sel, cx, cy),
                          method="trf", x_scale=[1, 1, 1, 1, 1, 1, max(abs(th0[6]), 1.0)],
                          max_nfev=150, xtol=1e-10, ftol=1e-10, gtol=1e-10)
    except Exception:
        return None
    th = r.x
    if not np.isfinite(th).all() or th[6] <= 1.0:
        return None
    C = cam_center(th)
    if C[2] <= 0.05:
        return None
    return float(np.median(np.abs(r.fun))), th


def modes_of(th0, segs, cx, cy):
    cands = []
    for perm in itertools.permutations(range(5), len(segs)):
        sel = [EDGES_C[k] for k in perm]
        r0 = resid(th0, segs, sel, cx, cy)
        m0 = float(np.median(np.abs(r0))) if np.all(np.isfinite(r0)) else 1e9
        cands.append((m0, perm, sel))
    cands.sort(key=lambda x: x[0])
    if not cands:
        return None
    sols = []
    for m0, perm, sel in cands[:TOP_K]:
        o = fit(th0, segs, sel, cx, cy)
        if o is None:
            continue
        med, th = o
        sols.append(dict(med=med, perm=list(perm), f=float(th[6]),
                         h=float(cam_center(th)[2]), theta=th.tolist(), sel=sel))
    if not sols:
        return None
    sols.sort(key=lambda x: x["med"])
    thr = max(1.0, 2.0 * sols[0]["med"])
    good = [x for x in sols if x["med"] <= thr]
    # 按 f 聚类（15% 内算同一模式），保留每个模式里残差最小的
    modes = []
    for x in sorted(good, key=lambda y: y["med"]):
        if all(abs(x["f"] / m["f"] - 1) > 0.15 for m in modes):
            modes.append(x)
    fs = [m["f"] for m in modes]
    return dict(best=sols[0], thr=thr, n_good=len(good), n_modes=len(modes),
                f_spread=float(max(fs) / min(fs)) if len(fs) > 1 else 1.0,
                f_min=float(min(fs)), f_max=float(max(fs)),
                modes=[dict(f=m["f"], h=m["h"], med=m["med"], perm=m["perm"]) for m in modes])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=LBL)
    ap.add_argument("--ident", default=IDENT)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    lbl = {r["frame_id"]: r for r in json.load(open(a.labels, encoding="utf-8"))}
    ident = json.load(open(a.ident, encoding="utf-8"))
    fids = sorted(k for k, v in ident.items() if v.get("ok") and v.get("tier") == "4线")
    if a.limit:
        fids = fids[:a.limit]

    rows = []
    for i, fid in enumerate(fids):
        r, iv = lbl.get(fid), ident[fid]
        if r is None:
            continue
        W, H = r["W"], r["H"]
        cx, cy = W / 2.0, H / 2.0
        segs = [np.asarray(s, float) for s in r["lines"][:4]]
        th0 = np.array(iv["theta"], float)
        m = modes_of(th0, segs, cx, cy)
        if m is None:
            rows.append(dict(frame_id=fid, video_id=str(iv["video_id"]), ok=False))
            continue
        b = m["best"]
        sg = sigma_of(np.array(b["theta"]), segs, b["sel"], cx, cy)
        rows.append(dict(
            frame_id=fid, video_id=str(iv["video_id"]), session_key=iv.get("session_key"),
            W=W, H=H, ok=True,
            f_best=b["f"], h_best=b["h"], med_best=b["med"], perm_best=b["perm"],
            theta_best=b["theta"],
            n_good=m["n_good"], n_modes=m["n_modes"], f_spread=m["f_spread"],
            f_min=m["f_min"], f_max=m["f_max"], modes=m["modes"],
            f_ident0=float(th0[6]),                        # 050 原来选的那个解
            h_ident0=float(cam_center(th0)[2]),
            sigma_f_pct=sg["sigma_f_pct"] if sg else None,
            sigma_c_m=sg["sigma_c_m"] if sg else None,
            line_med=sg["line_med_px"] if sg else None))
        if (i + 1) % 20 == 0:
            print("  ... %d/%d" % (i + 1, len(fids)), flush=True)

    ok = [r for r in rows if r.get("ok")]
    print("\n解出 %d/%d 帧" % (len(ok), len(rows)))

    def q(v, ps=(10, 50, 90, 100)):
        v = np.array([x for x in v if x is not None])
        return " / ".join("%.3g" % np.percentile(v, p) for p in ps) if len(v) else "—"

    print("f_spread（模式间 f 的 max/min）：", q([r["f_spread"] for r in ok]))
    print("n_modes：", q([r["n_modes"] for r in ok]))
    for thr in (1.10, 1.15, 1.20, 1.30, 1.50, 2.00):
        n = sum(1 for r in ok if r["f_spread"] <= thr)
        print("  f_spread ≤ %.2f：%3d 帧 (%.0f%%)" % (thr, n, 100.0 * n / max(len(ok), 1)))
    print("\n局部位姿(050 原解) vs 全局最优：f 比 中位 %.3f  p10 %.3f  p90 %.3f" % (
        np.median([r["f_best"] / r["f_ident0"] for r in ok]),
        np.percentile([r["f_best"] / r["f_ident0"] for r in ok], 10),
        np.percentile([r["f_best"] / r["f_ident0"] for r in ok], 90)))
    n_same = sum(1 for r in ok if abs(r["f_best"] / r["f_ident0"] - 1) <= 0.10)
    print("  两者一致（f 差≤10%%）：%d/%d" % (n_same, len(ok)))
    nm4 = sum(1 for r in ok if 4 in r["perm_best"])
    print("  最优指派里含中线(网)的帧：%d/%d" % (nm4, len(ok)))

    json.dump(dict(rows=rows, top_k=TOP_K), open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("MODES_OK -> %s" % a.out)


if __name__ == "__main__":
    main()
