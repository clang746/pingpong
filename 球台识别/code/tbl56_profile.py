# -*- coding: utf-8 -*-
"""任务-056 第二步 · 阶段四：剖面相隔（profile likelihood）——真实 σ(f)/f。

为什么不用局部 σ
----------------
局部 Σ=σ²(JᵀJ)⁻¹ 是二次近似。实测（tbl56_prof.py）：
  v0001_f0000050：局部 σ(f)/f 3.3%，剖面 Δχ²≤9 的区间实际 ≈ 8–9%（低估 2.6 倍）
  v0010_f0000175：局部 5.4%，剖面实际 ≈ 17%（低估 3 倍）
原因：残差不是高斯（组员画线有 5–16 px 的重复性误差），且 f 方向的非线性强。

做法
----
固定 f 在 0.55–1.8 倍的网格上，重解其余 6 个参数（R,t），得剖面 RMS；
Δχ² = n·(RMS² − RMS_min²)/σ²，取 Δχ² = 9（3σ，单参数）的区间 → σ_f/f = (f_hi−f_lo)/(6 f_best)。
σ(c) 用同一个膨胀因子 k = σ_f(剖面)/σ_f(局部) 放大局部 σ(c)（k 夹在 1–6）。

指派：用初值下「每条线到所指派边的距离 ≤ 20 px」的约束筛掉错误指派
（v10 的反例把某条线判给中线，初值距离 99 px，物理上不成立）。

用法：
  /gemini/code/envs/zs10/bin/python tbl56_profile.py [--limit N]
"""
import argparse
import itertools
import json
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl56_sigma import (EDGES_C, L, SIGMA_PX, WDT, assign, cam_center,  # noqa: E402
                         resid, seg_dist, sigma_of)

LBL = "/gemini/data-1/tbl50_human_all/labels.json"
IDENT = "/gemini/data-1/tbl50_human_all/ident.json"
OUT = "/gemini/data-1/tbl56/profile_frames.json"
GRID = (0.55, 0.65, 0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3, 1.5, 1.8)
DCHI = 9.0
ASSIGN_MAX_PX = 20.0


def profile(th0, segs, sel, cx, cy):
    """返回 f 的剖面区间与 RMS。"""
    f0 = float(th0[6])
    pts = []
    for g in GRID:
        f = f0 * g

        def res6(x6, f=f):
            return resid(np.concatenate([x6, [f]]), segs, sel, cx, cy)
        try:
            r = least_squares(res6, np.asarray(th0[None, :6], float).ravel(), method="trf",
                              max_nfev=150, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        except Exception:
            continue
        if not np.isfinite(r.fun).all():
            continue
        rms = float(np.sqrt(np.mean(r.fun ** 2)))
        th = np.concatenate([r.x, [f]])
        if cam_center(th)[2] <= 0.05:
            continue
        pts.append((f, rms))
    if len(pts) < 4:
        return None
    pts.sort()
    fs = np.array([p[0] for p in pts])
    rms = np.array([p[1] for p in pts])
    i = int(np.argmin(rms))
    rmin = rms[i]
    n = 2 * len(segs)
    dchi = n * (rms ** 2 - rmin ** 2) / (SIGMA_PX ** 2)

    def cross(idx_from, step):
        """从最优点向一侧找 Δχ²=9 的跨界点（log f 线性插值）。"""
        j = idx_from
        while 0 <= j + step < len(fs):
            k = j + step
            if dchi[k] > DCHI:
                t = (DCHI - dchi[j]) / (dchi[k] - dchi[j])
                return float(np.exp(np.log(fs[j]) + t * (np.log(fs[k]) - np.log(fs[j]))))
            j = k
        return float(fs[j])          # 撞到网格边界，标为截断
    lo = cross(i, -1)
    hi = cross(i, +1)
    return dict(f_best=float(fs[i]), rms_best=float(rmin), f_lo=lo, f_hi=hi,
                clipped_low=bool(lo <= fs[0] * 1.001),
                clipped_high=bool(hi >= fs[-1] * 0.999),
                prof=[[float(a), float(b)] for a, b in zip(fs, rms)], dchi=[float(x) for x in dchi])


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
        # 指派：只用初值下距离都 ≤20px 的候选（排除「线0 判给中线」这类错误指派）
        ok_perms = []
        for perm in itertools.permutations(range(5), len(segs)):
            d = [seg_dist(segs[j], EDGES_C[perm[j]], th0, cx, cy) for j in range(len(segs))]
            if max(d) <= ASSIGN_MAX_PX:
                ok_perms.append((sum(d), perm, d))
        if not ok_perms:
            ok_perms = [(0.0, tuple(assign(segs, EDGES_C, th0, cx, cy)[1]),
                         [0.0] * len(segs))]
        ok_perms.sort()
        _, perm, dists = ok_perms[0]
        sel = [EDGES_C[k] for k in perm]

        sg = sigma_of(th0, segs, sel, cx, cy)
        pf = profile(th0, segs, sel, cx, cy)
        if sg is None or pf is None:
            rows.append(dict(frame_id=fid, video_id=str(iv["video_id"]), ok=False))
            continue
        sf_local = sg["sigma_f_pct"] / 100.0
        sf_prof = (pf["f_hi"] - pf["f_lo"]) / (6.0 * pf["f_best"])
        k = float(np.clip(sf_prof / max(sf_local, 1e-6), 1.0, 6.0))
        rows.append(dict(
            frame_id=fid, video_id=str(iv["video_id"]), session_key=iv.get("session_key"),
            W=W, H=H, ok=True, perm=list(perm), assign_dmax_px=round(max(dists), 2),
            n_perm_ok=len(ok_perms),
            f_best=pf["f_best"], f_lo=pf["f_lo"], f_hi=pf["f_hi"],
            rms_best=pf["rms_best"],
            clipped_low=pf["clipped_low"], clipped_high=pf["clipped_high"],
            sigma_f_pct_prof=100.0 * sf_prof,
            sigma_f_pct_local=sg["sigma_f_pct"],
            sigma_c_m_local=sg["sigma_c_m"],
            inflate=k,
            sigma_c_m=min(sg["sigma_c_m"] * k, 50.0),
            h_best=float(cam_center(np.concatenate([np.array(iv["theta"], float)[:6],
                                                    [pf["f_best"]]]))[2]),
            prof=pf["prof"], dchi=pf["dchi"]))
        if (i + 1) % 20 == 0:
            print("  ... %d/%d" % (i + 1, len(fids)), flush=True)

    ok = [r for r in rows if r.get("ok")]
    print("\n解出 %d/%d 帧" % (len(ok), len(rows)))

    def q(v, ps=(10, 50, 90, 100)):
        v = np.array([x for x in v if x is not None])
        return " / ".join("%.3g" % np.percentile(v, p) for p in ps) if len(v) else "—"

    print("σ(f)/f 剖面 %%：", q([r["sigma_f_pct_prof"] for r in ok]))
    print("σ(f)/f 局部 %%：", q([r["sigma_f_pct_local"] for r in ok]))
    print("膨胀因子 k   ：", q([r["inflate"] for r in ok]))
    print("σ(c) 校正后 m：", q([r["sigma_c_m"] for r in ok]))
    print("f 区间截断（撞网格边界）: low %d  high %d"
          % (sum(1 for r in ok if r["clipped_low"]), sum(1 for r in ok if r["clipped_high"])))
    for thr in (5, 10, 15, 20, 30, 50):
        n = sum(1 for r in ok if r["sigma_f_pct_prof"] <= thr)
        print("  σ(f)/f(剖面) ≤%3d%%：%3d 帧 (%.0f%%)" % (thr, n, 100.0 * n / max(len(ok), 1)))
    for thr in (0.1, 0.15, 0.2, 0.3, 0.5):
        n = sum(1 for r in ok if r["sigma_c_m"] <= thr)
        print("  σ(c)(校正)   ≤%.2fm：%3d 帧 (%.0f%%)" % (thr, n, 100.0 * n / max(len(ok), 1)))
    n_ok_perm = sum(1 for r in ok if r["n_perm_ok"] == 1)
    print("指派唯一（初值下只有 1 种 ≤20px）的帧：%d/%d" % (n_ok_perm, len(ok)))

    json.dump(dict(rows=rows, grid=GRID, dchi=DCHI, assign_max_px=ASSIGN_MAX_PX),
              open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("PROFILE_OK -> %s" % a.out)


if __name__ == "__main__":
    main()
