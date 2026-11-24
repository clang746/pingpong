# -*- coding: utf-8 -*-
"""验证：f 方向的似然面到底有多平？局部 σ(f) 和实际剖面差多少？

对指定帧：
  ① 打印局部 σ(f)/f、σ(c)；
  ② 固定其它 6 个参数在最优解，只扫 f（0.3x–3x），画残差剖面（RMS px）；
  ③ 用剖面的 Δχ²=9 区间算「真实」f 区间，和局部 σ 对比。

用法：
  /gemini/code/envs/zs10/bin/python tbl56_prof.py --frames v0001_f0000050,v0010_f0000175
"""
import argparse
import json
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "/gemini/code/zoo/tbl50")
from tbl56_sigma import (EDGES_C, assign, cam_center, resid, sigma_of)  # noqa: E402

LBL = "/gemini/data-1/tbl50_human_all/labels.json"
IDENT = "/gemini/data-1/tbl50_human_all/ident.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="v0001_f0000050,v0010_f0000175")
    a = ap.parse_args()
    lbl = {r["frame_id"]: r for r in json.load(open(LBL, encoding="utf-8"))}
    ident = json.load(open(IDENT, encoding="utf-8"))

    for fid in a.frames.split(","):
        r, iv = lbl[fid], ident[fid]
        W, H = r["W"], r["H"]
        cx, cy = W / 2.0, H / 2.0
        segs = [np.asarray(s, float) for s in r["lines"][:4]]
        th0 = np.array(iv["theta"], float)
        sel, perm, _ = assign(segs, EDGES_C, th0, cx, cy)
        sg = sigma_of(th0, segs, sel, cx, cy)
        print("\n" + "=" * 70)
        print("%s  f0=%.0f (f/W=%.2f) h0=%.2f  perm=%s" % (
            fid, th0[6], th0[6] / W, cam_center(th0)[2], perm))
        print("  局部：σ(f)/f=%.2f%%  σ(c)=%.3f m  线残差=%.2f px"
              % (sg["sigma_f_pct"], sg["sigma_c_m"], sg["line_med_px"]))

        # 固定其余 6 参，只扫 f
        print("  f 剖面（固定 R,t，只改 f；RMS px / Δχ² vs 最优）：")
        best = None
        rows = []
        for mult in (0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.0, 2.5, 3.0):
            th = th0.copy()
            th[6] = th0[6] * mult
            rr = resid(th, segs, sel, cx, cy)
            rms = float(np.sqrt(np.mean(rr ** 2)))
            rows.append((mult, th[6], rms))
            if best is None or rms < best[1]:
                best = (mult, rms)
        for mult, f, rms in rows:
            dchi = 8 * (rms ** 2 - min(x[2] for x in rows) ** 2) / 4.0
            print("     f×%.2f = %7.0f   RMS %5.2f px   Δχ² %6.1f %s"
                  % (mult, f, rms, dchi, "←" if dchi <= 9 else ""))

        # 让 R,t 也随之调整（真正的剖面似然）
        print("  剖面似然（每个 f 固定、重解 R,t）：")
        for mult in (0.4, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5):
            th = th0.copy()
            th[6] = th0[6] * mult
            idx = [0, 1, 2, 3, 4, 5]

            def res6(x6, f=th[6]):
                tt = np.concatenate([x6, [f]])
                return resid(tt, segs, sel, cx, cy)
            try:
                rr = least_squares(res6, th[idx], method="trf", max_nfev=120,
                                   xtol=1e-10, ftol=1e-10, gtol=1e-10)
                rms = float(np.sqrt(np.mean(rr.fun ** 2)))
                h = float(cam_center(np.concatenate([rr.x, [th[6]]]))[2])
                print("     f=%7.0f  RMS %5.2f px  h=%.2f m" % (th[6], rms, h))
            except Exception as e:
                print("     f=%7.0f  失败 %s" % (th[6], e))


if __name__ == "__main__":
    main()
