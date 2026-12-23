# -*- coding: utf-8 -*-
"""把一段 HaMeR 逐帧手点跑成 hand43 的整手朝向 R0 序列（无臂退化模式，考试/外部数据用）。

与 hum40_hand43_exam 的区别：那个是 DexYCB 考试专用（按 (seq,hand) 组织 + manifest），
这个只吃一段 (T,21,3) 的手点，直接吐 R0/state，方便 T3Set 这类外部数据。

用法：
  python analysis/hum40_hand43_series.py --hamer hamer_x.npz --out r0_x.npz [--fps 60] [--hand right]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hand43_mano as HM                              # noqa: E402
import hum40_hand43_exam as EX                        # noqa: E402  (复用退化版 track_one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hamer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--focal", type=float, default=1200.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    a = ap.parse_args()

    mano = HM.Mano(os.environ.get("HAND43_MANO"))
    d = np.load(a.hamer, allow_pickle=True)
    J = np.asarray(d["joints"], float)
    meta = d["meta"] if "meta" in d.files else None
    if meta is not None:
        idx = [int(m["i"]) for m in meta]
        T = max(idx) + 1
        raw = np.full((T, 21, 3), np.nan)
        for n, i in enumerate(idx):
            raw[i] = J[n]
    else:
        raw = J
        T = len(J)
    R0, st, cf, scales = EX.track_one(mano, raw, a.fps, a.focal, a.width / 2.0, a.height / 2.0,
                                      a.width, a.height)
    # 原始 HaMeR 逐帧（不做跟踪）的整手朝向，当考试基线
    raw_R0 = np.full((T, 3, 3), np.nan)
    for t in range(T):
        if np.isfinite(raw[t]).all():
            try:
                Rs, _ = mano.ik(raw[t])
                raw_R0[t] = Rs[0]
            except Exception:
                pass
    sc = float(np.nanmedian(scales)) if np.isfinite(scales).any() else 1.0
    Jout = np.stack([(mano.rest @ R0[t].T)[HM.OP_FROM_MANO] * sc
                     + (raw[t][0] if np.isfinite(raw[t]).all() else 0.0) for t in range(T)])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    # 只保留真正有数据的帧（其余是 max(idx)+1 造成的空洞，填的是中位，不能参与评分）
    fr = np.asarray(sorted({int(m["i"]) for m in meta}), int) if meta is not None else np.arange(T)
    np.savez_compressed(a.out, R0=R0[fr], raw_R0=raw_R0[fr], state=st[fr], conf=cf[fr],
                        joints=Jout[fr], raw=raw[fr], scale=np.float32(sc), fps=np.float32(a.fps),
                        frames=fr, k=np.int32(int(meta[0]["k"])) if meta is not None else np.int32(1))
    print("SERIES_OK %d 帧（有数据）  观测/改判/推测 = %.3f/%.3f/%.3f  scale=%.3f" % (
        len(fr), (st[fr] == 0).mean(), (st[fr] == 1).mean(), (st[fr] == 2).mean(), sc))


if __name__ == "__main__":
    main()
