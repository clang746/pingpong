# -*- coding: utf-8 -*-
"""用 GT 造一份"假 M2"（COCO17，相机系，带 2cm 噪声 + 正确投影），用来验证 F/H/评估链路本身。
如果链路没毛病，评估出来的 MPJPE 应该≈噪声水平；如果远大于噪声，说明 F/H 本身在破坏。"""
import argparse
import glob
import json
import os
import sys

import numpy as np

MAP = [(5, 16), (6, 17), (7, 18), (8, 19), (9, 20), (10, 21),
       (11, 1), (12, 2), (13, 4), (14, 5), (15, 7), (16, 8)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--who", default="P5")
    ap.add_argument("--noise-cm", type=float, default=2.0)
    ap.add_argument("--seqs", default="")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(54)
    seqs = [s for s in a.seqs.split(",") if s] or sorted(
        os.path.basename(p)[len("GT_%s_" % a.who):-4] for p in glob.glob(os.path.join(a.gt_dir, "GT_%s_*.npz" % a.who)))
    for s in seqs:
        g = np.load(os.path.join(a.gt_dir, "GT_%s_%s.npz" % (a.who, s)), allow_pickle=True)
        J = np.asarray(g["joints_cam"], np.float64)     # (N,24,3)
        K = np.asarray(g["K"], float)
        N = len(J)
        O = np.zeros((N, 17, 3))
        for c, sm in MAP:
            O[:, c] = J[:, sm]
        for c in (0, 1, 2, 3, 4):
            O[:, c] = J[:, 15] + np.array([0.0, -0.05 * (c == 0) + 0.02 * (c - 2), 0.0])
        O = O + rng.normal(0, a.noise_cm / 100.0, O.shape)
        z = np.maximum(O[..., 2], 1e-6)
        uv = np.stack([K[0, 0] * O[..., 0] / z + K[0, 2], K[1, 1] * O[..., 1] / z + K[1, 2]], -1)
        kp = np.concatenate([uv, np.full((N, 17, 1), 0.9)], axis=2)
        op = os.path.join(a.out_dir, "M2_%s_%s.npz" % (a.who, s))
        np.savez_compressed(op, joints_cam=O.astype(np.float32), kp2d=kp.astype(np.float32),
                            fps=np.float32(30.0), frames=np.arange(N),
                            bbx_xyxy=np.zeros((N, 4), np.float32), track_id=np.int32(0),
                            settings=json.dumps({"fake": True, "noise_cm": a.noise_cm}))
        print("假 M2", s, N)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
