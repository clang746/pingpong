# -*- coding: utf-8 -*-
"""检查 EMDB 的 SMPL GT 能不能用我们手上的 SMPL_NEUTRAL 复现它给的 kp2d（2D 投影）。
同时确认 extrinsics 的方向（world->cam 还是 cam->world）和世界系哪个轴朝上。"""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, "/gemini/code/zoo/hum32/weights")
import numpy.core as _nc  # noqa: E402

for _k in ("", ".multiarray", ".numeric", ".umath", "._multiarray_umath"):
    try:
        sys.modules.setdefault("numpy._core" + _k, __import__("numpy.core" + _k, fromlist=["x"]))
    except Exception:
        pass
import torch  # noqa: E402
import smplx  # noqa: E402

ROOT = "/gemini/data-1/wb054/P5/P5"
MODEL = "/gemini/code/zoo/hum32/weights/body_models/smpl/SMPL_NEUTRAL.pkl"


def main():
    seq = sys.argv[1] if len(sys.argv) > 1 else "41_indoor_jogging_workout"
    p = os.path.join(ROOT, seq, "P5_%s_data.pkl" % seq)
    d = pickle.load(open(p, "rb"))
    K = np.asarray(d["camera"]["intrinsics"], float)
    E = np.asarray(d["camera"]["extrinsics"], float)
    S = d["smpl"]
    N = d["n_frames"]
    print("seq %s N=%d gender=%s f=%.1f wh=%dx%d" % (seq, N, d["gender"], K[0, 0], d["camera"]["width"], d["camera"]["height"]))
    print("E[0]=\n", np.round(E[0], 4))
    print("trans[0]=", np.round(S["trans"][0], 3), " z range", np.round(S["trans"][:, 2].min(), 2), np.round(S["trans"][:, 2].max(), 2))
    m = smplx.create(MODEL, model_type="smpl", gender="neutral", batch_size=N)
    go = torch.tensor(np.asarray(S["poses_root"], np.float32)).reshape(N, 1, 3)
    bp = torch.tensor(np.asarray(S["poses_body"], np.float32)).reshape(N, 23, 3)
    out = m(betas=torch.tensor(np.asarray(S["betas"], np.float32)[None].repeat(N, 0)),
            global_orient=go, body_pose=bp, transl=torch.tensor(np.asarray(S["trans"], np.float32)))
    J = out.joints.detach().numpy()
    kp = np.asarray(d["kp2d"], float)
    for mode in ("w2c", "c2w"):
        errs = []
        for t in range(0, N, max(1, N // 12)):
            M = E[t] if mode == "w2c" else np.linalg.inv(E[t])
            Xc = J[t, :24] @ M[:3, :3].T + M[:3, 3]
            z = np.maximum(Xc[:, 2], 1e-6)
            uv = np.stack([K[0, 0] * Xc[:, 0] / z + K[0, 2], K[1, 1] * Xc[:, 1] / z + K[1, 2]], 1)
            errs.append(np.median(np.linalg.norm(uv - kp[t], axis=1)))
        print("  %s: 中位 2D 误差 %.1f px" % (mode, float(np.median(errs))))
    for ax in range(3):
        print("  world axis %d: head-ankle 差 %.3f m（该轴朝上应约 +1.4）" % (ax, float(np.median(J[:, 15, ax] - J[:, 7, ax]))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
