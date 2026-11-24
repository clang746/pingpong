# -*- coding: utf-8 -*-
"""任务-054 · 把 EMDB 的 SMPL 参数变成 3D 关节真值（相机系 + 世界系），供评估用。

口径（先写死）：
  - 模型：SMPL_NEUTRAL（ks2 上只有中性模型）。用中性模型重建女性/男性受试者，
    和 EMDB 自带的 kp2d（用对应性别模型投影）比，中位 2D 差 7.6 px @f≈1437、景深≈3 m ≈ 1.6 cm，
    这是本尺子的系统底噪，结果里单独记。
  - 世界系 W_d（EMDB 自己的）：**y 轴朝上**（实测头-踝差 1.371 m 在 y），x/z 水平。
    评估时另给一份 z 朝上的 W（x_w=x, y_w=−z, z_w=y），F/H 用 W。
  - 相机系 C：直接取 EMDB 的 camera.intrinsics（f 在 K[0,0]，主点在 K[0,2]/K[1,2]）
    和 extrinsics（**w2c**，实测按此投影与 kp2d 中位差 7.6 px；按 c2w 是 1744 px）。

输出 <out>/GT_<who>_<seq>.npz：
  joints_w (N,24,3) / joints_cam (N,24,3) / R_w2c (N,3,3) / t_w2c (N,3) / K / good (N,) / fps / seq
"""
import argparse
import glob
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

MODEL = "/gemini/code/zoo/hum32/weights/body_models/smpl/SMPL_NEUTRAL.pkl"


def build(pkl_path, out_path, model, fps=30.0):
    d = pickle.load(open(pkl_path, "rb"))
    S = d["smpl"]
    N = int(d["n_frames"])
    K = np.asarray(d["camera"]["intrinsics"], np.float64)
    E = np.asarray(d["camera"]["extrinsics"], np.float64)          # w2c
    J = np.zeros((N, 24, 3), np.float64)
    CH = 400
    for s0 in range(0, N, CH):
        s1 = min(N, s0 + CH)
        go = torch.tensor(np.asarray(S["poses_root"][s0:s1], np.float32)).reshape(-1, 1, 3)
        bp = torch.tensor(np.asarray(S["poses_body"][s0:s1], np.float32)).reshape(-1, 23, 3)
        with torch.no_grad():
            out = model(betas=torch.tensor(np.asarray(S["betas"], np.float32)[None].repeat(s1 - s0, 0)),
                        global_orient=go, body_pose=bp,
                        transl=torch.tensor(np.asarray(S["trans"][s0:s1], np.float32)))
        J[s0:s1] = out.joints[:, :24].detach().numpy()
    R = E[:, :3, :3]
    t = E[:, :3, 3]
    Jc = np.einsum("nij,nkj->nki", R, J) + t[:, None, :]
    good = np.asarray(d.get("good_frames_mask", np.ones(N, bool)), bool)
    np.savez_compressed(out_path, joints_w=J.astype(np.float32), joints_cam=Jc.astype(np.float32),
                        R_w2c=R.astype(np.float32), t_w2c=t.astype(np.float32),
                        K=K.astype(np.float64), good=good, fps=np.float32(fps),
                        gender=str(d.get("gender")), seq=np.str_(os.path.basename(os.path.dirname(pkl_path))),
                        wh=np.array([d["camera"]["height"], d["camera"]["width"]], np.int32))
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--who", default="P5")
    ap.add_argument("--seqs", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = smplx.create(MODEL, model_type="smpl", gender="neutral", batch_size=400)
    seqs = [s for s in a.seqs.split(",") if s] or sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(p))
    for s in seqs:
        p = os.path.join(a.root, s, "%s_%s_data.pkl" % (a.who, s))
        if not os.path.exists(p):
            print("缺 pkl", s)
            continue
        o = os.path.join(a.out, "GT_%s_%s.npz" % (a.who, s))
        n = build(p, o, m)
        print("%-28s %d 帧 → %s" % (s, n, os.path.basename(o)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
