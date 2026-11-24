# -*- coding: utf-8 -*-
"""任务-051 · 变体 C 合并：四路相位 30fps 的 GVHMR 输出按源帧交错拼回 120fps，量腕峰。

与 30fps（B，取相位 0）比：C/B 的比值就是采样损失（任务单判定口径）。
峰一律用 100 ms 时间中值（帧率无关口径，049 定的）。
"""
import argparse
import glob
import json

import numpy as np


def wrist_series(J, fps, frames):
    """右腕(10) 速度，dt 用真实源帧差/fps（交错后 3/5 帧间隙混合，按时间算才对）。"""
    w = J[:, 10, :]
    d = np.linalg.norm(np.diff(w, axis=0), axis=1)
    dt = np.diff(frames).astype(float) / fps
    v = np.where(dt > 0, d / np.maximum(dt, 1e-9), 0.0)
    return np.r_[v, v[-1]]


def medfilt_time(v, fps, ms=100.0):
    k = max(1, int(round(fps * ms / 1000.0)))
    if k % 2 == 0:
        k += 1
    if k <= 1:
        return v
    pad = k // 2
    vp = np.pad(v, pad, mode="edge")
    return np.median(np.stack([vp[i:i + len(v)] for i in range(k)]), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True,
                    help="四个相位目录（varc_p0..p3），里面找 J_*_30fps.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    parts = []
    for d in a.dirs:
        hit = sorted(glob.glob(d + "/J_*_30fps.npz"))
        if not hit:
            raise SystemExit("缺 " + d)
        z = np.load(hit[0], allow_pickle=True)
        fr = np.asarray(z["frames"], int)
        J = np.asarray(z["joints_cam"], float)
        fps = float(z["fps"])
        parts.append((fr, wrist_series(J, fps, fr)))
        print("%s: %d 帧 %.0f fps" % (d, len(fr), fps))

    allfr = np.concatenate([p[0] for p in parts])
    allv = np.concatenate([p[1] for p in parts])
    order = np.argsort(allfr, kind="stable")
    allfr, allv = allfr[order], allv[order]
    # 同一源帧只留一个（相位间 1 帧重叠端点）
    uniq, idx = np.unique(allfr, return_index=True)
    allv = allv[idx]
    fps_c = 120.0
    vc = medfilt_time(allv, fps_c)

    # B：相位 0 的 30fps
    fr_b, v_b = parts[0]
    vb = medfilt_time(v_b, 30.0)
    res = {
        "n_c": int(len(uniq)), "fps_c": fps_c,
        "peak_c_raw": float(allv.max()), "peak_c_100ms": float(vc.max()),
        "peak_b_raw": float(v_b.max()), "peak_b_100ms": float(vb.max()),
        "ratio_100ms": float(vc.max() / max(vb.max(), 1e-9)),
        "p50_c": float(np.percentile(vc, 50)), "p50_b": float(np.percentile(vb, 50)),
    }
    print(json.dumps({k: round(v, 3) for k, v in res.items()}, indent=1))
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("写出", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
