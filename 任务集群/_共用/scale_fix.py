"""尺度校准：把人整体放大/缩小到"脚踩地"，同时不改变画面位置和关节角度。

**做法（Claude 2026-11-03 指定）**：在**相机坐标系**里，把这个人所有 3D 关节一起乘一个 k。
- 等于以相机为中心整体放大 → 投到画面上的 2D 位置**一点不变**（乘的是同一条射线上的深度）；
- 关节角度也完全不变（所有边长同比例缩放）；
- 人"变大一号，同时站远一点"。

k 怎么求：每帧取两只脚里**低的那只**的脚底，对所有帧取中位数，选一个 k 让它正好落在地面 −0.76。
（打球时总有一只脚着地，所以取"低的那只"而不是两只的平均。）

脚底 = BODY_25 的踝关节（11 右 / 14 左）再往下 0.07 m（成人踝关节中心离脚底约 7 cm）。

**产物**：`<DATA_ROOT>/_wb_011\\scale_fix.json`

用法：python analysis/scale_fix.py
只读库、只读 npz，不写任何平台数据。
"""
import json
import os

import numpy as np
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_011"
FLOOR = -0.76          # 台面 z = 0（球台高 0.76），地面在台面下 0.76
ANKLE_H = 0.07         # 踝关节中心离脚底
R_ANK, L_ANK = 11, 14  # BODY_25：11 右踝、14 左踝
NOSE = 0


def ang(a, b, c):
    u, w = a - b, c - b
    return np.degrees(np.arccos(np.clip(
        (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1) + 1e-9), -1, 1)))


def to_world(J, R, t):
    """相机坐标 → 球台坐标（台面 z=0）。J 为 (n,44,3) 行向量。"""
    return ((J.reshape(-1, 3) - t) @ R).reshape(J.shape)


def sole_z(X):
    """每帧两只脚的脚底 z，取低的那只。"""
    feet = np.stack([X[:, R_ANK, 2], X[:, L_ANK, 2]], 1) - ANKLE_H
    return feet.min(1)


def solve_k(J, R, t, floor=FLOOR):
    """求 k 使 中位(低脚脚底) = floor。z 对 k 是线性的，两次采样即可解。"""
    m1 = np.median(sole_z(to_world(J, R, t)))
    m2 = np.median(sole_z(to_world(J * 1.1, R, t)))
    if abs(m2 - m1) < 1e-9:
        return 1.0
    k = 1.0 + (floor - m1) * 0.1 / (m2 - m1)
    return float(np.clip(k, 0.5, 3.0))


def main():
    pnp = json.load(open(os.path.join(D, "session_pnp.json"), encoding="utf-8"))
    rows = []
    for sk, p in pnp.items():
        J = np.load(os.path.join(D, "clips", "%d_3d.npz" % p["video"]))["joints3d"].astype(np.float64)
        R, t = np.array(p["R"]), np.array(p["t"])
        ok = np.isfinite(J[:, 0, 0])
        if ok.sum() < 10:
            print("%-28s 有效帧太少" % sk)
            continue
        J = J[ok]
        k = solve_k(J, R, t)

        X0, X1 = to_world(J, R, t), to_world(J * k, R, t)
        h0 = float(np.median(np.linalg.norm(X0[:, NOSE] - 0.5 * (X0[:, R_ANK] + X0[:, L_ANK]), axis=1)))
        h1 = float(np.median(np.linalg.norm(X1[:, NOSE] - 0.5 * (X1[:, R_ANK] + X1[:, L_ANK]), axis=1)))
        f0, f1 = sole_z(X0), sole_z(X1)

        # 两个不变量：肘角、2D 投影，都应该完全不变
        de = float(np.max(np.abs(ang(X0[:, 2], X0[:, 3], X0[:, 4]) - ang(X1[:, 2], X1[:, 3], X1[:, 4]))))
        K = np.array([[p["focal"], 0, p["size"][0] / 2], [0, p["focal"], p["size"][1] / 2], [0, 0, 1]], float)
        u0 = K @ J[10].T
        u1 = K @ (J * k)[10].T
        dpix = float(np.max(np.abs(u0[:2] / u0[2] - u1[:2] / u1[2])))

        # 反证：如果按"身高 1.55 m"来定 k，脚会沉到地下多少
        kh = 1.55 / h0
        fh = float(np.median(sole_z(to_world(J * kh, R, t))))

        rows.append(dict(session=sk, video=p["video"], frames=int(ok.sum()), k=round(k, 3),
                         h_before=round(h0, 3), h_after=round(h1, 3),
                         foot_before=round(float(np.median(f0)), 3), foot_after=round(float(np.median(f1)), 3),
                         foot_p5=round(float(np.percentile(f1, 5)), 3),
                         foot_p95=round(float(np.percentile(f1, 95)), 3),
                         k_for_h155=round(kh, 3), foot_at_h155=round(fh, 3),
                         elbow_maxdiff=de, proj_maxdiff_px=dpix))
        print("%-28s 帧%4d k=%.3f 身高 %.2f→%.2f 脚底 %+.2f→%+.2f | 按1.55定k需%.3f 届时脚底%+.2f | 肘角差%.1e 投影差%.1e" % (
            sk, ok.sum(), k, h0, h1, np.median(f0), np.median(f1), kh, fh, de, dpix))

    json.dump(rows, open(os.path.join(D, "scale_fix.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ks = [r["k"] for r in rows]
    print("\nk %.3f–%.3f ｜ 修后身高 %.2f–%.2f ｜ 脚底中位 %.2f–%.2f" % (
        min(ks), max(ks), min(r["h_after"] for r in rows), max(r["h_after"] for r in rows),
        min(r["foot_after"] for r in rows), max(r["foot_after"] for r in rows)))
    print("写出", os.path.join(D, "scale_fix.json"))


if __name__ == "__main__":
    main()
