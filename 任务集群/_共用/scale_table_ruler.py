"""第 2 步（补充）：两个新口径。

用户 11-03 指出两件事，Claude 转成了做法：

**一、画面外的腿是模型编的，不能用。**
4D-Humans 在腿出了画面时照样输出腿和脚（`matches__008` 的「脚」跑到膝盖后面去了）。
所以先用平台 2D 骨架（Halpe26）判脚看不看得见：
  脚踝(15/16)、脚跟(24/25)、大脚趾(20/21) 的置信度都 ≥0.3，且坐标离画面边缘 >10 px，
  这只脚这一帧才算「看得见」；**两只脚都看得见**的帧才用来求 k。

**二、用球台当尺子。**
球台高 0.76、长 2.74、宽 1.525，PnP 已经把它的位置算死，这是唯一精确的尺子。
但尺子只能量离镜头差不多远的东西，所以要假设打球的人站在端线后 d 米（0.2 / 0.5 / 0.8 三档），
由「髋的 x = 0−d 或 2.74+d」求出这个点该在的深度，再和 HMR 给的深度比，得到 k。

推导：以相机为中心缩放不改变视线方向，所以
    k = (x_目标 − C_x) / (x_当前 − C_x)
C 是相机在球台系的位置，x_当前 是当前重建里髋的 x。这个 k 和「脚踩地」求出来的 k 是同一族。

产物：`<DATA_ROOT>/_wb_012\\scale_table_ruler.json`
用法：python analysis/scale_table_ruler.py
"""
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

D = DATA_ROOT + "/_wb_011"
OUT = DATA_ROOT + "/_wb_012"
TL, TW, TH = 2.74, 1.525, 0.76
FLOOR = -0.76
ANKLE_H = 0.07

# Halpe26
H_L_ANK, H_R_ANK = 15, 16
H_L_HEEL, H_R_HEEL = 24, 25
H_L_TOE, H_R_TOE = 20, 21
H_L_SHO, H_R_SHO = 5, 6
H_L_HIP, H_R_HIP = 11, 12
H_NOSE = 0
# BODY_25
B_NOSE, B_MIDHIP = 0, 8
B_R_ANK, B_L_ANK = 11, 14


def make_normalizer(p):
    e1, e2 = (TL, TW) if p["long01"] else (TW, TL)
    sg = p["handed"]
    obj = np.array([[0, 0], [e1, 0], [e1, sg * e2], [0, sg * e2]], float)
    edges = np.roll(obj, -1, axis=0) - obj
    i = int(np.argmax(np.linalg.norm(edges, axis=1)))
    th = np.arctan2(edges[i, 1], edges[i, 0])
    c = obj.mean(0)
    ca, sa = np.cos(-th), np.sin(-th)

    def norm(P):
        P = np.asarray(P, float)
        x, y = P[:, 0] - c[0], P[:, 1] - c[1]
        return np.stack([x * ca - y * sa + TL / 2, x * sa + y * ca + TW / 2], axis=1)
    return norm


def foot_visible(kpts, scores, W, H, idx_ank, idx_heel, idx_toe, edge=10, conf=0.3):
    pts = [idx_ank, idx_heel, idx_toe]
    ok = True
    for i in pts:
        if scores[i] < conf:
            ok = False
            break
        x, y = kpts[i]
        if x < edge or x > W - edge or y < edge or y > H - edge:
            ok = False
            break
    return ok


def main():
    pnp2 = {r["session"]: r for r in json.load(open(os.path.join(OUT, "pnp2.json"), encoding="utf-8"))}
    rows = []
    print("%-28s %6s %7s | %-18s | %s" % ("场次", "帧", "双脚可见%", "k(脚踩地)/身高", "球台尺 k/身高（d=0.2 / 0.5 / 0.8）"))
    for sk, p in pnp2.items():
        vid = p["video"]
        R = np.array(p["R"]); t = np.array(p["t"])
        kp = np.load(os.path.join(D, "clips", "%d_kp.npz" % vid))
        kpts, scores, = kp["kpts"], kp["scores"]
        W, H = p["size"]
        d3 = np.load(os.path.join(D, "clips", "%d_3d.npz" % vid))
        J = d3["joints3d"].astype(np.float64)
        okf = np.isfinite(J[:, 0, 0])
        n = min(len(kpts), len(J))

        both = np.zeros(n, bool)
        for i in range(n):
            if not okf[i]:
                continue
            both[i] = (foot_visible(kpts[i], scores[i], W, H, H_L_ANK, H_L_HEEL, H_L_TOE) and
                       foot_visible(kpts[i], scores[i], W, H, H_R_ANK, H_R_HEEL, H_R_TOE))
        ratio = float(both.sum()) / max(int(okf.sum()), 1)

        norm = make_normalizer(p)
        C = -R.T @ t
        Cx = norm(C[None, :2])[0][0]

        # 当前重建（未乘 k）里髋的 x、躯干长度
        J0 = J[okf]
        X0 = ((J0.reshape(-1, 3) - t) @ R).reshape(J0.shape)
        xy = norm(X0[:, :, :2].reshape(-1, 2)).reshape(X0.shape[0], X0.shape[1], 2)
        X0n = np.concatenate([xy, X0[:, :, 2:]], axis=2)
        hip_x = X0n[:, B_MIDHIP, 0]
        left_end = np.median(hip_x) < TL / 2.0

        torso = np.linalg.norm(X0n[:, B_NOSE] - X0n[:, B_MIDHIP], axis=1)
        nose_ank = np.linalg.norm(X0n[:, B_NOSE] - 0.5 * (X0n[:, B_R_ANK] + X0n[:, B_L_ANK]), axis=1)

        # 脚踩地给出的 k（只用双脚可见帧）
        kfoot = None
        if both[okf].sum() >= 10:
            idx = np.where(both[okf])[0]
            feet = (np.stack([X0n[idx, B_R_ANK, 2], X0n[idx, B_L_ANK, 2]], 1) - ANKLE_H).min(1)
            # 线性：脚底 z 对 k 是线性的，用当前比例估
            Jk = J0[idx] * 1.1
            Xk = ((Jk.reshape(-1, 3) - t) @ R).reshape(Jk.shape)
            xyk = norm(Xk[:, :, :2].reshape(-1, 2)).reshape(Xk.shape[0], Xk.shape[1], 2)
            Xkn = np.concatenate([xyk, Xk[:, :, 2:]], axis=2)
            feet2 = (np.stack([Xkn[:, B_R_ANK, 2], Xkn[:, B_L_ANK, 2]], 1) - ANKLE_H).min(1)
            m1, m2 = np.median(feet), np.median(feet2)
            if abs(m2 - m1) > 1e-9:
                kf = 1.0 + (FLOOR - m1) * 0.1 / (m2 - m1)
                kfoot = float(kf)
        apply_foot = (kfoot is not None) and (ratio >= 0.30)

        h_foot_note = "不适用（双脚可见 %.0f%%）" % (100 * ratio) if not apply_foot else \
            "k=%.3f 身高=%.2f" % (kfoot, float(np.median(nose_ank)) * kfoot)

        cells = []
        for d in (0.2, 0.5, 0.8):
            target_x = -d if left_end else TL + d
            kk = (target_x - Cx) / (hip_x - Cx)
            kk = float(np.median(kk))
            if np.median(both[okf]) > 0.3:
                hh = float(np.median(nose_ank)) * kk
                hh_src = "鼻-踝"
            else:
                hh = float(np.median(torso)) * kk * 1.9
                hh_src = "鼻-髋×1.9估"
            cells.append(dict(d=d, k=round(kk, 3), height=round(hh, 2), height_src=hh_src))

        rows.append(dict(session=sk, video=vid, frames=int(okf.sum()),
                         feet_visible_ratio=round(ratio, 3),
                         feet_visible_frames=int(both.sum()),
                         side="左端" if left_end else "右端",
                         cam_x=round(float(Cx), 2),
                         hip_x_median=round(float(np.median(hip_x)), 2),
                         k_foot=None if kfoot is None else round(kfoot, 3),
                         foot_method_applicable=bool(apply_foot),
                         torso_len=round(float(np.median(torso)), 3),
                         nose_ankle_len=round(float(np.median(nose_ank)), 3),
                         table_ruler=cells))
        print("%-28s %6d %6.0f%% | %-18s | %s" % (
            sk, okf.sum(), 100 * ratio, h_foot_note,
            "  ".join("%.3f/%.2f" % (c["k"], c["height"]) for c in cells)))

    json.dump(rows, open(os.path.join(OUT, "scale_table_ruler.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n=== 两种办法对比（只有脚踩地适用的场次才算差）===")
    for r in rows:
        if not r["foot_method_applicable"]:
            print("%-28s 脚踩地不适用（双脚可见 %.0f%%）" % (r["session"], 100 * r["feet_visible_ratio"]))
            continue
        for c in r["table_ruler"]:
            diff = 100 * (c["k"] - r["k_foot"]) / r["k_foot"]
            print("%-28s d=%.1f  球台尺 k=%.3f  脚踩地 k=%.3f  差 %+.0f%%" % (
                r["session"], c["d"], c["k"], r["k_foot"], diff))
    print("\n写出", os.path.join(OUT, "scale_table_ruler.json"))


if __name__ == "__main__":
    main()
