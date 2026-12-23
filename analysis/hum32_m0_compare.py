#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · M0（4D-Humans 每帧单算）与 M2/M3 的同片段对照。

为什么值得单独写一个
--------------------
任务单把 M0 定为「现在的方案」，若不跑它，「M2 到底好在哪」就只是一句话。
但两者关节编号不同，不能直接减：
  - **M0 / 4D-Humans 输出 44 点，前 25 个是 OpenPose BODY_25**
    （0 鼻 1 颈 2 右肩 3 右肘 4 右腕 5 左肩 6 左肘 7 左腕 8 髋中
     9 右髋 10 右膝 11 右踝 12 左髋 13 左膝 14 左踝 15 右眼 16 左眼
     17 右耳 18 左耳 19 左大脚趾 20 左小脚趾 21 左脚跟 22 右大脚趾
     23 右小脚趾 24 右脚跟）—— 定义抄自 `analysis/check3d_sessions.py`
  - **M2/M3 输出 17 点 COCO17**
所以这里显式做一次映射，并且把「映射不到的点」列出来，不假装 17 点都能对上。

坐标系：M0 的 `joints3d` 已经过 `cam_crop_to_full` 换回原图相机坐标，
实测 Y 向下（鼻 y=-0.16、脚跟 y=+1.16），与 GVHMR 的相机系一致，**不需要翻轴**。

用法
----
  python hum32_m0_compare.py --m0 m0_v71_0_89.npz --m2 v1_hum32_v71_0_89.npz
  python hum32_m0_compare.py --self-test
"""

import argparse
import json
import os
import sys

import numpy as np

# COCO17 顺序，每项对应 BODY_25 的下标
BODY25_TO_COCO17 = [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def body25_to_coco17(j44):
    """(N,44,3) -> (N,17,3)。只取映射得上的点，其余丢弃（不插值、不猜）。"""
    j = np.asarray(j44, dtype=np.float64)
    return j[:, BODY25_TO_COCO17, :]


def project(j, focal, w, h):
    """相机系 -> 像素，z<=0 置 nan。"""
    z = j[..., 2]
    ok = z > 1e-6
    zz = np.where(ok, z, np.nan)
    u = focal * j[..., 0] / zz + w / 2.0
    v = focal * j[..., 1] / zz + h / 2.0
    return np.stack([u, v], axis=-1)


def height_m(j):
    """鼻到踝中点的 3D 距离 + 10 cm 补偿（与 hum32_metrics 同口径）。"""
    d = np.linalg.norm(j[:, 0] - j[:, [15, 16]].mean(1), axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) + 0.10 if d.size else None


def bone_cv(j):
    cvs = []
    for a, b in BONES:
        L = np.linalg.norm(j[:, a] - j[:, b], axis=1)
        L = L[np.isfinite(L) & (L > 1e-6)]
        if len(L) > 3 and L.mean() > 1e-6:
            cvs.append(float(L.std() / L.mean()))
    return float(np.median(cvs)) if cvs else None


def jerk_p95(j, fps=30.0):
    if len(j) < 4:
        return None
    a = np.diff(j, n=2, axis=0) * (fps ** 2)
    m = np.linalg.norm(a, axis=2)
    m = m[np.isfinite(m)]
    return float(np.percentile(m, 95)) if m.size else None


def load_m2(path):
    d = np.load(path, allow_pickle=True)
    st = {}
    if "settings" in d:
        try:
            st = json.loads(str(d["settings"]))
        except Exception:
            pass
    j = np.asarray(d["joints_cam"], dtype=np.float64)
    return j, st, (np.asarray(d["kp2d"], dtype=np.float64) if "kp2d" in d else None)


def compare(m0_path, m2_path, verbose=True):
    d0 = np.load(m0_path, allow_pickle=True)
    j0 = body25_to_coco17(d0["joints3d"])
    focal0 = float(d0["focal"]) if "focal" in d0 else None

    j2, st2, kp2 = load_m2(m2_path)
    w = float(st2.get("width", 1280))
    h = float(st2.get("height", 720))
    focal2 = float(st2.get("focal", focal0 or 1500.0))

    n = min(len(j0), len(j2))
    j0, j2 = j0[:n], j2[:n]

    # 逐关节 3D 距离（同一帧、同一关节）
    dist = np.linalg.norm(j0 - j2, axis=2)
    dist_f = dist[np.isfinite(dist)]

    # 重投影：各自用自己的 K 投回 2D，再与输入 kp2d 比
    out = {
        "frames": int(n),
        "focal_m0": focal0, "focal_m2": focal2, "width": w, "height": h,
        "joint_dist_m_median": round(float(np.median(dist_f)), 4) if dist_f.size else None,
        "joint_dist_m_mean": round(float(dist_f.mean()), 4) if dist_f.size else None,
        "joint_dist_m_p90": round(float(np.percentile(dist_f, 90)), 4) if dist_f.size else None,
        "height_m0": round(height_m(j0), 3) if height_m(j0) else None,
        "height_m2": round(height_m(j2), 3) if height_m(j2) else None,
        "bone_cv_m0": round(bone_cv(j0), 4) if bone_cv(j0) else None,
        "bone_cv_m2": round(bone_cv(j2), 4) if bone_cv(j2) else None,
        "jerk_m0": round(jerk_p95(j0), 2) if jerk_p95(j0) else None,
        "jerk_m2": round(jerk_p95(j2), 2) if jerk_p95(j2) else None,
    }

    if kp2 is not None:
        for tag, j, f in (("m0", j0, focal0), ("m2", j2, focal2)):
            if not f:
                continue
            uv = project(j, f, w, h)
            xy, cf = kp2[:n, :, :2], kp2[:n, :, 2]
            m = (cf > 0.3) & np.isfinite(uv[..., 0])
            if m.sum():
                dd = np.linalg.norm(uv[m] - xy[m], axis=1)
                out["reproj_%s_median" % tag] = round(float(np.median(dd)), 2)
                out["reproj_%s_1920" % tag] = round(float(np.median(dd)) * 1920.0 / w, 2)

    # 逐关节谁离输入 2D 更近（用同一个 K 才公平，这里用 m2 的 K 对两者都算一遍）
    if kp2 is not None:
        uv0 = project(j0, focal2, w, h)
        uv2 = project(j2, focal2, w, h)
        xy, cf = kp2[:n, :, :2], kp2[:n, :, 2]
        per = {}
        for k, name in enumerate(COCO17):
            m = (cf[:, k] > 0.3) & np.isfinite(uv0[:, k, 0]) & np.isfinite(uv2[:, k, 0])
            if m.sum() < 5:
                continue
            d0k = float(np.median(np.linalg.norm(uv0[m, k] - xy[m, k], axis=1)))
            d2k = float(np.median(np.linalg.norm(uv2[m, k] - xy[m, k], axis=1)))
            per[name] = {"m0": round(d0k, 2), "m2": round(d2k, 2),
                         "win": "m0" if d0k < d2k else "m2"}
        out["per_joint"] = per
        wins = sum(1 for v in per.values() if v["win"] == "m2")
        out["joints_m2_better"] = "%d/%d" % (wins, len(per))

    if verbose:
        print("帧数 %d，画幅 %dx%d" % (n, w, h))
        print("焦距：M0 %.1f，M2 %.1f" % (focal0 or -1, focal2))
        print("同帧同关节 3D 距离：中位 %.3f m，均值 %.3f m，p90 %.3f m" %
              (out["joint_dist_m_median"], out["joint_dist_m_mean"], out["joint_dist_m_p90"]))
        print("身高：M0 %.3f m，M2 %.3f m" % (out["height_m0"], out["height_m2"]))
        print("骨长 CV：M0 %.4f，M2 %.4f（越小越稳）" % (out["bone_cv_m0"], out["bone_cv_m2"]))
        print("jerk p95：M0 %.1f，M2 %.1f（越小越顺）" % (out["jerk_m0"], out["jerk_m2"]))
        if "reproj_m0_median" in out:
            print("重投影中位：M0 %.2f px（折 1920：%.2f），M2 %.2f px（折 1920：%.2f）" %
                  (out["reproj_m0_median"], out["reproj_m0_1920"],
                   out["reproj_m2_median"], out["reproj_m2_1920"]))
        if out.get("per_joint"):
            print("\n逐关节谁更贴近输入 2D（用同一 K 算）：M2 更好的关节 %s"
                  % out["joints_m2_better"])
            print("  %-12s %8s %8s  %s" % ("关节", "M0", "M2", "胜"))
            for k, v in out["per_joint"].items():
                print("  %-12s %8.2f %8.2f  %s" % (k, v["m0"], v["m2"], v["win"]))
    return out


def self_test():
    ok = True
    # 1) 映射长度与范围
    print("  1) 映射项数 %d（应 17），BODY25 下标最大 %d（应 <=24）"
          % (len(BODY25_TO_COCO17), max(BODY25_TO_COCO17)))
    ok &= len(BODY25_TO_COCO17) == 17 and max(BODY25_TO_COCO17) <= 24

    # 2) 左右不串：COCO 的左肩(5) 必须来自 BODY25 的左肩(5)，右肩(6) 来自 2
    print("  2) 左肩<-BODY25[%d]，右肩<-BODY25[%d]（应 5 / 2）"
          % (BODY25_TO_COCO17[5], BODY25_TO_COCO17[6]))
    ok &= BODY25_TO_COCO17[5] == 5 and BODY25_TO_COCO17[6] == 2

    # 3) 构造已知数据：第 k 个 COCO 关节值 = k，验证映射搬对了位置
    j44 = np.zeros((2, 44, 3))
    for coco, b25 in enumerate(BODY25_TO_COCO17):
        j44[:, b25, :] = coco
    j17 = body25_to_coco17(j44)
    good = np.allclose(j17[0, :, 0], np.arange(17))
    print("  3) 映射搬位正确 = %s" % good)
    ok &= good

    # 4) 投影：z<=0 必须 nan。注意返回的是 (u,v) 两通道，17 个点 = 34 个 nan
    j = np.zeros((1, 17, 3)); j[0, :, 2] = -1.0
    n_nan = int(np.isnan(project(j, 1000, 1280, 720)).sum())
    print("  4) 相机后方 nan 数 = %d（应 34 = 17 点 x 2 通道）" % n_nan)
    ok &= n_nan == 34

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m0", default="")
    ap.add_argument("--m2", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not (args.m0 and args.m2):
        ap.error("需要 --m0 与 --m2")
    r = compare(args.m0, args.m2)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print("写出 %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
