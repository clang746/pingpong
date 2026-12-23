#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · 第 4 步：3D 人的代理指标（没有 3D 真值，只能算可量化的一致性）。

为什么是「代理」而不是「精度」
------------------------------
我们手上没有这 18 个片段的 3D 真值（动捕/多机位都没有），所以不能报 MPJPE。
能诚实报的是「自洽性」：3D 投回 2D 是否贴合输入的 2D 骨架、骨长是否稳定、
深度是否乱跳、脚是否在地上。这些指标不能证明「准」，但能抓出「明显不对劲」，
并给 M0–M3 各方案提供同一把尺子做横向比较。

指标口径
--------
1. reproj_px   3D 关节按 K 投影回图像，与输入 kp2d 的像素误差（越小越好）
               先自动判朝向（X/Z 或 Y 取反），四选一取最小，避免把坐标约定差异
               错记成模型误差。
2. iou         投影关节外接框与输入人框的 IoU（判断 3D 人是否站在该站的位置）
3. bone_cv     相邻帧骨长的变异系数（抖动；越小越稳）
4. depth_std   相机系深度的标准差（米）。球台两侧站位固定，深度不该乱跳
5. jerk        关节加速度的 95 分位（米/帧²，越小越顺；过低说明被过度平滑）
6. ground_dev  着地帧脚踝高度的离散度（米），用 M3 的地面判据

用法
----
  python hum32_metrics.py --npz a.npz [b.npz ...] [--csv out.csv]
  python hum32_metrics.py --self-test
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "hum32_coords", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hum32_coords.py"))
_C = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_C)
cam_to_table = _C.cam_to_table

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip",
          "l_knee", "r_knee", "l_ankle", "r_ankle"]

# COCO17 骨架（父 -> 子），用于骨长
BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def project(joints, K, flip=("x", "y")):
    """关节 (L,17,3) 用 K 投影到像素，返回 (L,17,2) 与有效性掩码。"""
    P = joints.copy()
    if "x" in flip:
        P[..., 0] = -P[..., 0]
    if "y" in flip:
        P[..., 1] = -P[..., 1]
    z = P[..., 2]
    ok = z > 1e-3
    zz = np.where(ok, z, 1e-3)
    u = K[0, 0] * P[..., 0] / zz + K[0, 2]
    v = K[1, 1] * P[..., 1] / zz + K[1, 2]
    return np.stack([u, v], axis=-1), ok


def best_flip(joints, K, kp2d, valid):
    """四种朝向里挑重投影误差最小的那个，并返回误差。"""
    best = (None, np.inf)
    for flip in ((), ("x",), ("y",), ("x", "y")):
        uv, ok = project(joints, K, flip)
        m = ok & valid
        if m.sum() < 10:
            continue
        d = np.linalg.norm(uv[m] - kp2d[m], axis=1)
        e = float(np.median(d))
        if e < best[1]:
            best = (flip, e)
    return best


def bone_cv(joints):
    """相邻帧骨长的变异系数中位数（越小越稳）。"""
    cvs = []
    for a, b in BONES:
        L = np.linalg.norm(joints[:, a] - joints[:, b], axis=1)
        L = L[np.isfinite(L) & (L > 1e-6)]
        if len(L) > 3 and L.mean() > 1e-6:
            cvs.append(float(L.std() / L.mean()))
    return float(np.median(cvs)) if cvs else None


def jerk_p95(joints, fps=30.0):
    """加速度 95 分位（m/s²）。注意：越大越抖，过小说明被过度平滑。"""
    if len(joints) < 4:
        return None
    a = np.diff(joints, n=2, axis=0) * (fps ** 2)
    m = np.linalg.norm(a, axis=2)
    m = m[np.isfinite(m)]
    return float(np.percentile(m, 95)) if m.size else None


def ground_dev(joints, kp2d_conf=None, conf_thr=0.3, stride_thr=0.02):
    """着地帧脚踝高度的离散度（米）。

    判据与 hum32_ground.py 一致：置信度达标的脚踝，帧间位移足够小。

    注意：左右脚各自的高度基准本来就可以不同（站位一前一后、鞋底厚度等），
    所以**先让每只脚减自己的中位数，再合并算离散度**。直接混在一起算会把
    「两脚高度差」误报成「地面不平」——自检里 0.7/0.8 两只脚就是这么暴露的。
    """
    idx = [15, 16]
    ank = joints[:, idx, :]
    if kp2d_conf is not None:
        vis = kp2d_conf[:, idx] > conf_thr
    else:
        vis = np.ones(ank.shape[:2], dtype=bool)
    d = np.linalg.norm(np.diff(ank, axis=0), axis=2)
    still = d < stride_thr
    m = np.zeros(ank.shape[:2], dtype=bool)
    m[1:] = still & vis[1:]
    resid = []
    for c in range(ank.shape[1]):
        vals = ank[:, c, 1][m[:, c]]
        vals = vals[np.isfinite(vals)]
        if vals.size >= 3:
            resid.append(vals - np.median(vals))
    if not resid:
        return None, 0
    allr = np.concatenate(resid)
    return float(np.std(allr)), int(allr.size)


def foot_ground_stats(joints_cam, R, t, ground_z=-0.76):
    """球台系下脚踝的离地/穿地统计（任务单第 341 行）。

    口径：用 COCO17 的脚踝（15/16）近似「脚底」——我们没有单独的脚底点，
    踝点比鞋底高约 5–8 cm，所以这里报的是「踝高」，不是鞋底高，比较时要注意。
    ground_z=-0.76 是任务-027 定的地面（球台面 z=0）。
    """
    jt = cam_to_table(joints_cam, R, t)
    z = jt[:, [15, 16], 2]
    z = z[np.isfinite(z)]
    if z.size == 0:
        return None
    return {
        "ankle_z_median_cm": round(float(np.median(z)) * 100, 2),
        "ankle_below_ground_ratio": round(float((z < ground_z - 0.02).mean()), 4),
        "ankle_min_cm": round(float(z.min()) * 100, 2),
    }


def compute(npz_path, pnp=None):
    d = np.load(npz_path, allow_pickle=True)
    j = np.asarray(d["joints_cam"], dtype=np.float64)
    st = {}
    if "settings" in d:
        try:
            st = json.loads(str(d["settings"]))
        except Exception:
            st = {}
    focal = float(st.get("focal", 1500.0))
    W = float(st.get("width", 1920))
    H = float(st.get("height", 1080))
    K = np.array([[focal, 0, W / 2.0], [0, focal, H / 2.0], [0, 0, 1.0]])

    out = {"file": os.path.basename(npz_path), "frames": int(j.shape[0]),
           "focal": focal, "w": W, "h": H,
           "track_id": int(d["track_id"]) if "track_id" in d else None,
           "video_id": st.get("video_id"), "start": st.get("start"),
           "end": st.get("end"), "predict_s": st.get("predict_s")}

    if "kp2d" in d:
        kp = np.asarray(d["kp2d"], dtype=np.float64)
        xy, cf = kp[..., :2], kp[..., 2]
        valid = cf > 0.3
        flip, e = best_flip(j, K, xy, valid)
        out["flip"] = "".join(flip) if flip else "none"
        out["reproj_px_median"] = round(e, 2) if np.isfinite(e) else None
        uv, ok = project(j, K, flip or ())
        m = ok & valid
        if m.sum():
            dd = np.linalg.norm(uv[m] - xy[m], axis=1)
            out["reproj_px_mean"] = round(float(dd.mean()), 2)
            out["reproj_px_p90"] = round(float(np.percentile(dd, 90)), 2)
        # IoU：投影关节框 vs 输入人框
        if "bbx_xyxy" in d:
            bb = np.asarray(d["bbx_xyxy"], dtype=np.float64)
            ious = []
            for i in range(min(len(bb), len(uv))):
                mm = ok[i]
                if mm.sum() < 3:
                    continue
                p = uv[i][mm]
                x1, y1 = p.min(0)
                x2, y2 = p.max(0)
                ix1, iy1 = max(x1, bb[i, 0]), max(y1, bb[i, 1])
                ix2, iy2 = min(x2, bb[i, 2]), min(y2, bb[i, 3])
                iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                inter = iw * ih
                a1 = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                a2 = max(0.0, bb[i, 2] - bb[i, 0]) * max(0.0, bb[i, 3] - bb[i, 1])
                if a1 + a2 - inter > 1e-6:
                    ious.append(inter / (a1 + a2 - inter))
            if ious:
                out["iou_median"] = round(float(np.median(ious)), 3)

    bh = body_height(j)
    out["height_m"] = round(bh, 3) if bh is not None else None
    # 任务单第 338 行要求折算到 1920 宽再横向比：不同片段画幅有 1280 也有 1920，
    # 原始像素数不可比。这里只做等比缩放，不改口径。
    if out.get("reproj_px_median") is not None and W > 0:
        out["reproj_1920_median"] = round(out["reproj_px_median"] * 1920.0 / W, 2)
    if out.get("reproj_px_mean") is not None and W > 0:
        out["reproj_1920_mean"] = round(out["reproj_px_mean"] * 1920.0 / W, 2)

    out["bone_cv"] = (round(bone_cv(j), 4) if bone_cv(j) is not None else None)
    out["jerk_p95"] = (round(jerk_p95(j), 2) if jerk_p95(j) is not None else None)
    dep = np.linalg.norm(j[:, 11:13, :].mean(1)[:, [0, 1, 2]], axis=1)
    out["depth_mean_m"] = round(float(np.mean(dep)), 3)
    out["depth_std_m"] = round(float(np.std(dep)), 3)
    # 有球台标定就把脚踝放到球台系看离地/穿地（任务单第 341 行）
    if pnp:
        p = pnp.get(st.get("session_key", ""))
        if p is not None:
            try:
                fg = foot_ground_stats(j, p["R"], p["t"])
                if fg:
                    out.update(fg)
            except Exception as e:
                out["ground_stats_error"] = str(e)[:80]

    conf = np.asarray(d["kp2d"], dtype=np.float64)[..., 2] if "kp2d" in d else None
    gd, ng = ground_dev(j, conf)
    out["ground_dev_m"] = round(gd, 4) if gd is not None else None
    out["ground_frames"] = ng
    return out


def body_height(joints):
    """鼻尖到脚踝中点的 3D 距离 + 鼻尖到头顶的经验补偿（米）。

    这是唯一一个**独立于相机内参**的物理先验：成人身高基本在 1.5-1.9 m。
    焦距给错时，重投影误差几乎不变（模型会把 3D 人推远/拉近去拟合 2D），
    但身高会跟着比例一起错——焦距错 40%，身高就从 1.7 变成 1.0 或 2.4。
    所以它是指标里专门用来抓"绝对尺度"的那一把尺子。
    """
    head = joints[:, 0, :]
    ankle = joints[:, [15, 16], :].mean(1)
    d = np.linalg.norm(head - ankle, axis=1)
    d = d[np.isfinite(d)]
    if not d.size:
        return None
    return float(np.median(d)) + 0.10


def self_test():
    ok = True
    L = 60
    rng = np.random.default_rng(32)
    # 造一个站在 z=4m、身高 1.7m 的人：y 向下，头在上（y 小）、脚在下（y 大）
    base = np.zeros((17, 3))
    base[:, 0] = 0.15                                # x 非零，否则翻转 x 与否无法区分
    base[:, 1] = np.linspace(-0.8, 0.8, 17)
    base[:, 2] = 4.0
    j = np.tile(base, (L, 1, 1))                     # 完全静止（真刚体）
    j_rigid = j + rng.normal(0, 0.05, (L, 1, 3))     # 整体平移，骨长不该变
    f, W, H = 1500.0, 1920, 1080
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])

    # 1) 用「x,y 都翻转」投出 kp2d，best_flip 应能认回来，误差近 0
    uv, _ = project(j, K, ("x", "y"))
    flip, e = best_flip(j, K, uv, np.ones((L, 17), bool))
    print("  1) 朝向判定 = %s，中位误差 = %.6f px" % ("".join(flip), e))
    ok &= ("".join(flip) == "xy" and e < 1e-6)

    # 2) 刚体平移后骨长完全不变 -> bone_cv≈0（这才是「不抖」的定义）
    print("  2) 刚体平移后骨长变异系数 = %.8f（应≈0）" % bone_cv(j_rigid))
    ok &= bone_cv(j_rigid) < 1e-9

    # 3) 静止 jerk=0；单点抖动 jerk 明显变大
    j_shake = j.copy()
    j_shake[:, 9, 0] += rng.normal(0, 0.02, L)
    print("  3) 静止 jerk=%.3f，抖动 jerk=%.1f" % (jerk_p95(j), jerk_p95(j_shake)))
    ok &= (jerk_p95(j) < 1e-6 and jerk_p95(j_shake) > 1.0)

    # 4) 脚不动时应判成着地且离散度≈0
    gd, ng = ground_dev(j)
    print("  4) 静止时着地帧 %d，脚高离散 %.6f m" % (ng, gd))
    ok &= (ng > 0 and gd is not None and gd < 1e-9)

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="*", help="npz 文件；也可以给目录")
    ap.add_argument("--csv", default="")
    ap.add_argument("--pnp", default=r"E://pingpong_data//_wb_011//session_pnp.json",
                    help="球台标定表；给了才算脚离地/穿地")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    files = []
    for a in args.npz:
        if os.path.isdir(a):
            files += sorted(glob.glob(os.path.join(a, "**", "*.npz"), recursive=True))
        elif os.path.exists(a):
            files.append(a)
    files = [f for f in files if "results" not in os.path.basename(f).lower()]
    if not files:
        print("没给到 npz")
        return 1

    pnp = {}
    if args.pnp and os.path.exists(args.pnp):
        try:
            pnp = json.load(open(args.pnp, encoding="utf-8"))
        except Exception:
            pnp = {}
    print("球台标定 session 数：%d" % len(pnp))

    rows = []
    for f in files:
        try:
            r = compute(f, pnp)
            rows.append(r)
        except Exception as e:
            print("跳过 %s：%s" % (f, e))

    cols = ["file", "video_id", "start", "end", "track_id", "frames", "flip",
            "focal", "focal_source", "reproj_px_median", "reproj_px_mean",
            "reproj_px_p90", "reproj_1920_median", "iou_median", "height_m",
            "bone_cv", "jerk_p95", "depth_mean_m", "depth_std_m",
            "ground_dev_m", "ground_frames", "ankle_z_median_cm",
            "ankle_below_ground_ratio", "ankle_min_cm", "predict_s"]
    head = "%-30s %3s %5s %5s %3s %4s %4s %6s %7s %6s %6s %6s %7s %8s %7s %7s" % (
        "file", "vid", "s0", "s1", "trk", "n", "flip", "focal", "reproj", "iou",
        "height", "bonecv", "jerk", "depth_m", "dstd", "gnd")
    print(head)
    print("-" * len(head))
    for r in rows:
        print("%-30s %3s %5s %5s %3s %4d %4s %6.0f %7s %6s %6s %6s %7s %8s %7s %7s" % (
            r["file"][:30], r.get("video_id"), r.get("start"), r.get("end"),
            r.get("track_id"), r["frames"], r.get("flip"), r.get("focal") or 0,
            r.get("reproj_px_median"), r.get("iou_median"), r.get("height_m"),
            r.get("bone_cv"), r.get("jerk_p95"), r.get("depth_mean_m"),
            r.get("depth_std_m"), r.get("ground_dev_m")))

    if rows:
        med = lambda k: (np.median([r[k] for r in rows if r.get(k) is not None])
                         if any(r.get(k) is not None for r in rows) else None)
        print("\n汇总（中位数）：重投影 %.1f px，IoU %.3f，身高 %.2f m，骨长CV %.4f，"
              "jerk %.1f，深度 %.2f±%.2f m" % (
                  med("reproj_px_median") or -1, med("iou_median") or -1,
                  med("height_m") or -1, med("bone_cv") or -1,
                  med("jerk_p95") or -1, med("depth_mean_m") or -1,
                  med("depth_std_m") or -1))

    if args.csv:
        import csv as _csv
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = _csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in cols})
        print("写出 %s" % args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
