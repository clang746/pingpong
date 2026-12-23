#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步（B 档）之一：逐脚着地判定、场地坐标系、『人有没有摆正』读数。

为什么要单独判「着地」：
  032 的 M3 用**两只脚踝的中位数**当参照，所以一只脚贴地、一只脚飘时（v21 左脚高约 10 cm、
  右脚约 1 cm），只能把整个人一起挪，修不掉。B 档要**逐脚**判：每只脚各自判自己什么时候着地。

关键设计（都写进 hum40_cfg.json，看结果前已冻结）：
  - 判着地用「**这只脚自己**全段最低 5% 分位」当参考，不用全局地面。
    因为 v21 左脚整段都偏高，用全局地面会判它『永远不着地』，那就没法修。
  - 有球台标定时再加一条绝对门槛（离地面 -0.76 在 10 cm 内也算着地）。
  - 无标定场次：用该场次自己的着地脚拟合平面求『上』方向，地面取着地脚高度的 5% 分位，
    结果里标『估计』——这一档水平方向可信、绝对高度不可信（焦距本身是 estimate）。

口径与 027/031/032/033/038 一致：球台系 z 向上、台面 z=0、地面 z=-0.76。
自检：python analysis/hum40_contact.py --self-test
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "hum40_cfg.json")

# COCO17
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 11, 12, 13, 14, 15, 16
ANKLES = (L_AN, R_AN)


def load_cfg(path=CFG_PATH):
    # 任务-051：帧率实验需要"按 fps 换算的参数副本"（_wb_051），不动生产 cfg。
    # 设 HUM40_CFG 环境变量即可整体替换，缺省行为不变。
    path = os.environ.get("HUM40_CFG", path)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def make_K(focal, width, height):
    K = np.eye(3, dtype=np.float64)
    K[0, 0] = K[1, 1] = float(focal)
    K[0, 2], K[1, 2] = width / 2.0, height / 2.0
    return K


def cam_to_world(Xc, R, t):
    """X_world = (X_cam - t) @ R ；z 向上。"""
    X = np.asarray(Xc, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(1, 1, 3)
    return (X - t) @ R


def world_to_cam(Xw, R, t):
    """X_cam = X_world @ R.T + t 。"""
    X = np.asarray(Xw, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(1, 1, 3)
    return X @ R.T + t


def fit_plane_frame(points):
    """从一堆点拟合平面，返回 (R, t, info)。z 轴 = 平面法线（朝上）。

    用法：无球台标定的场次，用『该场次所有着地帧的脚踝』拟合地面。
    朝上方向用相机 −y 做初判（cv 约定 y 向下），避免法线符号翻转。
    """
    P = np.asarray(points, dtype=np.float64)
    P = P[np.isfinite(P).all(1)]
    if len(P) < 30:
        raise ValueError("点太少，无法拟合平面：%d" % len(P))
    c = P.mean(0)
    # 迭代一次：先全量拟合，再剔掉离平面 >5 cm 的点重拟合
    n = _plane_normal(P - c)
    for _ in range(2):
        d = np.abs((P - c) @ n)
        keep = d < 0.05
        if keep.sum() < 30:
            break
        c = P[keep].mean(0)
        n = _plane_normal(P[keep] - c)
    if n @ np.array([0.0, -1.0, 0.0]) < 0:
        n = -n
    up_guess = np.array([0.0, -1.0, 0.0])
    e1 = np.cross(up_guess, n)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(np.array([1.0, 0.0, 0.0]), n)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    R = np.stack([e1, e2, n], axis=1)
    d = np.abs((P - c) @ n)
    info = {
        "source": "plane_fit",
        "points": int(len(P)),
        "residual_cm_p50": round(float(np.median(d) * 100), 2),
        "residual_cm_p90": round(float(np.percentile(d, 90) * 100), 2),
        # 拟合出来的『上』与相机 −y 的夹角：越大说明相机越歪，水平方向越不可信
        "tilt_vs_cam_up_deg": round(float(np.degrees(np.arccos(
            np.clip(n @ np.array([0.0, -1.0, 0.0]), -1, 1)))), 2),
    }
    return R, c, info


def _plane_normal(Q):
    """Q 已去质心；最小奇异值方向即法线。"""
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    n = vt[-1]
    return n / np.linalg.norm(n)


def _speed(P, fps):
    """(N,J,3) -> (N,J,3) 中心差分速度（m/s）。"""
    P = np.asarray(P, dtype=np.float64)
    v = np.zeros_like(P)
    if len(P) < 2:
        return v
    v[1:-1] = (P[2:] - P[:-2]) * 0.5 * fps
    v[0] = (P[1] - P[0]) * fps
    v[-1] = (P[-1] - P[-2]) * fps
    return v


def detect_contact(Xw, fps, ground_z, cfg, conf=None):
    """逐脚判着地。返回 dict。

    判据（两条都满足）：
      1. 该脚踝速度 < speed_max_mps
      2. 该脚高度相对【这只脚自己】全段最低 5% 分位 < rel_height_max_m
         （有标定时另加：离地面 abs_height_max_m 以内也算着地）
    再把连续着地帧切成段，短于 min_seg_frames 的丢掉。
    """
    c = cfg["contact"]
    N = Xw.shape[0]
    z = Xw[:, ANKLES, 2]                      # (N,2)
    sp = np.linalg.norm(_speed(Xw[:, ANKLES, :], fps), axis=2)   # (N,2)

    mask = np.zeros((N, 2), dtype=bool)
    refs = []
    for k in range(2):
        ref = float(np.percentile(z[:, k], c["per_foot_low_percentile"]))
        refs.append(ref)
        ok = (sp[:, k] < c["speed_max_mps"]) & (z[:, k] - ref < c["rel_height_max_m"])
        if ground_z is not None:
            ok |= (sp[:, k] < c["speed_max_mps"]) & (np.abs(z[:, k] - ground_z)
                                                     < c["abs_height_max_m"])
        if conf is not None:
            ok &= conf[:, ANKLES[k]] > 0.2
        mask[:, k] = ok

    segs = []
    for k in range(2):
        for a, b in _runs(mask[:, k]):
            if b - a + 1 >= c["min_seg_frames"]:
                segs.append({"foot": int(k), "start": int(a), "end": int(b),
                             "frames": int(b - a + 1)})
    keep = np.zeros((N, 2), dtype=bool)
    for s in segs:
        keep[s["start"]:s["end"] + 1, s["foot"]] = True

    # 每段的水平参考位置（段内中位），用于『不许滑』
    for s in segs:
        seg = Xw[s["start"]:s["end"] + 1, ANKLES[s["foot"]], :]
        s["ref_xy"] = [float(np.median(seg[:, 0])), float(np.median(seg[:, 1]))]

    return {"mask": keep, "raw_mask": mask, "segments": segs,
            "per_foot_ref_z": refs, "speed": sp, "z": z,
            "stance_ratio": [round(float(keep[:, 0].mean()), 3),
                             round(float(keep[:, 1].mean()), 3)]}


def _runs(m):
    out, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def lean_metrics(Xw):
    """『人有没有摆正』：躯干前后倾 / 左右倾 / 两踝高度差 / 站距。

    前后、左右是按**人自己的朝向**分解的（不是按球台轴，因为文档没定义台面 x/y 谁是台长）：
      髋轴 = 右髋 − 左髋（水平投影，指向人的右手侧）
      朝向 = 髋轴 × 上，再用『鼻子在髋前方』定符号
      前后倾 = 躯干（髋中→肩中）在朝向上的分量 / 竖直分量
      左右倾 = 在髋轴向上的分量 / 竖直分量
    正号：前后倾 > 0 = 向前倾；左右倾 > 0 = 向右手侧倾。
    """
    out = {}
    up = np.array([0.0, 0.0, 1.0])
    hip = 0.5 * (Xw[:, L_HIP, :] + Xw[:, R_HIP, :])
    sh = 0.5 * (Xw[:, L_SH, :] + Xw[:, R_SH, :])
    v = sh - hip
    vz = v[:, 2]
    vh = v.copy()
    vh[:, 2] = 0.0

    hip_axis = Xw[:, R_HIP, :] - Xw[:, L_HIP, :]
    hip_axis[:, 2] = 0.0
    hn = np.linalg.norm(hip_axis, axis=1, keepdims=True)
    hip_axis = np.where(hn > 1e-9, hip_axis / np.maximum(hn, 1e-9), 0.0)

    facing = np.cross(hip_axis, up)
    fn = np.linalg.norm(facing, axis=1, keepdims=True)
    facing = np.where(fn > 1e-9, facing / np.maximum(fn, 1e-9), 0.0)
    # 用鼻子定朝向正负：鼻子在髋前方
    nose_v = Xw[:, 0, :] - hip
    nose_v[:, 2] = 0.0
    sign = np.sign(np.sum(facing * nose_v, axis=1))
    sign[sign == 0] = 1.0
    facing = facing * sign[:, None]

    with np.errstate(divide="ignore", invalid="ignore"):
        lean_f = np.degrees(np.arctan2(np.sum(vh * facing, axis=1), vz))
        lean_s = np.degrees(np.arctan2(np.sum(vh * hip_axis, axis=1), vz))
        total = np.degrees(np.arccos(np.clip(vz / np.maximum(
            np.linalg.norm(v, axis=1), 1e-9), -1, 1)))

    ank = Xw[:, ANKLES, :]
    diff = (ank[:, 0, 2] - ank[:, 1, 2]) * 100.0        # 左 − 右，cm

    out["lean_forward_deg"] = _med(lean_f)
    out["lean_side_deg"] = _med(lean_s)
    out["lean_total_deg"] = _med(total)
    out["ankle_diff_cm"] = _med(diff)
    out["stance_width_cm"] = _med(np.linalg.norm(ank[:, 0, :2] - ank[:, 1, :2], axis=1) * 100)
    return out


def _med(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return round(float(np.median(x)), 2) if x.size else None


def leg_visibility(kp2d, width, height, cfg):
    """下肢是否真的拍到了。

    为什么需要：2026-11-09 用户指出「只拍到膝盖以上」。核实后，13/17 段的膝在
    画面 94–98% 高度、踝点在 95–104%，踝点的 2D 是模型沿腿方向外推出来的
    （置信度也常只有 0–30%）。这种段上「钉脚」等于钉模型编的位置，必须停手。
    返回 {ratio, ok, knee_v_med, ankle_v_med, ankle_at_edge}。
    """
    v = cfg["visibility"]
    kp = np.asarray(kp2d, dtype=np.float64)
    u, vv, c = kp[..., 0], kp[..., 1], kp[..., 2]
    H = float(height)
    lim = v["edge_frac"] * H
    ok_knee = (vv[:, [L_KN, R_KN]] < lim).all(1) & (c[:, [L_KN, R_KN]] >= v["conf_min"]).all(1)
    ok_ank = (vv[:, [L_AN, R_AN]] < lim).all(1) & (c[:, [L_AN, R_AN]] >= v["conf_min"]).all(1)
    ok = ok_knee & ok_ank
    return {
        "ratio": round(float(ok.mean()), 3),
        "ok": bool(ok.mean() >= v["min_ratio"]),
        "knee_v_med": round(float(np.median(vv[:, [L_KN, R_KN]])) / H, 3),
        "ankle_v_med": round(float(np.median(vv[:, [L_AN, R_AN]])) / H, 3),
        "ankle_at_edge": round(float(((vv[:, [L_AN, R_AN]] > 0.97 * H)).any(1).mean()), 3),
    }


def clip_metrics(Xw, ground_z, contact, fps):
    """单段：着地帧脚高、穿地占比、滑移。用于 B 与 M2 对照。"""
    z = Xw[:, ANKLES, 2]
    out = {}
    per = []
    for k in range(2):
        m = contact["mask"][:, k]
        h = (z[:, k] - ground_z) * 100.0
        if m.sum() >= 3:
            per.append({
                "stance_ratio": round(float(m.mean()), 3),
                "height_p50_cm": round(float(np.median(h[m])), 2),
                "height_p95_cm": round(float(np.percentile(np.abs(h[m]), 95)), 2),
                "below_ratio": round(float((h[m] < -2.0).mean()), 3),
            })
        else:
            per.append({"stance_ratio": round(float(m.mean()), 3),
                        "height_p50_cm": None, "height_p95_cm": None,
                        "below_ratio": None})
    out["feet"] = per

    # 全部帧里两只脚穿地的比例（和 032 的 ankle_below_ground_ratio 同口径，便于和 M2 比）
    h_all = (z - ground_z) * 100.0
    out["below_ground_ratio_all"] = round(float((h_all < -2.0).mean()), 4)
    out["ankle_min_cm"] = round(float(np.min(h_all)), 2)

    # 着地期水平滑移（cm/帧）
    slips = []
    for s in contact["segments"]:
        seg = Xw[s["start"]:s["end"] + 1, ANKLES[s["foot"]], :2]
        if len(seg) >= 3:
            slips.append(float(np.median(np.linalg.norm(np.diff(seg, axis=0), axis=1)) * 100))
    out["slip_cm_per_frame"] = round(float(np.median(slips)), 2) if slips else None
    out["segments"] = len(contact["segments"])
    return out


def session_frame_key(settings):
    return settings.get("session_key") or ("v%s" % settings.get("video_id"))


def build_session_frames(items, pnp, cfg):
    """给每个场次定坐标系。

    items: [(path, settings, joints_cam, conf)]，同一 session_key 归并。
    返回 {session_key: {"R","t","ground_z","source","info"}}
    """
    groups = {}
    for path, st, Xc, conf in items:
        groups.setdefault(session_frame_key(st), []).append((path, st, Xc, conf))

    out = {}
    for key, rows in groups.items():
        if key in pnp:
            p = pnp[key]
            R = np.asarray(p["R"], dtype=np.float64)
            t = np.asarray(p["t"], dtype=np.float64).reshape(3)
            out[key] = {"R": R, "t": t, "ground_z": cfg["ground"]["calib_ground_z"],
                        "source": "pnp",
                        "info": {"focal": p.get("focal"), "err_px": p.get("err_px")}}
            continue

        # 无标定：用该场次全部脚踝（置信度达标的）拟合平面
        pts, zs = [], []
        for path, st, Xc, conf in rows:
            m = conf[:, ANKLES] > 0.3
            for k in range(2):
                pts.append(Xc[m[:, k]][:, ANKLES[k], :])
        pts = np.concatenate(pts, axis=0) if pts else np.zeros((0, 3))
        R, t, info = fit_plane_frame(pts)
        # 先用相对判据找着地帧，再定地面高度
        allz = []
        for path, st, Xc, conf in rows:
            Xw = cam_to_world(Xc, R, t)
            ct = detect_contact(Xw, float(np.load(path, allow_pickle=True)["fps"]),
                                None, cfg, conf)
            for k in range(2):
                m = ct["mask"][:, k]
                if m.any():
                    allz.append((Xw[m, ANKLES[k], 2] - 0.0))
        zcat = np.concatenate(allz) if allz else np.zeros(0)
        gz = float(np.percentile(zcat, cfg["ground"]["uncalib_ground_percentile"])) \
            if zcat.size else 0.0
        info["ground_z_est"] = round(gz, 4)
        out[key] = {"R": R, "t": t, "ground_z": gz, "source": "plane_fit", "info": info}
    return out


# ---------------------------------------------------------------- 自检
def self_test():
    ok = True
    cfg = load_cfg()
    print("== hum40_contact 自检 ==")

    # 1) 往返变换 + 正交
    rng = np.random.default_rng(40)
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    t = np.array([0.3, -0.2, 4.0])
    X = rng.normal(size=(50, 17, 3)) * 0.4
    back = world_to_cam(cam_to_world(X, Q, t), Q, t)
    e1 = float(np.abs(back - X).max())
    print("  1) 往返误差 %.2e m，R 正交误差 %.2e" % (
        e1, float(np.abs(Q.T @ Q - np.eye(3)).max())))
    ok &= e1 < 1e-12

    # 2) 合成：站姿，右脚在地面，左脚整体高 10 cm
    N, fps = 120, 30
    Xw = np.zeros((N, 17, 3))
    # 竖直方向按人身高摆：髋 z=0.95, 肩 1.35, 鼻 1.55, 踝 0.07（用『地面 z=0』的局部坐标）
    Xw[:, L_HIP] = [-0.12, 0.0, 0.95]
    Xw[:, R_HIP] = [0.12, 0.0, 0.95]
    Xw[:, L_SH] = [-0.18, 0.0, 1.38]
    Xw[:, R_SH] = [0.18, 0.0, 1.38]
    Xw[:, 0] = [0.0, 0.12, 1.55]
    Xw[:, L_KN] = [-0.13, 0.0, 0.50]
    Xw[:, R_KN] = [0.13, 0.0, 0.50]
    Xw[:, L_AN] = [-0.14, 0.0, 0.17]      # 左脚高 10 cm
    Xw[:, R_AN] = [0.14, 0.0, 0.07]
    for j, p in ((L_EL, (-0.22, 0.0, 1.15)), (R_EL, (0.22, 0.0, 1.15)),
                 (L_WR, (-0.24, 0.02, 0.95)), (R_WR, (0.24, 0.02, 0.95))):
        Xw[:, j] = p
    conf = np.full((N, 17), 0.9)
    ct = detect_contact(Xw, fps, 0.0, cfg, conf)
    print("  2) 站姿着地比例 左 %.2f / 右 %.2f（应都是 1.0）；段数 %d" % (
        ct["stance_ratio"][0], ct["stance_ratio"][1], len(ct["segments"])))
    print("     左踝自身参考高度 %.3f m（应为 0.17，即它自己最低点）" % ct["per_foot_ref_z"][0])
    ok &= ct["stance_ratio"][0] > 0.95 and ct["stance_ratio"][1] > 0.95
    ok &= abs(ct["per_foot_ref_z"][0] - 0.17) < 1e-6

    # 3) 摆正读数：直立应为 0°，前倾 10° 应读出约 10°
    m0 = lean_metrics(Xw)
    print("  3) 直立：前后倾 %s°，左右倾 %s°，两踝高差 %s cm" % (
        m0["lean_forward_deg"], m0["lean_side_deg"], m0["ankle_diff_cm"]))
    ok &= abs(m0["lean_forward_deg"]) < 0.01 and abs(m0["ankle_diff_cm"] - 10.0) < 0.01
    Xt = Xw.copy()
    th = np.radians(10.0)
    # 绕髋中把肩以上（含鼻）朝鼻子方向（+y）倾 10°。符号必须读出**正**，
    # 这样哪天公式把前后倾弄反了，这条会立刻挂。
    piv = np.array([0.0, 0.0, 0.95])
    Rx = np.array([[1, 0, 0], [0, np.cos(th), np.sin(th)], [0, -np.sin(th), np.cos(th)]])
    for j in (L_SH, R_SH, 0):
        Xt[:, j] = (Xt[:, j] - piv) @ Rx.T + piv
    m1 = lean_metrics(Xt)
    print("     前倾 10°：前后倾 %s°（应 +10）、左右倾 %s°（应约 0）" % (
        m1["lean_forward_deg"], m1["lean_side_deg"]))
    ok &= abs(m1["lean_forward_deg"] - 10.0) < 0.6 and abs(m1["lean_side_deg"]) < 0.6

    # 4) 平面拟合：造一个倾斜 15° 的地面，点都在上面
    n_true = np.array([0.0, -np.cos(np.radians(15)), np.sin(np.radians(15))])
    P = rng.normal(size=(400, 3)) * 0.6
    P = P - (P @ n_true)[:, None] * n_true[None, :]
    R2, t2, info = fit_plane_frame(P)
    ang = float(np.degrees(np.arccos(np.clip(R2[:, 2] @ n_true, -1, 1))))
    print("  4) 平面拟合：法线误差 %.3f°，残差中位 %.2f cm" % (
        ang, info["residual_cm_p50"]))
    ok &= ang < 0.5

    # 5) 摆动帧不该算着地：踝点以 1 m 幅度、2 Hz 来回摆
    Xs = Xw.copy()
    tt = np.arange(N) / fps
    Xs[:, R_AN, 0] = 0.14 + 0.5 * np.sin(2 * np.pi * 1.0 * tt)
    Xs[:, R_KN, 0] = 0.13 + 0.3 * np.sin(2 * np.pi * 1.0 * tt)
    ct2 = detect_contact(Xs, fps, 0.0, cfg, conf)
    print("  5) 右脚摆动时着地比例 %.2f（应 < 0.3）" % ct2["stance_ratio"][1])
    ok &= ct2["stance_ratio"][1] < 0.3

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
