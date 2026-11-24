#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032 第 2 步第 4 条：相机系 <-> 球台系换算 + 重投影（纯 CPU / numpy）。

口径照任务单与任务-027 第 5 步：
  球台面 z=0，z 轴朝上，地面 z=-0.76 米。
  PnP 给的是 cam = X_table @ R.T + t（R 是世界->相机的旋转、t 是平移）。
  所以反变换是 X_table = (X_cam - t) @ R，两者互为反向。

  K = [[f,0,W/2],[0,f,H/2],[0,0,1]]，主点取画面中心，
  和 analysis/pnp_long_edge.py 同一套（任务单第 2 步第 1 条）。

注意：
  - GVHMR 的 "global / 重力对齐" 那份朝向是随便定的，本脚本不用它；
    只在结果里报它的"上"方向与球台法线夹角（由调用方做，这里不编数）。
  - 视频 21 没有 PnP（对边近平行退化），这段不存 joints_table，调用方留空。

自检：python analysis/hum32_coords.py --self-test
"""
import argparse
import json
import numpy as np
from paths import DATA_ROOT

GROUND_Z = -0.76


def make_K(focal, width, height):
    """和 pnp_long_edge.py 同一套：主点取画面中心。"""
    K = np.eye(3, dtype=np.float64)
    K[0, 0] = K[1, 1] = float(focal)
    K[0, 2], K[1, 2] = width / 2.0, height / 2.0
    return K


def cam_to_table(joints_cam, R, t):
    """(N,J,3) 相机系 -> 球台系。X_table = (X_cam - t) @ R。"""
    X = np.asarray(joints_cam, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(1, 1, 3)
    return (X - t) @ R


def table_to_cam(joints_table, R, t):
    """逆变换，用于自检：cam = X_table @ R.T + t。"""
    X = np.asarray(joints_table, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(1, 1, 3)
    return X @ R.T + t


def reproject(joints_cam, K):
    """用 K 把相机系关节投回画面，返回 (N,J,2) 像素坐标。

    z<=0 的点（在相机后面）返回 nan，由调用方决定怎么标，不硬裁。
    """
    X = np.asarray(joints_cam, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    uvw = X @ K.T                      # (N,J,3)
    z = uvw[..., 2:3]
    # 必须按「z<=0 就是在相机后面」处理：早先只挡 |z|≈0，于是 z=-1 的点
    # 会被正常除出一个"看起来合理"的像素坐标，等于给出假数据。
    behind = z <= 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[..., :2] / np.where(behind, np.nan, z)
    return uv


def gravity_angle_deg(up_global, table_normal=(0.0, 0.0, 1.0)):
    """global 结果的"上"方向和球台法线的夹角（度），只报数不参与换算。"""
    a = np.asarray(up_global, dtype=np.float64).reshape(-1)
    b = np.asarray(table_normal, dtype=np.float64).reshape(-1)
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def self_test():
    rng = np.random.default_rng(32)
    n, j = 40, 17
    R = np.array([[0.55293225, -0.83273004, 0.02875060],
                  [-0.22878598, -0.18491183, -0.95575341],
                  [0.80120000, 0.52340000, -0.29280000]])
    # 正交化，保证是合法旋转
    q, _ = np.linalg.qr(R)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    t = np.array([0.35, -1.20, 4.70])
    X_table = rng.normal(0, 0.5, (n, j, 3))
    X_table[:, :, 2] += GROUND_Z + 1.2
    X_cam = table_to_cam(X_table, q, t)
    X_back = cam_to_table(X_cam, q, t)
    err = float(np.max(np.abs(X_back - X_table)))
    assert err < 1e-10, err

    K = make_K(1069.2, 1280, 720)
    uv = reproject(X_cam, K)
    # 用标准透视公式独立复算一遍，不能自己验自己
    uv2 = np.stack([X_cam[..., 0] * K[0, 0] / X_cam[..., 2] + K[0, 2],
                    X_cam[..., 1] * K[1, 1] / X_cam[..., 2] + K[1, 2]], axis=-1)
    reproj_err = float(np.max(np.abs(uv - uv2)))
    assert reproj_err < 1e-9, reproj_err

    # 真实 session_pnp.json 的一段，看换算后量级是否离谱（不是准度证明）
    pnp_path = DATA_ROOT + "/_wb_011\session_pnp.json"
    real = {}
    try:
        d = json.load(open(pnp_path, encoding="utf-8"))
        s = d.get("matches__007_c93429")
        if s:
            Rr = np.asarray(s["R"]); tr = np.asarray(s["t"]).reshape(1, 1, 3)
            jc = rng.normal(0, 0.4, (10, 17, 3)) + np.array([0, 0, 3.0])
            jt = cam_to_table(jc, Rr, tr)
            real = {"session": "matches__007_c93429",
                    "focal": s.get("focal"),
                    "table_z_range": [round(float(jt[..., 2].min()), 3),
                                      round(float(jt[..., 2].max()), 3)]}
    except Exception as e:
        real = {"skipped": str(e)[:120]}

    out = {
        "roundtrip_max_err_m": err,
        "reproj_max_err_px": reproj_err,
        "K": K.tolist(),
        "gravity_up_vs_table_normal_deg": gravity_angle_deg([0, 1, 0]),
        "real_pnp_check": real,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("COORDS_SELFTEST_OK 往返误差 %.2e m，重投影 %.2e px" % (err, reproj_err))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    else:
        ap.error("请指定 --self-test；正式调用请 from hum32_coords import cam_to_table, reproject")
