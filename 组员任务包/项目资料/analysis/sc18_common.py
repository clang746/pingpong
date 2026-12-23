"""任务-018 公共件（探路，只读）。

只读这几样东西：
  E:\\pingpong_data\\_wb_012\\pnp2.json          —— 每个场次的 R、t、焦距、画面尺寸
  E:\\pingpong_data\\_wb_011\\clips\\<vid>_kp.npz  —— 平台 2D 骨架（Halpe26），逐帧
  E:\\pingpong_data\\_wb_011\\clips\\<vid>_3d.npz  —— HMR2 的 3D 关节（BODY_25 前 25 个），相机系

两套编号别混：
  Halpe26  0 鼻 5 左肩 6 右肩 11 左髋 12 右髋 13 左膝 14 右膝
           15 左踝 16 右踝 18 颈 20 左大脚趾 21 右大脚趾 24 左脚跟 25 右脚跟
  BODY_25  0 鼻 1 颈 2 右肩 3 右肘 4 右腕 5 左肩 6 左肘 7 左腕 8 髋中
           9 右髋 10 右膝 11 右踝 12 左髋 13 左膝 14 左踝 21 左脚跟 24 右脚跟

尺度 k 的定义（任务单）：脚在画面上的像素 → 从光心拉射线 → 和地面 z=−0.76 的交点 P_地；
HMR 给的同一只脚 3D 点 P_模；两个都换成「离光心多远」，k = |P_地| ÷ |P_模|。
以光心为中心缩放不改变任何 2D 投影，所以这个 k 就是「放大多少倍脚才落地」。
"""
import json
import os

import numpy as np

ROOT = r"E:\pingpong_data\_wb_018"
CLIPS = r"E:\pingpong_data\_wb_011\clips"          # 只读
PNP2 = r"E:\pingpong_data\_wb_012\pnp2.json"       # 只读

FLOOR = -0.76          # 地面在球台坐标里的 z（台面 z=0）
TL, TW = 2.74, 1.525   # 球台长、宽
ANKLE_TO_SOLE = 0.07   # 脚踝到脚底的常数（任务-012 用的同一个）

# Halpe26
H_NOSE, H_NECK = 0, 18
H_L_SHO, H_R_SHO = 5, 6
H_L_ELB, H_R_ELB = 7, 8
H_L_WRI, H_R_WRI = 9, 10
H_L_HIP, H_R_HIP = 11, 12
H_L_KNEE, H_R_KNEE = 13, 14
H_L_ANK, H_R_ANK = 15, 16
H_L_TOE, H_R_TOE = 20, 21
H_L_HEEL, H_R_HEEL = 24, 25

HALPE = {
    "L": dict(ank=H_L_ANK, heel=H_L_HEEL, toe=H_L_TOE, knee=H_L_KNEE, hip=H_L_HIP),
    "R": dict(ank=H_R_ANK, heel=H_R_HEEL, toe=H_R_TOE, knee=H_R_KNEE, hip=H_R_HIP),
}

# BODY_25
B_NOSE, B_NECK, B_MIDHIP = 0, 1, 8
BODY = {
    "L": dict(ank=14, knee=13, hip=12, heel=21),
    "R": dict(ank=11, knee=10, hip=9, heel=24),
}


# ----------------------------------------------------------------- 读数据
def load_pnp2():
    rows = json.load(open(PNP2, encoding="utf-8"))
    return {r["session"]: r for r in rows}


def K_of(p):
    f = float(p["focal"])
    w, h = p["size"]
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], float)


def cam_center(p):
    R = np.array(p["R"], float)
    t = np.array(p["t"], float)
    return -R.T @ t


def load_clip(vid):
    """→ dict(kpts, scores, J, n, okf)"""
    kp = np.load(os.path.join(CLIPS, "%d_kp.npz" % vid))
    d3 = np.load(os.path.join(CLIPS, "%d_3d.npz" % vid))
    kpts, scores = kp["kpts"], kp["scores"]
    J = d3["joints3d"].astype(np.float64)
    n = int(min(len(J), len(kpts)))
    okf = np.isfinite(J[:n, 0, 0])
    return dict(kpts=kpts[:n], scores=scores[:n], J=J[:n], n=n, okf=okf,
                frames=kp["frames"][:n] if "frames" in kp else np.arange(n),
                fps=float(kp["fps"]) if "fps" in kp else 30.0)


# ----------------------------------------------------------------- 几何
def ray_to_floor(uv, p, floor=FLOOR):
    """像素 (u,v) 的视线和地面 z=floor 的交点。

    → (相机到交点的距离 m, 交点的球台坐标, 交点在相机系的坐标)；打不到地面就是 None。
    相机系：X_cam = R·X_world + t；光心 C = −Rᵀ·t。
    """
    K = K_of(p)
    R = np.array(p["R"], float)
    t = np.array(p["t"], float)
    C = -R.T @ t
    d_cam = np.linalg.solve(K, np.array([uv[0], uv[1], 1.0], float))
    d_world = R.T @ d_cam
    if abs(d_world[2]) < 1e-12:
        return None
    s = (floor - C[2]) / d_world[2]
    if not np.isfinite(s) or s <= 0:
        return None
    P_world = C + s * d_world
    P_cam = t + s * d_cam
    return float(s * np.linalg.norm(d_cam)), P_world, P_cam


def k_from_pixel(uv, P_model_cam, p, floor=FLOOR):
    """k = |P_地| ÷ |P_模|（都以光心为原点）。返回 (k, 相机到地面距离) 或 None。"""
    r = ray_to_floor(uv, p, floor)
    if r is None:
        return None
    dist, _, _ = r
    dm = float(np.linalg.norm(np.asarray(P_model_cam, float)))
    if dm < 1e-9:
        return None
    return dist / dm, dist


# ----------------------------------------------------------------- 可见性
def point_visible(kpts, scores, W, H, idx, conf=0.3, edge=10):
    if scores[idx] < conf:
        return False
    x, y = kpts[idx]
    if not np.isfinite(x) or not np.isfinite(y):
        return False
    return (edge < x < W - edge) and (edge < y < H - edge)


def foot_visible(kpts, scores, W, H, side, conf=0.3, edge=10):
    """一只脚「看得见」：踝、跟、趾三个点都够置信、都离边缘 >10 px。"""
    d = HALPE[side]
    return all(point_visible(kpts, scores, W, H, d[k], conf, edge) for k in ("ank", "heel", "toe"))


def lower_heel(kpts, scores, W, H):
    """画面里更低（v 更大）的那只脚的脚跟；一只都看不见就是 None。"""
    cand = []
    for side in ("L", "R"):
        if foot_visible(kpts, scores, W, H, side):
            cand.append((side, kpts[HALPE[side]["heel"]]))
    if not cand:
        return None
    return max(cand, key=lambda x: x[1][1])


# ----------------------------------------------------------------- 杂项
def make_normalizer(p):
    """PnP 解出的矩形 → [0,2.74]×[0,1.525]，只旋转+平移、不镜像（照抄 012）。"""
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


def pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def med(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")
