# -*- coding: utf-8 -*-
"""hand43 · MANO 右手模型（纯 numpy）+ 由 21 关节解析反解姿态（IK）。

为什么要有这个文件（Claude 2026-11-10 诊断）：
  040 的手部链路全程在「21 个点的坐标」上做统计（按坐标取中位、最小旋转对齐一个方向），
  手一转向，坐标中位就把骨头"平均短"了（13 段实测模板骨长只有真骨长的 0.73 倍，最差 0.14 倍）。
  正确做法是在**姿态参数空间**里做：手的朝向（1 个旋转）+ 15 个手指关节的局部旋转 + 手的大小。
  局部旋转不随手的朝向变，所以怎么平均、怎么平滑，解出来的都还是一只合法的手。

约定：
  - 一律按**右手**处理；左手先把 x 取反（镜像成右手），算完再镜像回去（HaMeR 也是这么做的）。
  - 21 点顺序 = OpenPose/MediaPipe/HaMeR：0 腕；1-4 拇指；5-8 食指；9-12 中指；13-16 无名指；17-20 小指。
  - 长度单位米；旋转矩阵作用于列向量：x_cam = R @ x_rest。

MANO 模型文件由用户在 mano.is.tue.mpg.de 注册下载（仅限非商用科研），路径用环境变量 HAND43_MANO 指定。

自检：python analysis/hand43_mano.py --self-test
"""
import os
import pickle
import sys

import numpy as np
from paths import DATA_ROOT

MANO_PKL = os.environ.get("HAND43_MANO", DATA_ROOT + "/_wb_040\_mano\MANO_RIGHT.pkl")

PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
# MANO 关节：0 腕 | 1-3 食指 | 4-6 中指 | 7-9 小指 | 10-12 无名指 | 13-15 拇指
TIP_VERTS = [744, 320, 443, 554, 671]            # 拇/食/中/无名/小 指尖顶点（HaMeR、smplx 同款）
# OpenPose 21 点 ← (MANO 16 关节 + 5 指尖) 的下标
OP_FROM_MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
MANO_FROM_OP = [OP_FROM_MANO.index(i) for i in range(21)]
# 每根手指的链（MANO16+5 下标）：三个关节 + 指尖
CHAINS = [(13, 14, 15, 16), (1, 2, 3, 17), (4, 5, 6, 18), (10, 11, 12, 19), (7, 8, 9, 20)]
PALM = [1, 4, 10, 7, 13]                          # 腕的 5 个子关节（掌骨远端 + 拇指根），相对腕是刚性的
BONES_OP = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
            (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


# ---------------------------------------------------------------- 旋转小工具
def unit(v, eps=1e-12):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def exp_so3(w):
    """轴角 (...,3) → 旋转矩阵 (...,3,3)。"""
    w = np.asarray(w, np.float64)
    th = np.linalg.norm(w, axis=-1)[..., None, None]
    k = w / np.maximum(th[..., 0], 1e-12)
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    I = np.broadcast_to(np.eye(3), K.shape)
    return I + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def log_so3(R):
    """旋转矩阵 (...,3,3) → 轴角 (...,3)，角度在 [0, π]。"""
    R = np.asarray(R, np.float64)
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(tr)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    out = np.where(s[..., None] > 1e-6, v / np.maximum(2.0 * s[..., None], 1e-12) * th[..., None], v / 2.0)
    # 接近 π：用对角线求轴
    near = th > np.pi - 1e-3
    if np.any(near):
        Rn = R[near]
        A = (Rn + np.eye(3)) / 2.0
        ax = np.sqrt(np.clip(np.diagonal(A, axis1=-2, axis2=-1), 0, None))
        i = np.argmax(ax, -1)
        sg = np.sign(np.take_along_axis(A, i[:, None, None].repeat(3, 2), 1)[:, 0, :])
        sg[sg == 0] = 1.0
        ax = ax * sg
        out[near] = unit(ax) * th[near][..., None]
    return out


def rot_between(a, b):
    """把单位向量 a 转到 b 的最小旋转（不带绕轴自转）。"""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-9:                                  # 反向：任取一条垂直轴转 180°
        ax = unit(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0]))
        return exp_so3(ax * np.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def kabsch_rot(A, B, w=None):
    """求 R 使 R @ A_i ≈ B_i（都以腕为原点，不估平移）。"""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    if w is None:
        w = np.ones(len(A))
    H = (A * w[:, None]).T @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


# ---------------------------------------------------------------- 读 MANO（不需要装 chumpy）
class _Stub(object):
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, st):
        self.__dict__.update(st if isinstance(st, dict) else {"_st": st})


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return type(name, (_Stub,), {})
        return super().find_class(module, name)


def _arr(v):
    """把 chumpy 对象（Ch / Select）还原成 numpy。"""
    if isinstance(v, np.ndarray):
        return v
    d = getattr(v, "__dict__", {})
    if "x" in d:
        return np.asarray(d["x"])
    if "a" in d and "idxs" in d:                         # chumpy Select
        return _arr(d["a"]).ravel()[np.asarray(d["idxs"])].reshape(d["preferred_shape"])
    raise TypeError("读不懂的 MANO 字段类型: %r" % type(v))


class Mano(object):
    """右手 MANO。forward 输入 16 个旋转（0=整只手朝向，1-15=手指关节局部旋转）。"""

    def __init__(self, path=None):
        path = path or MANO_PKL
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(path, "rb") as f:
                d = _Unpickler(f, encoding="latin1").load()
        self.v_template = np.asarray(d["v_template"], np.float64)
        self.shapedirs = np.asarray(_arr(d["shapedirs"]), np.float64)          # (778,3,10)
        self.posedirs = np.asarray(d["posedirs"], np.float64)                  # (778,3,135)
        self.Jreg = np.asarray(d["J_regressor"].todense(), np.float64)         # (16,778)
        self.weights = np.asarray(d["weights"], np.float64)                    # (778,16)
        self.faces = np.asarray(d["f"], np.int32)
        self.hands_mean = np.asarray(d["hands_mean"], np.float64)              # (45,) 放松手的平均姿态
        self.hands_components = np.asarray(d["hands_components"], np.float64)  # (45,45) 行=主成分（注意：不是正交归一的）
        self.C_inv = np.linalg.inv(self.hands_components)
        assert list(np.asarray(d["kintree_table"])[0][1:]) == PARENTS[1:], "MANO 关节树和预期不一致"
        self.J_rest = self.Jreg @ self.v_template
        rest = np.concatenate([self.J_rest, self.v_template[TIP_VERTS]], 0) - self.J_rest[0]
        self.rest = rest                                                        # (21,3) MANO16+5，腕原点
        # 手自己的坐标轴（模板里）：p=腕→中指根（纵向）；n=掌心朝外的法向；q=指向拇指一侧
        p = unit(rest[4])
        n = np.cross(rest[1], rest[7])                                          # 食指根 × 小指根 = 掌心侧（右手）
        n = unit(n - np.dot(n, p) * p)
        q = np.cross(-n, p)
        self.p_rest, self.n_rest, self.q_rest = p, n, q
        self.E_rest = np.stack([-n, p, q], 1)                                   # 列 = (手背向, 纵向, 拇指向)
        self.hand_len = float(np.linalg.norm(rest[4]) + np.linalg.norm(rest[5] - rest[4])
                              + np.linalg.norm(rest[6] - rest[5]) + np.linalg.norm(rest[18] - rest[6]))

    # -------- 正向：姿态 → 网格/关节
    def forward(self, Rs, betas=None, scale=1.0, verts=True):
        """Rs (16,3,3)。返回 (verts(778,3) 或 None, joints21(21,3))，都以腕为原点、OpenPose 顺序。"""
        Rs = np.asarray(Rs, np.float64)
        vs = self.v_template if betas is None else self.v_template + self.shapedirs @ np.asarray(betas, np.float64)
        J = self.J_rest if betas is None else self.Jreg @ vs
        GR = [None] * 16
        Gt = [None] * 16
        GR[0], Gt[0] = Rs[0], J[0].copy()
        for i in range(1, 16):
            p = PARENTS[i]
            GR[i] = GR[p] @ Rs[i]
            Gt[i] = GR[p] @ (J[i] - J[p]) + Gt[p]
        GR = np.stack(GR)
        Jg = np.stack(Gt)
        pf = (Rs[1:] - np.eye(3)).reshape(-1)
        vp = vs + self.posedirs @ pf
        At = Jg - np.einsum("jab,jb->ja", GR, J)
        TR = np.einsum("vj,jab->vab", self.weights, GR)
        Tt = self.weights @ At
        v = np.einsum("vab,vb->va", TR, vp) + Tt
        tips = v[TIP_VERTS]
        j21 = np.concatenate([Jg, tips], 0)[OP_FROM_MANO]
        o = Jg[0]
        return ((v - o) * scale if verts else None), (j21 - o) * scale

    # -------- 反向：21 关节 → 姿态（解析，精确复现关节方向）
    def ik(self, T21, refine=3):
        """T21 (21,3)：右手、腕原点、OpenPose 顺序。返回 (Rs(16,3,3), scale)。

        腕的朝向 = 5 个掌部点的最小二乘旋转（这 5 个点相对腕是刚性的）；
        每个手指关节 = 把静止骨方向转到观测骨方向的最小旋转（手指不绕自身长轴自转，解剖上成立）。
        """
        T = np.asarray(T21, np.float64)
        Tm = (T - T[0])[MANO_FROM_OP]
        rest = self.rest
        num, den = [], []
        for c in CHAINS:
            seq = (0,) + c
            for a, b in zip(seq[:-1], seq[1:]):
                num.append(np.linalg.norm(Tm[b] - Tm[a]))
                den.append(np.linalg.norm(rest[b] - rest[a]))
        s = float(np.median(np.asarray(num) / np.asarray(den)))
        s = s if s > 1e-6 else 1.0
        Tm = Tm / s
        Rs = [np.eye(3)] * 16
        Rs[0] = kabsch_rot(rest[PALM], Tm[PALM])
        Rg = {0: Rs[0]}
        for c in CHAINS:
            par = 0
            for j, ch in ((c[0], c[1]), (c[1], c[2]), (c[2], c[3])):
                d_rest = rest[ch] - rest[j]
                d_obs = Rg[par].T @ (Tm[ch] - Tm[j])
                if np.linalg.norm(d_obs) < 1e-9:
                    Rj = np.eye(3)
                else:
                    Rj = rot_between(d_rest, d_obs)
                Rs[j] = Rj
                Rg[j] = Rg[par] @ Rj
                par = j
        Rs = np.stack(Rs)
        for _ in range(refine):
            _, j = self.forward(Rs, verts=False)
            jm = j[MANO_FROM_OP]
            GR = {0: Rs[0]}
            for i in range(1, 16):
                GR[i] = GR[PARENTS[i]] @ Rs[i]
            for c in CHAINS:
                cur = jm[c[3]] - jm[c[2]]
                tgt = Tm[c[3]] - Tm[c[2]]
                if np.linalg.norm(cur) < 1e-9 or np.linalg.norm(tgt) < 1e-9:
                    continue
                Rc = rot_between(cur, tgt)                      # 相机系里的修正
                gp = GR[PARENTS[c[2]]]                           # 末节的父关节全局旋转
                Rs[c[2]] = gp.T @ Rc @ gp @ Rs[c[2]]
        return Rs, s

    # -------- 姿态向量 <-> 主成分
    def theta_of(self, Rs):
        return log_so3(np.asarray(Rs)[1:]).reshape(45)

    def Rs_of(self, R0, theta):
        return np.concatenate([np.asarray(R0)[None], exp_so3(np.asarray(theta).reshape(15, 3))], 0)

    def pca_of(self, theta):
        return (np.asarray(theta) - self.hands_mean) @ self.C_inv          # 主成分不正交，必须用逆矩阵

    def theta_of_pca(self, z):
        return self.hands_mean + np.asarray(z) @ self.hands_components


# ---------------------------------------------------------------- 自检
def _self_test():
    ok = True
    rng = np.random.default_rng(43)
    m = Mano()

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))

    # 1 轴角往返
    w = unit(rng.normal(size=(200, 3))) * rng.uniform(0.01, 3.0, size=(200, 1))
    check("轴角↔矩阵往返", np.abs(log_so3(exp_so3(w)) - w).max() < 1e-8)
    # 2 模板几何：手长、掌心法向朝向（放松姿态下指尖应该向掌心侧收）
    v0, j0 = m.forward(np.stack([np.eye(3)] * 16))
    v1, j1 = m.forward(m.Rs_of(np.eye(3), m.hands_mean))
    curl = np.mean([(j1[i] - j0[i]) @ m.n_rest for i in (8, 12, 16, 20)])
    check("放松姿态指尖向掌心侧收（法向符号对）", curl > 0.005, "指尖沿掌心法向移动 %.1f mm" % (curl * 1000))
    check("模板手长合理（腕→中指尖 17-20 cm）", 0.16 < np.linalg.norm(j0[12]) < 0.21,
          "%.1f cm" % (np.linalg.norm(j0[12]) * 100))
    check("手坐标轴右手系且正交", np.abs(m.E_rest.T @ m.E_rest - np.eye(3)).max() < 1e-9
          and np.linalg.det(m.E_rest) > 0.999)
    # 3 IK 往返：随机合法姿态 → 关节 → IK → 关节
    ej, et, etd, rerr = [], [], [], []
    tip_i = [4, 8, 12, 16, 20]
    non_tip = [i for i in range(21) if i not in tip_i]
    for _ in range(200):
        z = rng.normal(size=45) * np.r_[np.full(6, 1.2), np.full(39, 0.4)]
        th = m.theta_of_pca(z)
        R0 = exp_so3(unit(rng.normal(size=3)) * rng.uniform(0, 3.0))
        sc = rng.uniform(0.85, 1.15)
        _, j = m.forward(m.Rs_of(R0, th), scale=sc)
        Rs, s = m.ik(j)
        _, j2 = m.forward(Rs, scale=s)
        d = np.linalg.norm(j2 - j, axis=1)
        ej.append(d[non_tip].max())
        # 指尖是网格顶点：到末节关节的距离会随姿态变几毫米（皮肤形变），旋转修不了，只要求方向对
        et.append(max(np.degrees(np.arccos(np.clip(np.dot(unit(j2[t] - j2[t - 1]), unit(j[t] - j[t - 1])), -1, 1)))
                      for t in tip_i))
        etd.append(d[tip_i].max())
        rerr.append(np.degrees(np.linalg.norm(log_so3(Rs[0].T @ R0))))
    check("IK 往返：16 个关节误差 < 1 mm", np.max(ej) < 1e-3, "最大 %.3f mm" % (np.max(ej) * 1e3))
    check("IK 往返：末节指向误差 < 1°", np.max(et) < 1.0,
          "最大 %.3f°；指尖位置差中位 %.1f mm、最大 %.1f mm（皮肤形变，属正常）" % (np.max(et), np.median(etd) * 1e3, np.max(etd) * 1e3))
    check("IK 解出的整手朝向误差 < 0.01°", np.max(rerr) < 1e-2, "最大 %.2e°" % np.max(rerr))
    z = rng.normal(size=45)
    check("姿态↔主成分系数往返", np.abs(m.pca_of(m.theta_of_pca(z)) - z).max() < 1e-8)
    # 4 骨长恒定：不同姿态下 20 根骨的长度不变（合法手的定义）
    L = []
    for _ in range(50):
        th = m.theta_of_pca(rng.normal(size=45) * 0.8)
        _, j = m.forward(m.Rs_of(exp_so3(rng.normal(size=3)), th), verts=True)
        L.append([np.linalg.norm(j[b] - j[a]) for a, b in BONES_OP if b not in (4, 8, 12, 16, 20)])
    L = np.asarray(L)
    check("关节间骨长与姿态无关", (L.max(0) - L.min(0)).max() < 1e-9)
    print("自检 %s" % ("全部通过" if ok else "有失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    print(__doc__)
