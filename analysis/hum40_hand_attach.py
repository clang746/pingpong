#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 把 MediaPipe 的手部 21 点锚定到 H 骨架的腕上（相机系）。

## 接入策略（为什么不是直接用 MediaPipe 的腕）

实测 v66：MediaPipe 检出的「腕」与 H 骨架腕投影差 **47–59 px**——两者定义不同
（COCO17 的腕在手腕褶皱、MediaPipe 第 0 点在掌根），而且 H 的腕被 2D 真实约束过。
所以：
- **手的形状用 MediaPipe 的**（这是唯一有手掌手指信息的地方）；
- **位置锚定到 H 的腕**：以 MediaPipe 自己的腕点为原点取相对坐标，
  平移到 H 腕的坐标上。

## 坐标变换

MediaPipe 的 `hand_world_landmarks` 是「以手中心为原点、米制、轴与图像对齐」的
相对坐标（x 右 / y 下 / z 朝相机前方）——与我们的相机系约定一致。

## 2026-11-10 修正一：锚定改在相机系（用户发现「手没接在手腕上」）

第一版把手锚到**世界系**（球台坐标）的腕上，而页面的身体骨架画的是**相机系**、
且手的坐标漏做 `(x, z, -y)` 显示变换——两重错位叠加，实测手腕点离页面骨架腕
**3.4–3.9 米**（相机平移 |t|=4.21 m）。修正：

- **锚到相机系的 H 腕**（`joints_cam` 的 9/10 号点），与页面骨架同一坐标系；
- 相对手形本来就与相机轴对齐，**不再乘 R**（z 轴约定用「肘→腕 vs 腕→指尖」
  夹角验证过，并对照 MediaPipe 文档：+z 进画面深处，与我们一致）；
- 页面侧（hum40_view.py）对手部坐标补做同样的 `(x, z, -y)` 变换；
- npz 字段 `hand3d_world` → `hand3d_cam`（旧字段是错位数据，不保留）；
- 锚定不再需要球台标定（pnp 只是历史参数，给不给都不影响）。

## 2026-11-10 修正二：深度朝向不可信，用前臂先验扶正（用户：「手像一片烂叶子」）

x/y 轴没问题（MP 自己的 2D 偏移 vs 手形 (x,y) 方向差中位 2.6–5.3°），但「腕→中指根」
方向与前臂的夹角中位 **60–100°**——MediaPipe world landmarks 的 z 是模型先验
回归的，手只有 38–154 px 时深度朝向不可信：2D 里手是对的，转个视角看就
横着折着挂在腕上（烂叶子的由来）。

修法 `orient_to_forearm`（对检出帧，逐帧）：
- 腕→中指根的 **(x,y) 分量是真观测**，保留；
- 深度分量 s 在「保持 2D 投影方向不变」的前提下，取**与前臂延伸方向夹角最小**的值
  （闭式解 s* = f_z·(px²+py²)/(px·fx+py·fy)，两个候选里取夹角更小者）；
- 整只手绕腕做最小旋转到该方向——指节的弯曲形状（MP 的内部 z 结构）整体跟着转，
  不重捏手指；腕的深度屈伸信息被先验替代（2D 上看到的屈伸保留），
  页面说明里写明这一点。

## 尺度

MediaPipe 标称米制。实测 v66 握拍手「腕→中指尖」0.112 / 0.124 m——伸直手是
0.17–0.19 m，握拍手指弯曲后缩短是合理的，**不做尺度校正**（硬缩放到 0.17 等于猜）。

## 推测补全（用户 2026-11-10：「我想看到每一帧都有手，可以是推测的」）

检索先例：GLAMR（CVPR 2022, Yuan et al., NVlabs）就是干这个的——遮挡帧的运动
用 CVAE+Transformer 生成式 infiller 补出来，论文原话「对不可见帧生成自然的手部
动作而不是线性插值」。但那是一整套大系统（训练分布 AMASS、还要跑网格恢复+轨迹
优化），直接搬到我们的乒乓球单目不现实。我们按同一思想做**轻量版**：

- **位置永远是真数据**：每帧的腕位置来自 H 骨架（被 2D 观测约束过），推测只补
  「手的形状」（以腕为原点的 21 点相对坐标）；
- 检出帧之间的大空档：两端检出帧的手形做 **smoothstep 缓入缓出过渡**（比线性
  插值自然，两端帧处与真实手形完全重合，中间是推测）；
- 一侧没有检出帧的（段首/段尾）：保持最近检出帧的手形（恒定）；
- 整段没检出过这只手：用**另一只手检出帧均值的镜像**（x 翻转，≥10 帧才够格），
  再不行用**全部 13 段检出帧的均值手形**兜底；
- 推测帧全部标进 `inferred` 掩码，页面上**半透明+虚线**画，图例写明，不冒充观测。

这就是插值+先验级别，不是 GLAMR 那种生成模型——先看效果，不满意再考虑部署
生成式方案（MDM 的 inpainting / GLAMR 的 infiller，都是开源的）。
"""
import argparse
import json
import os

import numpy as np

import hum40_contact as C

WRISTS = (C.L_WR, C.R_WR)


def smoothstep(w):
    """缓入缓出权重：w∈[0,1] → 3w²−2w³。两端导数为 0，过渡不会突然启动/急停。"""
    w = np.clip(np.asarray(w, np.float64), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def _rot_between(a, b):
    """最小旋转矩阵（列向量约定）：M @ a = b，a/b 都是单位向量。"""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        # 反向：绕任意垂直轴转 180°（取与 a 最不平行的坐标轴）
        axis = np.eye(3)[int(np.argmin(np.abs(a)))]
        return _rot_between(axis, -axis) if False else np.diag([1.0, -1.0, -1.0]) \
            if abs(a[0]) < 0.9 else np.diag([-1.0, 1.0, -1.0])
    v = v / np.linalg.norm(v)
    th = np.arccos(np.clip(c, -1.0, 1.0))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def orient_to_forearm(w, det, Xc):
    """深度朝向扶正：只信 MP 的 (x,y)（2D 观测），深度分量按前臂先验补。

    对每个检出帧/每只手：
      p = 腕→中指根（9 号点，腕原点）；f = 肘→腕（相机系，来自 H 拟合，可靠）。
      保持 2D 方向 (px,py) 不变，解深度 s 使 3D 方向与前臂延伸夹角最小：
        u(s) = (px,py,s)，最大化 dot(u,f) → s* = f_z·(px²+py²)/(px·fx+py·fy)；
      与 s=0 两个候选取夹角更小者；整只手绕腕做最小旋转。
    返回 (扶正后的 w, 摘要 dict)。
    """
    w = np.asarray(w, np.float64).copy()
    EL = (C.L_EL, C.R_EL)
    WR = (C.L_WR, C.R_WR)
    pre, post, nfix, n_full = [], [], 0, 0
    for k in range(2):
        for t in np.where(det[:, k])[0]:
            relw = w[t, k] - w[t, k, 0:1, :]              # 腕原点
            p = relw[9]
            if np.linalg.norm(p[:2]) < 1e-6:
                continue
            f = Xc[t, WR[k]] - Xc[t, EL[k]]
            fn = float(np.linalg.norm(f))
            if fn < 1e-6:
                continue
            f = f / fn

            def ang(s):
                """保持 2D 方向 (px,py)、深度取 s 时，与前臂的夹角。"""
                u = np.array([p[0], p[1], s])
                u = u / np.linalg.norm(u)
                return float(np.arccos(np.clip(np.dot(u, f), -1, 1)))

            a = p[0] * f[0] + p[1] * f[1]
            c2 = p[0] ** 2 + p[1] ** 2
            s_star = f[2] * c2 / a if abs(a) > 1e-9 else 0.0
            if ang(s_star) > ang(0.0):                    # 两候选取更贴前臂的
                s_star = 0.0
            pre.append(ang(p[2]))                         # 原始深度方向的夹角
            post.append(ang(s_star))
            pn = p / np.linalg.norm(p)
            if np.degrees(ang(s_star)) > 40.0:
                # 保 2D 的最小残差仍 >40°：多半是前臂透视缩短（前臂指向相机时 2D 投影
                # 很短，2D 夹角虚高）。放弃该帧的 2D 保真，整只手对齐前臂延伸方向。
                Rm = _rot_between(pn, f)
                post[-1] = 0.0
                n_full += 1
            else:
                v = np.array([p[0], p[1], s_star])
                v = v / np.linalg.norm(v)
                Rm = _rot_between(pn, v)
            w[t, k] = (relw @ Rm.T) + w[t, k, 0:1, :]
            nfix += 1
    info = {
        "n_fixed": int(nfix),
        "n_full_align": int(n_full),
        "palm_forearm_deg_pre_med": round(float(np.degrees(np.median(pre))), 1) if pre else None,
        "palm_forearm_deg_post_med": round(float(np.degrees(np.median(post))), 1) if post else None,
    }
    return w, info


def fill_prior(rel, det, interp, prior_mean=None):
    """把检出+插值之外的无值帧补上「推测手形」（以腕为原点的相对坐标）。

    rel: (N,2,21,3) 手形（NaN=无值）；det/interp: (N,2) bool 掩码。
    prior_mean: (2,21,3) 或 None——全部 13 段检出帧的均值手形（兜底用）。
    返回 (补全后的 rel, inferred 掩码, 摘要 dict)。
    """
    out = np.asarray(rel, np.float64).copy()
    N = out.shape[0]
    inf = np.zeros((N, 2), bool)
    note = {"filled_frames": [0, 0], "how": ["", ""]}
    for k in range(2):
        idx = np.where(det[:, k])[0]
        has = np.isfinite(out[:, k]).all(axis=(1, 2))          # 已有值的帧
        need = np.where(~has)[0]
        if len(need) == 0:
            note["how"][k] = "全部帧有真值/插值"
            continue
        if len(idx) == 0:
            # 整段没检出过这只手：镜像另一只手（≥10 帧才够格），否则全局均值
            other = 1 - k
            oi = np.where(det[:, other])[0]
            if len(oi) >= 10:
                shape = out[oi, other].mean(axis=0).copy()
                shape[:, 0] *= -1.0                            # x 翻转 = 对侧手的镜像
                note["how"][k] = "另一只手均值的镜像(推测)"
            elif prior_mean is not None:
                shape = np.asarray(prior_mean[k], np.float64).copy()
                note["how"][k] = "13 段均值手形(推测)"
            else:
                continue                                       # 连兜底都没有，保持 NaN
            out[need, k] = shape[None, :, :]
            inf[need, k] = True
            note["filled_frames"][k] = int(len(need))
            continue
        # 有检出帧：逐段补——两侧都有检出帧用 smoothstep 过渡，只有一侧用最近帧恒定
        for t in need:
            la = idx[idx < t]
            ra = idx[idx > t]
            if len(la) and len(ra):
                a, b = la[-1], ra[0]
                wgt = smoothstep((t - a) / float(b - a))
                out[t, k] = (1 - wgt) * out[a, k] + wgt * out[b, k]
            elif len(la):
                out[t, k] = out[la[-1], k]
            else:
                out[t, k] = out[ra[0], k]
            inf[t, k] = True
        note["filled_frames"][k] = int(len(need))
        note["how"][k] = ("两端检出帧 smoothstep 过渡" if len(idx) >= 2 and need[0] > idx[0]
                          and need[-1] < idx[-1] else "最近检出帧/过渡(推测)")
    return out, inf, note


def interpolate_gaps(w_rel, det, max_gap=12):
    """检出帧之间 ≤max_gap 的空档，用两端帧的手形（以腕为原点的 21 点相对坐标）线性插值补上。

    只插**手形**，不编位置——位置仍然由 H 的腕逐帧给出（锚定在后面做）。
    跨度超过 max_gap 的不补：两个检出帧隔太远，手形可能已经变了一个姿态，
    线性插值会穿过一个不存在的过渡，宁可留空让页面那只手不画。
    返回 (补后的相对坐标, 插值掩码)。
    """
    out = np.asarray(w_rel, np.float64).copy()
    mask = np.zeros(np.asarray(det, bool).shape, bool)
    N = out.shape[0]
    for k in range(2):
        idx = np.where(np.asarray(det, bool)[:, k])[0]
        if len(idx) < 2:
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            gap = b - a - 1
            if gap <= 0 or gap > max_gap:
                continue
            for t in range(a + 1, b):
                wgt = (t - a) / float(b - a)
                out[t, k] = out[a, k] * (1 - wgt) + out[b, k] * wgt
                mask[t, k] = True
    return out, mask


def attach(npz_path, hand_path, out_path, pnp_path=None, verbose=True, max_gap=12,
           fill=True, prior_mean=None, orient=True):
    d = np.load(npz_path, allow_pickle=True)
    st = json.loads(str(d["settings"]))

    Xc = np.asarray(d["joints_cam"], np.float64)
    wrist_c = Xc[:, [C.L_WR, C.R_WR], :]              # (N,2,3) H 的腕（相机系，与页面骨架同系）

    hd = np.load(hand_path, allow_pickle=True)
    w = np.asarray(hd["hand3d_rel"], np.float64)      # (N,2,21,3) MP 相对坐标
    det = np.asarray(hd["detected"], bool)
    N = w.shape[0]
    oinfo = None
    if orient:
        w, oinfo = orient_to_forearm(w, det, Xc)      # 先扶正，插值/推测继承扶正后的手形
    w_filled, interp = interpolate_gaps(w, det, max_gap=max_gap)
    inf = np.zeros((N, 2), bool)
    fnote = {"filled_frames": [0, 0], "how": ["", ""]}
    if fill:
        w_filled, inf, fnote = fill_prior(w_filled, det, interp, prior_mean=prior_mean)
    out = np.full((N, 2, 21, 3), np.nan, np.float64)
    for k in range(2):
        m = det[:, k] | interp[:, k] | inf[:, k]
        if not m.any():
            continue
        rel = w_filled[:, k] - w_filled[:, k, 0:1, :]  # 以 MP 腕为原点
        ok = np.isfinite(rel).all(axis=(1, 2)) & m
        # 相机系锚定：手形轴已与相机轴对齐，直接平移到 H 腕上，不乘 R
        out[ok, k] = wrist_c[ok, k][:, None, :] + rel[ok]

    # 诊断：接上之后的手长（腕→中指尖）
    lens = []
    for k in range(2):
        m = det[:, k]
        if m.sum() >= 3:
            lens.append(float(np.median(np.linalg.norm(
                out[m, k, 12] - out[m, k, 0], axis=1))))
    info = {
        "attached_frames": [int(det[:, 0].sum()), int(det[:, 1].sum())],
        "interpolated_frames": [int(interp[:, 0].sum()), int(interp[:, 1].sum())],
        "filled_frames": fnote["filled_frames"],
        "fill_how": fnote["how"],
        "hand_len_m": [round(v, 3) for v in lens],
        "method": "mediapipe21_anchored_to_H_wrist_cam",
    }
    if orient and oinfo:
        info["method"] = "mediapipe21_anchored_to_H_wrist_cam+orient_forearm"
        info["orient"] = oinfo
    if fill:
        info["method"] = "mediapipe21_anchored_to_H_wrist_cam+orient_forearm+prior_fill"

    # 写回 hand npz（保留原字段）
    data = {k2: hd[k2] for k2 in hd.files}
    data["hand3d_cam"] = out.astype(np.float32)
    data["interpolated"] = interp.astype(np.uint8)
    data["inferred"] = inf.astype(np.uint8)
    data["attach_info"] = np.str_(json.dumps(info, ensure_ascii=False))
    np.savez_compressed(out_path, **data)

    if verbose:
        print("  %s  检出 %d/%d  插值 %d/%d  推测补全 %d/%d"
              % (os.path.basename(out_path), det[:, 0].sum(), det[:, 1].sum(),
                 interp[:, 0].sum(), interp[:, 1].sum(),
                 fnote["filled_frames"][0], fnote["filled_frames"][1]))
    return info


def build_prior(hand_files):
    """全部段的检出帧均值手形（2,21,3），给「整段没检出」的兜底用。"""
    acc = [[], []]
    for p in hand_files:
        hd = np.load(p, allow_pickle=True)
        w = np.asarray(hd["hand3d_rel"], np.float64)
        det = np.asarray(hd["detected"], bool)
        for k in range(2):
            for f in np.where(det[:, k])[0]:
                acc[k].append(w[f, k] - w[f, k, 0:1, :])
    mean = np.zeros((2, 21, 3))
    for k in range(2):
        if acc[k]:
            mean[k] = np.stack(acc[k]).mean(axis=0)
    return mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="H 档 npz")
    ap.add_argument("--hand", required=True, help="hum40_hand.py 的输出")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pnp", default="", help="已不需要（锚定改相机系）；保留参数兼容旧命令")
    ap.add_argument("--no-fill", action="store_true", help="不补推测帧（旧行为）")
    ap.add_argument("--no-orient", action="store_true", help="不做前臂朝向扶正（诊断用）")
    ap.add_argument("--prior", default="", help="全局均值手形 JSON（build_prior 落盘的）")
    a = ap.parse_args()
    pm = None
    if a.prior and os.path.exists(a.prior):
        pm = np.asarray(json.load(open(a.prior, encoding="utf-8"))["mean"], np.float64)
    attach(a.npz, a.hand, a.out, pnp_path=None, fill=not a.no_fill,
           orient=not a.no_orient, prior_mean=pm)


if __name__ == "__main__":
    main()
