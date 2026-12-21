# -*- coding: utf-8 -*-
"""racket45 · 按握拍方式把球拍"锁"在手上（纯几何，不训练、不需要任何额外输入）。

用户 11-12 给的规则（原话要点）：
  - 先认出拿拍子的是哪只手（大概率右手），再认横板还是直板；
  - 横板：拍柄放在中指、无名指、小指之间（被这三指握住），虎口顶住拍柄的另一侧，
          食指那一条线贴住拍面——这两处紧贴，就把拍面锁死；
  - 直板：拍柄穿过虎口（抵住），拍面紧贴中指、无名指、小指。

做法：
  1. 输入 hand43 的结果（<DATA_ROOT>/_claude_手部诊断\\out\\hand43_<段>.npz）：
     每帧整手朝向 mano_R0、手指姿态 mano_theta、手的大小 mano_scale、相机系 21 点。
  2. 认持拍手（按视频合并同一个人的几段）：腕速 RMS 之比 + "食指伸、其余三指握紧"的手形 + 右手先验。
  3. 认横板/直板：横板的标志是食指明显比中/无名/小指伸得直；直板是拇指和食指一起弯成钩。
     这个区分在 70-180 像素的手上证据很弱，先验偏横板；报告里写出证据和把握。
  4. 在"手自己的坐标系"里，用该段握拍手的中位手形，按上面的规则搭出拍子相对手的刚性变换；
     之后每一帧：拍子 = 手的朝向 × 这个固定变换（整段不变，所以拍子不会相对手乱跳）。
  5. 检查：手的网格有没有穿进拍子、拍头速度合不合理。

左手：hand43 里左手是先镜像成右手算的（mano_R0/theta 是右手约定）。这里同样在右手约定下搭拍子，
最后把相机系结果的 x 取反镜像回去（和 hand43 的 _mirror 一致）。

用法：
  python analysis/racket45_grip.py --self-test
  python analysis/racket45_grip.py                 # 13 段，输出 out/racket45_<段>.npz + racket45_判定.csv
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand43_mano as HM  # noqa: E402
from hand43_mano import unit  # noqa: E402

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
H_DIR = os.path.join(DATA, "_wb_040", "npz")
H43_DIR = os.path.join(DATA, "_claude_手部诊断", "out")
OUT = os.path.join(DATA, "_claude_手部诊断", "racket")

# 球拍尺寸（米）。ITTF 不限底板大小；这是常见成品拍的典型值
RK = dict(
    blade_h=0.158, blade_w=0.152,       # 拍面高（沿拍柄方向）× 宽
    blade_t=0.016,                      # 底板 + 两面胶皮总厚
    handle_len_shake=0.100, handle_len_pen=0.080,
    handle_w=0.028, handle_t=0.023,     # 拍柄宽 × 厚（横板直柄/葫芦柄的中段）
    shoulder=0.012,                     # 拍面和拍柄重叠的"肩"
)
FINGER_R = 0.009                        # 手指半径（MANO 关节在骨中心，皮肤离骨中心约 8-10 mm）
PALM_HALF = 0.015                       # 手掌半厚（MANO 实测：掌指关节处掌侧皮肤离关节 11-14 mm，掌心 16 mm）

CFG = dict(
    prior_right=1.0,        # 右手先验（对数几率）
    min_conf=0.70,          # 持拍手把握低于它就按右手处理，报告里把握写成负数表示"不确定、用了先验"
    w_speed=2.5,            # 腕速 RMS 比的对数，每 1 份的权重
    w_curl=1.0 / 20.0,      # "中/无名/小指平均弯曲 − 食指弯曲" 每 20° 算 1 份
    prior_shake=1.5,        # 横板先验（对数几率）
    # 握法的动作判据（11-13，同日第二版）：hand43 握拍手的两个腕角，观测帧中位，按视频合并。
    #   ① 前臂旋后（手心往上翻）：传统直板反手推挡用正手面，前臂要明显旋后（李浩 2009，二手引用）。
    #   ② 桡尺偏：直板横打（反手用反面）靠桡偏（往拇指侧）、横板反手是尺偏（往小指侧）（沈 2012 的击球时刻对比）。
    # 用户确认的 6 个视频（hand43 11-13 按噪声定平滑后的值）：
    #   直板 v66 旋后 +37 / 桡尺偏 +2，v70 +72 / +6，v71 −4 / +1（v71 用户更正为直板：旋后和横板一样，靠②分开——像直板横打）
    #   横板 v72 −1 / −6，v73 −13 / −18，v74 −16 / −22
    # **阈值是看了这 6 个视频后定的，只有 3 个直板的人**：v71(+1) 和 v72(−6) 只差 7°，中间留"不确定"区不硬判。
    # 第一版只用①时 13/13 段"全对"，用户一更正 v71 就破了——干净的缺口多半是样本少，新视频来了要回头复核。
    # 单段看更乱（v72_459_550 横板却旋后 +83 / 桡偏 +12），所以只按视频合并判，不按段判。
    pen_twist=25.0,         # ① ≥ 这个判直板（传统直板）
    pen_dev=-1.0,           # ② 旋后不够时：桡尺偏 ≥ 这个判直板（直板横打）
    shake_twist=10.0,       # 横板要两条都满足：旋后 ≤ 这个
    shake_dev=-10.0,        #                    且桡尺偏 ≤ 这个；其余算"不确定"，按横板先验
    w_shake=1.0 / 15.0,
)


# ---------------------------------------------------------------- 手形指标
def finger_curls(J):
    """21 点（OpenPose 顺序）→ 五指弯曲角（三个关节夹角之和，度）。"""
    out = []
    for f in range(5):
        idx = [0] + [1 + 4 * f + i for i in range(4)]
        a = 0.0
        for i in range(1, 4):
            v1 = J[idx[i]] - J[idx[i - 1]]
            v2 = J[idx[i + 1]] - J[idx[i]]
            a += np.degrees(np.arccos(np.clip(np.dot(unit(v1), unit(v2)), -1, 1)))
        out.append(a)
    return np.array(out)


def template_joints(mano, theta, scale):
    """右手约定、整手朝向为单位阵时的 21 点（腕原点，米）。"""
    _, j = mano.forward(mano.Rs_of(np.eye(3), theta), scale=scale, verts=False)
    return j


# ---------------------------------------------------------------- 拍子模型（拍子自己的坐标系）
def racket_outline(kind, n=36):
    """拍子坐标系：原点在肩（拍面和拍柄交界的中心），y 沿拍柄指向拍头，z = 正手面法向，x = y×z。
    返回 dict：blade (n,3) 拍面轮廓（中面）、handle (2,3) 拍柄两端、blade_center (3,)。"""
    hb, wb = RK["blade_h"], RK["blade_w"]
    cy = hb / 2.0 - RK["shoulder"]
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    blade = np.stack([0.5 * wb * np.sin(t), cy + 0.5 * hb * np.cos(t), np.zeros(n)], 1)
    L = RK["handle_len_shake"] if kind == "shake" else RK["handle_len_pen"]
    handle = np.array([[0.0, -L, 0.0], [0.0, 0.0, 0.0]])
    return dict(blade=blade, handle=handle, blade_center=np.array([0.0, cy, 0.0]))


# ---------------------------------------------------------------- 按握法搭"拍子→手"的刚性变换
def _frame(y, z):
    y = unit(y)
    z = unit(z - np.dot(z, y) * y)
    return np.stack([np.cross(y, z), y, z], 1)


def grip_initial(J, n_palm, kind):
    """按握法给一个初值（之后由 refine 用"贴住 + 不穿模"细调）。"""
    s_ht = RK["handle_t"] / 2.0
    W = 0.5 * (J[2] + J[5])                                   # 虎口：拇指根和食指根之间
    if kind == "shake":
        # 横板：拍柄斜着躺在手掌里，从小鱼际（小指侧靠腕）到虎口；中/无名/小指绕过来握住它
        P_hyp = J[0] + 0.3 * (J[17] - J[0]) + n_palm * (PALM_HALF + s_ht)
        P_web = W + n_palm * (0.5 * PALM_HALF + s_ht)
        a = unit(P_web - P_hyp)                               # 拍柄轴，指向拍头
        o = P_web + a * 0.010                                 # 肩：刚出虎口
        d_i = unit(J[7] - J[5])                               # 食指线
        z = np.cross(a, d_i)
        if np.linalg.norm(z) < 0.25:
            z = n_palm - np.dot(n_palm, a) * a
        z = unit(z)
        if np.dot(J[4] - J[6], z) < 0:                        # 正手面（+z）朝拇指那侧，食指在反手面
            z = -z
        R = _frame(a, z)
        off = np.dot(0.5 * (J[5] + J[7]) - o, R[:, 2]) + (FINGER_R + RK["blade_t"] / 2.0)
        o = o + R[:, 2] * off                                 # 让食指线正好贴在反手面上
    else:
        # 直板：拍柄穿过虎口；拍面背面贴住中/无名/小指远节
        Q = np.asarray([0.5 * (J[11] + J[12]), 0.5 * (J[15] + J[16]), 0.5 * (J[19] + J[20])])
        Qc = Q.mean(0)
        Wc = W + n_palm * PALM_HALF * 0.5
        a = unit(Qc - Wc)
        line = unit(Q[0] - Q[2])
        z = np.cross(line, a)
        z = unit(z) if np.linalg.norm(z) > 0.2 else unit(n_palm - np.dot(n_palm, a) * a)
        if np.dot(Qc - (Wc + a * 0.05), z) > 0:               # 三指在反手面一侧
            z = -z
        R = _frame(a, z)
        o = Wc + a * 0.005
        off = np.dot(Qc - o, R[:, 2]) + (FINGER_R + RK["blade_t"] / 2.0)
        o = o + R[:, 2] * off
    return R, o, dict(W=W)


def _solid_depth(P, kind, margin=0.0):
    """拍子坐标系里的点 → 落进拍面板 / 拍柄条里的深度（米，没进去为 0）。margin>0 时把实体加厚一点，留空隙。"""
    hb, wb = RK["blade_h"], RK["blade_w"]
    cy = hb / 2.0 - RK["shoulder"]
    r = np.sqrt((P[:, 0] / (wb / 2)) ** 2 + ((P[:, 1] - cy) / (hb / 2)) ** 2)
    in_plane = np.clip((1.0 - r) * min(hb, wb) / 2, 0.0, None)            # 离拍面边缘还有多远
    db = np.minimum(np.clip(RK["blade_t"] / 2 + margin - np.abs(P[:, 2]), 0.0, None), in_plane)
    L = RK["handle_len_shake"] if kind == "shake" else RK["handle_len_pen"]
    in_len = np.minimum(np.clip(P[:, 1] + L, 0.0, None), np.clip(-P[:, 1], 0.0, None))
    dh = np.minimum.reduce([np.clip(RK["handle_w"] / 2 + margin - np.abs(P[:, 0]), 0.0, None),
                            np.clip(RK["handle_t"] / 2 + margin - np.abs(P[:, 2]), 0.0, None), in_len])
    return np.maximum(db, dh)


def _dist_to_axis(X, o, R, kind):
    """点到拍柄轴线段的距离（米）。"""
    L = RK["handle_len_shake"] if kind == "shake" else RK["handle_len_pen"]
    P = (X - o) @ R
    yy = np.clip(P[:, 1], -L, 0.0)
    return np.sqrt(P[:, 0] ** 2 + (P[:, 1] - yy) ** 2 + P[:, 2] ** 2)


def _starts(J, n_palm, kind):
    """多个初值：拍柄在掌面里斜多少（相对手长轴）× 拍面绕拍柄转多少。"""
    R0, o0, info = grip_initial(J, n_palm, kind)
    out = [(R0, o0)]
    p = unit(J[9] - J[0])
    q = unit(np.cross(p, n_palm))                             # 掌面内、垂直手长轴（右手：指向拇指侧或小指侧都行）
    if np.dot(J[2] - J[0], q) < 0:
        q = -q                                                # 统一成指向拇指侧
    W = info["W"]
    s_ht = RK["handle_t"] / 2.0
    for ang in ((30, 45, 60, 75) if kind == "shake" else (60, 80, 100)):
        a = unit(np.cos(np.radians(ang)) * p + np.sin(np.radians(ang)) * q)
        for roll in (-35, 0, 35):
            z0 = n_palm - np.dot(n_palm, a) * a
            Rr = HM.exp_so3(a * np.radians(roll)) @ _frame(a, z0)
            if kind == "shake":
                o = W + n_palm * (0.5 * PALM_HALF + s_ht) - a * 0.005          # 11-13：拍肩就在虎口（原来起点在虎口外 1 cm）
            else:
                o = W + n_palm * 0.5 * PALM_HALF + a * 0.005
            out.append((Rr, o))
    return out, info


def grip_transform(J, n_palm, kind, V=None, refine=True):
    """返回 (R, o, info)：拍子坐标系到手坐标系（右手约定、腕原点）的旋转和肩的位置。
    refine：从多个起点出发，各自找"该贴的地方贴住、手不穿进拍子"的姿态（6 个自由度最小二乘），取代价最小的。"""
    R0, o0, info = grip_initial(J, n_palm, kind)
    if not refine or V is None:
        return R0, o0, info
    from scipy.optimize import least_squares
    s_ht = RK["handle_t"] / 2.0
    s_h = 0.5 * (RK["handle_t"] + RK["handle_w"]) / 2.0
    face = FINGER_R + RK["blade_t"] / 2.0
    W = info["W"]
    p_axis = unit(J[9] - J[0])
    if kind == "shake":
        back_pts = np.asarray([0.5 * (J[5] + J[6]), J[6], 0.5 * (J[6] + J[7])])     # 食指贴反手面
        front_pts = np.asarray([J[3], 0.5 * (J[3] + J[4])])                          # 拇指搭正手面
        wrap_pts = np.asarray([0.5 * (J[10] + J[11]), 0.5 * (J[14] + J[15]), 0.5 * (J[18] + J[19])])  # 三指握柄
    else:
        back_pts = np.asarray([0.5 * (J[11] + J[12]), 0.5 * (J[15] + J[16]), 0.5 * (J[19] + J[20])])  # 三指贴背面
        front_pts = np.asarray([J[4], J[8]])                                         # 拇指、食指钩在正手面
        wrap_pts = np.zeros((0, 3))

    best = None
    starts, _ = _starts(J, n_palm, kind)
    for Rs0, os0 in starts:
        def pose(x, Rs0=Rs0, os0=os0):
            return HM.exp_so3(x[:3]) @ Rs0, os0 + x[3:]

        def res(x, pose=pose):
            Rr, oo = pose(x)
            P = (V - oo) @ Rr
            r_pen = 300.0 * _solid_depth(P, kind, margin=0.002)               # 穿模
            r_back = 60.0 * (((back_pts - oo) @ Rr)[:, 2] + face)             # 反手面一侧贴住
            r_front = 20.0 * (((front_pts - oo) @ Rr)[:, 2] - face)           # 正手面一侧贴住（软）
            r_web = 60.0 * (_dist_to_axis(W[None], oo, Rr, kind) - (s_h + 0.5 * FINGER_R))   # 虎口顶住拍柄
            r_wrap = 30.0 * (_dist_to_axis(wrap_pts, oo, Rr, kind) - (s_h + FINGER_R)) if len(wrap_pts) else np.zeros(0)
            yy = ((np.r_[back_pts, front_pts] - oo) @ Rr)[:, 1]                # 贴的地方要在拍面/肩附近
            r_y = 30.0 * np.clip(-0.010 - yy, 0, None) + 30.0 * np.clip(yy - 0.10, 0, None)
            r_dir = np.atleast_1d(5.0 * np.clip(0.2 - np.dot(Rr[:, 1], p_axis), 0, None))   # 拍头朝手的远端
            return np.concatenate([r_pen, r_back, r_front, r_web, r_wrap, r_y, r_dir, 0.5 * x[3:]])

        sol = least_squares(res, np.zeros(6), diff_step=1e-4, max_nfev=300)
        if best is None or sol.cost < best[0]:
            Rr, oo = pose(sol.x)
            best = (sol.cost, Rr, oo)
    cost, Rr, oo = best
    info = dict(info, refine_cost=float(cost), refine_rot_deg=float(np.degrees(np.linalg.norm(HM.log_so3(R0.T @ Rr)))),
                refine_shift_mm=float(np.linalg.norm(oo - o0) * 1000))
    return Rr, oo, info


# ---------------------------------------------------------------- 手指让位：在观测到的握拍手形上微调弯曲，给拍柄让出位置
# 只靠挪拍子不够：视频里估出来的握拍手常常攥成实心拳头（三指弯曲 140° 以上），拍柄放不进去，必然穿模。
# 这里把手指当成"观测手形 + 每个关节沿屈曲方向的小修正（±30°）"，和拍子的 6 个自由度一起求。
FLEX_J = [(1, 2, 3), (4, 5, 6), (10, 11, 12), (7, 8, 9), (13, 14, 15)]   # 食/中/无名/小/拇 的三个关节（MANO 编号）


def _flex_axes(mano):
    rest, n = mano.rest, mano.n_rest
    out = []
    for js in FLEX_J:
        d = unit(rest[js[1]] - rest[js[0]])
        out.append(unit(np.cross(d, n)))
    return out


def theta_with_flex(mano, theta_obs, dflex_deg, axes):
    Rs = list(HM.exp_so3(np.asarray(theta_obs).reshape(15, 3)))
    Rs = [np.eye(3)] + Rs
    k = 0
    for f, js in enumerate(FLEX_J):
        for j in js:
            Rs[j] = HM.exp_so3(axes[f] * np.radians(dflex_deg[k])) @ Rs[j]
            k += 1
    return mano.theta_of(np.stack(Rs))


def fit_grip(mano, theta_obs, scale, kind, n_starts_keep=3):
    """观测握拍手形 → (新手形 theta, 拍子→手 R, o, 报告)。手系：右手约定、腕原点、乘过 scale。"""
    from scipy.optimize import least_squares
    axes = _flex_axes(mano)
    J0 = template_joints(mano, theta_obs, scale)
    V0, _ = mano.forward(mano.Rs_of(np.eye(3), theta_obs), scale=scale, verts=True)
    s_h = 0.5 * (RK["handle_t"] + RK["handle_w"]) / 2.0
    face = FINGER_R + RK["blade_t"] / 2.0
    p_axis = unit(J0[9] - J0[0])
    n_palm = mano.n_rest                                               # 掌心朝向（模板系，手指让位不改它）

    def residuals(Rr, oo, J, V, x_f):
        P = lambda X: (np.atleast_2d(X) - oo) @ Rr
        W = 0.5 * (J[2] + J[5])
        out = [300.0 * _solid_depth(P(V), kind, margin=0.0015)]
        # 虎口顶住拍柄。直板加重到 90（120 时合成自检穿模 6.3 mm、手指改 13°，过头）：用户的直板规则第一条就是"拍柄穿过虎口（抵住）"（11-13：v71_0_89 按 60 拟合虎口离柄轴 36 mm，
        # 其余直板 16-30 mm——拇指/食指钩正手面那条软约束把拍柄拽离了虎口）
        out.append((60.0 if kind == "shake" else 90.0) * (_dist_to_axis(W[None], oo, Rr, kind) - (s_h + 0.5 * FINGER_R)))
        if kind == "shake":
            wrap = np.asarray([0.5 * (J[a] + J[b]) for a, b in ((10, 11), (14, 15), (18, 19))])
            out.append(30.0 * (_dist_to_axis(wrap, oo, Rr, kind) - (s_h + FINGER_R)))
            back = np.asarray([0.5 * (J[5] + J[6]), J[6], 0.5 * (J[6] + J[7]), J[7]])
            front = np.asarray([J[3], 0.5 * (J[3] + J[4])])
            # 用户 11-13 按横拍标准握法纠正：「拍面需要被食指覆盖住……紧贴着虎口，拍柄往手心抵一点，整个拍子下滑一点，
            # 让拍面的边缘也离虎口比较近」。原来的拟合只要求食指贴"反手面那一侧的平面"，没要求落在拍面上——
            # 解就把拍面整个推到虎口外面，食指只搭在拍柄上（13 段里横板全是这样）。
            # ① 食指中节、末节落在拍面轮廓里（不是拍柄上方的空处）
            pi = P(np.asarray([J[6], 0.5 * (J[6] + J[7]), J[7]]))
            rr = np.sqrt((pi[:, 0] / (RK["blade_w"] / 2)) ** 2 + ((pi[:, 1] - (RK["blade_h"] / 2 - RK["shoulder"])) / (RK["blade_h"] / 2)) ** 2)
            # 第二轮（真视频上食指只贴着拍面下沿走、离拍肩 −8～+11 mm）：要求中节、末节离拍肩 ≥12 mm、在轮廓 0.88 以内，权重加到 60
            out.append(60.0 * np.clip(rr - 0.88, 0, None) * RK["blade_h"] / 2)
            out.append(60.0 * np.clip(np.array([0.005, 0.012, 0.012]) - pi[:, 1], 0, None))
            # ② 虎口贴在拍肩（拍柄和拍面交界）：沿拍柄方向离拍肩 −15～+5 mm
            yw = P(W)[0, 1]
            out.append(np.atleast_1d(60.0 * (np.clip(-0.015 - yw, 0, None) + np.clip(yw - 0.005, 0, None))))
            # ③ 拍柄往手心抵：小鱼际和掌心中部离柄轴不超过 掌半厚+柄半厚+4 mm
            palm = np.asarray([J[0] + 0.3 * (J[17] - J[0]), (J[0] + J[9] + J[13]) / 3.0])
            out.append(30.0 * np.clip(_dist_to_axis(palm, oo, Rr, kind) - (PALM_HALF + s_h + 0.004), 0, None))
            # ④ 拇指搭在正手面靠拍肩处
            yt = P(front)[:, 1]
            out.append(30.0 * np.clip(-0.015 - yt, 0, None) + 30.0 * np.clip(yt - 0.05, 0, None))
            # ⑤ 拍柄斜着横过手掌（小鱼际 → 虎口），和手长轴约 45-65°；加了①-④后有两段滑成"拍柄顺着手指"（23-25°），不是横拍握法
            ang = np.arccos(np.clip(np.dot(Rr[:, 1], p_axis), -1.0, 1.0))
            out.append(np.atleast_1d(10.0 * (np.clip(np.radians(35.0) - ang, 0, None) + np.clip(ang - np.radians(75.0), 0, None))))
        else:
            back = np.asarray([0.5 * (J[11] + J[12]), 0.5 * (J[15] + J[16]), 0.5 * (J[19] + J[20])])
            front = np.asarray([J[4], J[8]])
            yy = P(np.r_[back, front])[:, 1]
            out.append(30.0 * np.clip(-0.010 - yy, 0, None) + 30.0 * np.clip(yy - 0.10, 0, None))
        out.append(60.0 * (P(back)[:, 2] + face))
        out.append(20.0 * (P(front)[:, 2] - face))
        out.append(np.atleast_1d(5.0 * np.clip(0.2 - np.dot(Rr[:, 1], p_axis), 0, None)))
        # 正手面朝掌心一侧（横板、直板都是）。11-13 加：多起点里偶尔收敛到"整只拍子翻过来"的镜像解——
        # 贴合、穿模代价差不多，但正手面朝手背（v71_407 直板 +0.79、v74_1034 横板 +0.44，其余 11 段 −0.65～−0.96）。
        # 直板依据：拇指、食指在正手面钳住拍柄，中/无名/小指弯曲、指背托住反手面 → 反手面法向指向手（手背向），正手面朝掌心向。
        out.append(np.atleast_1d(20.0 * np.clip(np.dot(Rr[:, 2], n_palm) - 0.3, None, 0)))
        out.append(0.02 * x_f)                                          # 手指每改 10° 记 0.2
        return np.concatenate([np.atleast_1d(r).ravel() for r in out])

    # 第一轮：手指不动，多起点只摆拍子
    starts, info = _starts(J0, mano.n_rest, kind)
    cands = []
    for Rs0, os0 in starts:
        f = lambda x, Rs0=Rs0, os0=os0: residuals(HM.exp_so3(x[:3]) @ Rs0, os0 + x[3:6], J0, V0, np.zeros(1))
        sol = least_squares(f, np.zeros(6), diff_step=1e-4, max_nfev=200)
        cands.append((sol.cost, HM.exp_so3(sol.x[:3]) @ Rs0, os0 + sol.x[3:6]))
    cands.sort(key=lambda c: c[0])
    # 第二轮：最好的几个起点上，手指和拍子一起微调
    best = None
    nf = 3 * len(FLEX_J)
    for _, Rs0, os0 in cands[:n_starts_keep]:
        def f2(x, Rs0=Rs0, os0=os0):
            th = theta_with_flex(mano, theta_obs, x[:nf], axes)
            V, J = mano.forward(mano.Rs_of(np.eye(3), th), scale=scale, verts=True)
            return residuals(HM.exp_so3(x[nf:nf + 3]) @ Rs0, os0 + x[nf + 3:nf + 6], J, V, x[:nf])
        lb = np.r_[np.full(nf, -30.0), np.full(3, -1.0), np.full(3, -0.05)]
        if kind == "shake":
            # 横板食指要自然伸直压在拍面上（标准握法）。视频估出来的握拍手食指常是弯的（被拍子挡住、看不清，基本是猜的），
            # ±30° 拉不直——13 段里好几段顶到 30° 上限、食指只能沿拍面下沿走。负号 = 伸直；放到 −45°。
            lb[0:3] = -45.0
        ub = np.r_[np.full(nf, 30.0), np.full(3, 1.0), np.full(3, 0.05)]
        sol = least_squares(f2, np.zeros(nf + 6), bounds=(lb, ub), diff_step=1e-3, max_nfev=300,
                            x_scale=np.r_[np.full(nf, 5.0), np.full(3, 0.1), np.full(3, 0.01)])
        if best is None or sol.cost < best[0]:
            best = (sol.cost, sol.x, Rs0, os0)
    cost, x, Rs0, os0 = best
    th = theta_with_flex(mano, theta_obs, x[:nf], axes)
    Rr = HM.exp_so3(x[nf:nf + 3]) @ Rs0
    oo = os0 + x[nf + 3:nf + 6]
    V, J = mano.forward(mano.Rs_of(np.eye(3), th), scale=scale, verts=True)
    frac, dep = penetration(V, Rr, oo, kind)
    W = 0.5 * (J[2] + J[5])
    rep = dict(cost=round(float(cost), 3), 穿模顶点比例=round(frac, 4), 最深穿入_mm=round(dep * 1000, 1),
               手指最大改动_度=round(float(np.abs(x[:nf]).max()), 1), 手指平均改动_度=round(float(np.abs(x[:nf]).mean()), 1),
               虎口到柄轴_mm=round(float(_dist_to_axis(W[None], oo, Rr, kind)[0] * 1000), 1),
               拍柄与手长轴夹角_度=round(float(np.degrees(np.arccos(np.clip(np.dot(Rr[:, 1], p_axis), -1, 1)))), 1),
               弯曲_拇食中无名小=[int(round(c)) for c in finger_curls(J)])
    return th, Rr, oo, rep


def penetration(V, R, o, kind):
    """手网格顶点 V（手坐标系）落进拍子实体里的比例（拍面板 + 拍柄方条），以及最深穿入（米）。"""
    P = (V - o) @ R                                           # 拍子坐标系
    hb, wb = RK["blade_h"], RK["blade_w"]
    cy = hb / 2.0 - RK["shoulder"]
    r = np.sqrt((P[:, 0] / (wb / 2)) ** 2 + ((P[:, 1] - cy) / (hb / 2)) ** 2)
    inside_blade = (r < 1.0) & (np.abs(P[:, 2]) < RK["blade_t"] / 2)
    L = RK["handle_len_shake"] if kind == "shake" else RK["handle_len_pen"]
    inside_handle = (P[:, 1] > -L) & (P[:, 1] < 0) & (np.abs(P[:, 0]) < RK["handle_w"] / 2) & (np.abs(P[:, 2]) < RK["handle_t"] / 2)
    # 深度 = 离实体表面最近的距离（厚度方向和拍面边缘方向取小的）。11-13 改：原来只按厚度方向量，
    # 掠过拍面边缘 0.1 mm 的点也报成 6-8 mm 深（横板虎口贴拍肩后，中指末节擦过拍面下沿就是这样）。
    depth_b = np.where(inside_blade, np.minimum(RK["blade_t"] / 2 - np.abs(P[:, 2]), (1.0 - r) * min(hb, wb) / 2), 0.0)
    depth_h = np.where(inside_handle, np.minimum.reduce([RK["handle_w"] / 2 - np.abs(P[:, 0]), RK["handle_t"] / 2 - np.abs(P[:, 2]),
                                                          P[:, 1] + L, -P[:, 1]]), 0.0)
    return float((inside_blade | inside_handle).mean()), float(max(depth_b.max(), depth_h.max()))


# ---------------------------------------------------------------- 一段
def _mirror(x):
    y = np.array(x, np.float64)
    y[..., 0] *= -1.0
    return y


def load(name):
    d = np.load(os.path.join(H43_DIR, "hand43_%s.npz" % name), allow_pickle=True)
    H = np.load(os.path.join(H_DIR, name + ".npz"), allow_pickle=True)
    return d, H["joints_cam"].astype(np.float64), float(H["fps"])


def hand_evidence(mano, d, X, fps):
    """每只手：腕速 RMS、五指弯曲（段中位手形）。"""
    ev = []
    for k in (0, 1):
        th = np.median(d["mano_theta"][:, k], 0)
        J = template_joints(mano, th, float(d["mano_scale"][k]))
        c = finger_curls(J)
        v = np.linalg.norm(np.diff(X[:, 9 + k], axis=0), axis=1) * fps
        v = v[v < 12.0]
        ev.append(dict(rms=float(np.sqrt((v ** 2).mean())) if len(v) else 0.0, curls=c,
                       shake_sig=float(c[2:].mean() - c[1]), n=len(X)))
    return ev


def decide(evs, cfg=CFG):
    """evs：同一个人的若干段，每段 [左, 右] 的证据。返回 (持拍手 0/1, 把握, 握法, 把握, 明细)。"""
    lo = cfg["prior_right"]
    for ev in evs:
        w = min(ev[0]["n"], 200) / 100.0                       # 帧多的段权重大一点（封顶）
        if ev[0]["rms"] > 0 and ev[1]["rms"] > 0:
            lo += w * cfg["w_speed"] * np.log(ev[1]["rms"] / ev[0]["rms"])
        lo += w * cfg["w_curl"] * (ev[1]["shake_sig"] - ev[0]["shake_sig"])
    hand = 1 if lo >= 0 else 0
    p_hand = 1.0 / (1.0 + np.exp(-abs(lo)))
    if p_hand < cfg["min_conf"]:                                  # 证据太弱：听先验（右手），并标"不确定"
        hand, p_hand = 1, -p_hand
    ls = cfg["prior_shake"]
    for ev in evs:
        w = min(ev[hand]["n"], 200) / 100.0
        c = ev[hand]["curls"]
        # 横板：食指伸直、其余三指握紧（shake_sig 大）；直板：拇指、食指都弯成钩（拇指弯曲大且食指不比其他指直）
        ls += w * cfg["w_shake"] * (ev[hand]["shake_sig"] - 0.5 * max(c[0] - 70.0, 0.0))
    grip = "shake" if ls >= 0 else "pen"
    p_grip = 1.0 / (1.0 + np.exp(-abs(ls)))
    return hand, p_hand, grip, p_grip, dict(logodds_right=round(float(lo), 2), logodds_shake=round(float(ls), 2))


def place_clip(mano, name, hand, grip):
    d, X, fps = load(name)
    T = X.shape[0]
    k = hand
    th_obs = np.median(d["mano_theta"][:, k], 0)
    sc = float(d["mano_scale"][k])
    # 用户 11-13：直板不再拿视频里猜的手指硬套，用一只按标准握法摆好的"标准直板手"（用户在握拍调整台自己调，
    # racket45_tuner.py），每一帧只按视频里手的朝向转它。还没调过就照旧拟合。
    # 11-14：横板同理。每段各自拟合出来的装法互相对不上——同一个人不同段，红面和手心的夹角从 3° 到 55°，
    # 拍柄和手指方向的夹角从 34° 到 61°（v73_13_201 / v74_1034 最离谱）；前挥时拍面正对运动方向的程度只有 0.2-0.3
    # （v73 要再绕拍柄转 +50° 才对、v74 要转 −30°，方向相反 = 拟合的随机误差，不是固定偏差）。
    # 调整台里有用户**已确认**的标准横板手就统一用它；没确认过就照旧每段拟合。
    import racket45_tuner as RT
    tuned = RT.load_tuned(grip, mano) if grip in ("pen", "shake") else None
    V_tpl = J_tpl = None
    if tuned is not None:
        th, R_rh, o1, g = tuned
        o_rh = o1 * sc                                                # 标准手是 scale=1 摆的，按这一段的手大小放缩
        # 11-14：调整台加了"掌弓"（小指、无名指的掌骨根转轴，用户：「手掌弯成弓」才够得到拍子）——MANO 的 45 维姿态表示不了，
        # 所以标准手的网格和关节直接用调整台的 forward_ext 出（掌弓为 0 时和 mano.forward 逐点相同）。
        if hasattr(RT, "forward_ext") and "q" in g:
            Vt, Jt = RT.forward_ext(mano, g["q"], scale=sc)
        else:
            Vt, Jt = mano.forward(mano.Rs_of(np.eye(3), th), scale=sc, verts=True)
        V_tpl, J_tpl = Vt, Jt
        frac, dep = penetration(Vt, R_rh, o_rh, grip)
        Wt = 0.5 * (Jt[2] + Jt[5])
        rep = dict(cost=float("nan"), 穿模顶点比例=round(frac, 4), 最深穿入_mm=round(dep * 1000, 1),
                   手指最大改动_度=float("nan"), 手指平均改动_度=float("nan"),
                   虎口到柄轴_mm=round(float(_dist_to_axis(Wt[None], o_rh, R_rh, grip)[0] * 1000), 1),
                   拍柄与手长轴夹角_度=round(float(np.degrees(np.arccos(np.clip(np.dot(R_rh[:, 1], unit(Jt[9] - Jt[0])), -1, 1)))), 1),
                   弯曲_拇食中无名小=[int(round(c)) for c in finger_curls(Jt)],
                   手形来源="用户在握拍调整台调的标准%s手（%s）" % ("直板" if grip == "pen" else "横板",
                                                         g.get("confirmed_at") or g.get("updated", "")))
    else:
        th, R_rh, o_rh, rep = fit_grip(mano, th_obs, sc, grip)      # 手指让位 + 拍子按握法贴住
        rep["手形来源"] = "视频估的握拍手 + 按握法微调手指"
    geo = racket_outline(grip)
    R0 = d["mano_R0"][:, k].astype(np.float64)                        # 右手约定
    wr = X[:, 9 + k]
    wr_r = _mirror(wr) if k == 0 else wr                              # 右手约定下的腕位置
    if V_tpl is not None:
        V_r, J_r = V_tpl, J_tpl                                       # 标准手（可能带掌弓）
    else:
        V_r, J_r = mano.forward(mano.Rs_of(np.eye(3), th), scale=sc, verts=True)
    blade = np.zeros((T, len(geo["blade"]), 3))
    handle = np.zeros((T, 2, 3))
    center = np.zeros((T, 3))
    normal = np.zeros((T, 3))
    hand_j = np.zeros((T, 21, 3))
    hand_v = np.zeros((T, 778, 3), np.float32)
    for t in range(T):
        Rt = R0[t] @ R_rh                                             # 拍子 → 相机（右手约定）
        ot = wr_r[t] + R0[t] @ o_rh
        b = geo["blade"] @ Rt.T + ot
        h = geo["handle"] @ Rt.T + ot
        c = Rt @ geo["blade_center"] + ot
        nz = Rt[:, 2]
        hj = J_r @ R0[t].T + wr_r[t]
        hv = V_r @ R0[t].T + wr_r[t]
        if k == 0:                                                    # 镜像回真实左手
            b, h, c, hj, hv = _mirror(b), _mirror(h), _mirror(c), _mirror(hj), _mirror(hv)
            nz = _mirror(nz)                                          # 正手面法向跟着镜像（镜像后仍指向拇指那一面）
        blade[t], handle[t], center[t], normal[t], hand_j[t], hand_v[t] = b, h, c, nz, hj, hv
    v = np.linalg.norm(np.diff(center, axis=0), axis=1) * fps
    return dict(name=name, hand=k, grip=grip, blade=blade, handle=handle, center=center, normal=normal,
                speed=v, rep=rep, theta=th, R_rh=R_rh, o_rh=o_rh, src=d["src"][:, k], hand_j=hand_j, hand_v=hand_v,
                grip_verts=V_r, grip_joints=J_r)


def grip_truth():
    r"""用户确认的持拍手/握法：<DATA_ROOT>/_claude_手部诊断/grip_truth.json（一处配置）。"""
    p = os.path.join(DATA, "_claude_手部诊断", "grip_truth.json")
    try:
        with open(p, encoding="utf-8") as f:
            return {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    except Exception:
        return {}


def auto_grip_by_twist(ds, hand, cfg=CFG):
    """按视频：握拍手（观测帧）的前臂旋后中位 + 桡尺偏中位 → 直板 / 横板 / 不确定。
    返回 (握法, 旋后中位, 观测帧数, 桡尺偏中位)。"""
    xs = [d["angles"][:, hand][d["src"][:, hand] == 0] for d in ds]
    x = np.concatenate(xs) if xs else np.zeros((0, 3))
    if len(x) < 30:
        return "unsure", float("nan"), len(x), float("nan")
    tw = float(np.median(x[:, 0]))
    dv = float(np.median(x[:, 2]))
    if tw >= cfg["pen_twist"] or dv >= cfg["pen_dev"]:
        return "pen", tw, len(x), dv
    if tw <= cfg["shake_twist"] and dv <= cfg["shake_dev"]:
        return "shake", tw, len(x), dv
    return "unsure", tw, len(x), dv


def main(only=""):
    mano = HM.Mano()
    names = sorted(os.path.basename(p)[7:-4] for p in glob.glob(os.path.join(H43_DIR, "hand43_H_*.npz")))
    if only:
        keys = [k.strip() for k in only.split(",") if k.strip()]
        names = [n for n in names if any(k in n for k in keys)]
    by_vid = {}
    for n in names:
        by_vid.setdefault(n.split("_")[2], []).append(n)   # H_hum40_v74_... → v74
    os.makedirs(OUT, exist_ok=True)
    truth = grip_truth()
    rows = []
    for vid, ns in sorted(by_vid.items()):
        evs, ds = [], []
        for n in ns:
            d, X, fps = load(n)
            evs.append(hand_evidence(mano, d, X, fps))
            ds.append(d)
        hand_a, ph, grip_old, pg_old, det = decide(evs)
        grip_a, tw, ntw, dv = auto_grip_by_twist(ds, hand_a)
        gt_vid = truth.get(vid, {})
        for n, ev in zip(ns, evs):
            # 11-13：grip_truth.json 里可以按段写（键 = "v71_0_89" 这样），段的设置优先于整个视频的
            gt = truth.get(n[8:], gt_vid)
            hand = {"left": 0, "right": 1}.get(gt.get("hand"), hand_a)
            grip = gt.get("grip") or (grip_a if grip_a != "unsure" else "shake")
            src_note = gt.get("source", "程序自动判断")
            r = place_clip(mano, n, hand, grip)
            np.savez_compressed(os.path.join(OUT, "racket45_%s.npz" % n),
                                blade=r["blade"].astype(np.float32), handle=r["handle"].astype(np.float32),
                                center=r["center"].astype(np.float32), normal=r["normal"].astype(np.float32),
                                hand=np.int8(hand), grip=np.str_(grip), src=r["src"],
                                grip_source=np.str_(src_note),
                                grip_auto=np.str_(grip_a), twist_med=np.float32(tw), dev_med=np.float32(dv),
                                hand_shape_source=np.str_(r["rep"].get("手形来源", "")),
                                grip_theta=r["theta"].astype(np.float32),                 # 握拍手让位后的手指（右手约定）
                                # 握拍手模板的网格和 21 点（右手约定、腕原点、已按手大小放缩，米）。直板标准手带掌弓时
                                # grip_theta 表示不全，页面（hum40_racket45_prep）以这一对为准
                                grip_verts=np.asarray(r["grip_verts"], np.float32),
                                grip_joints=np.asarray(r["grip_joints"], np.float32),
                                R_rh=r["R_rh"].astype(np.float32), o_rh=r["o_rh"].astype(np.float32),
                                hand3d_cam=r["hand_j"].astype(np.float32),               # 握拍手 21 点（相机系，真实手性）
                                note=np.str_("racket45：拍子按握法刚性锁在 hand43 的手上；blade=拍面中面轮廓(相机系米)，"
                                             "normal=正手面法向；grip_theta/R_rh/o_rh 是右手约定的手系量；"
                                             "grip=实际采用的握法（用户确认优先），grip_auto=动作判据自动判的"))
            np.save(os.path.join(OUT, "racket45_%s_handverts.npy" % n), r["hand_v"].astype(np.float16))
            sp = r["speed"]
            rep = r["rep"]
            G = {"shake": "横板", "pen": "直板", "unsure": "不确定"}
            rows.append(dict(视频=vid, 段=n[8:], 持拍手="左右"[hand], 持拍手_自动="左右"[hand_a], 把握_手=round(ph, 2),
                             采用握法=G[grip], 握法来源=src_note, 动作判据握法=G[grip_a],
                             前臂旋后中位_度=round(tw, 1) if np.isfinite(tw) else "",
                             桡尺偏中位_度=round(dv, 1) if np.isfinite(dv) else "", 观测帧数=ntw,
                             旧手形判据握法=G[grip_old], 旧手形判据把握=round(pg_old, 2),
                             穿模顶点比例=rep["穿模顶点比例"], 最深穿入_mm=rep["最深穿入_mm"],
                             手指平均改动_度=rep["手指平均改动_度"], 手指最大改动_度=rep["手指最大改动_度"],
                             手形来源=rep.get("手形来源", ""),
                             虎口到柄轴_mm=rep["虎口到柄轴_mm"], 拍柄与手长轴夹角_度=rep["拍柄与手长轴夹角_度"],
                             拍面中心速度_p95=round(float(np.percentile(sp, 95)), 1), 拍面中心速度_max=round(float(sp.max()), 1)))
            print("  %s %s 持拍手=%s 握法=%s(%s) 动作判据=%s(旋后中位 %+.0f° 桡尺偏 %+.0f°) 穿模 %.1f%%/%.1fmm 手指改 %.0f°"
                  % (vid, n[8:], "左右"[hand], G[grip], src_note, G[grip_a], tw, dv, rep["穿模顶点比例"] * 100,
                     rep["最深穿入_mm"], rep["手指平均改动_度"]), flush=True)
    # --only 单段补算时写旁边文件，不覆盖全量 racket45_判定.csv
    _csv = "racket45_判定_only.csv" if only else "racket45_判定.csv"
    with open(os.path.join(os.path.dirname(OUT), _csv), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agree = [r["动作判据握法"] == r["采用握法"] for r in rows if r["握法来源"] != "程序自动判断"]
    if agree:
        print("动作判据 vs 用户确认：%d/%d 段一致（阈值就是看这 6 个视频定的、只有 3 个直板的人，不能当验证通过）"
              % (sum(agree), len(agree)))
    return 0


# ---------------------------------------------------------------- 自检
def _self_test():
    ok = True
    mano = HM.Mano()

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))

    # 一个典型的"握拳但食指伸出"的手形（用 MANO 平均手形把三指再弯一点、食指伸直一点）
    th = mano.hands_mean.copy().reshape(15, 3)
    th[0:3] *= 0.3                      # MANO 关节 1-3 = 食指：伸直一些
    th[3:12] *= 1.6                     # 中/小/无名指：握紧一些
    th = th.reshape(45)
    J = template_joints(mano, th, 1.0)
    c = finger_curls(J)
    check("合成手形：食指比其余三指直（横板特征）", c[2:].mean() - c[1] > 20, "三指均 %.0f° vs 食指 %.0f°" % (c[2:].mean(), c[1]))
    for kind in ("shake", "pen"):
        th2, R, o, rep = fit_grip(mano, th, 1.0, kind)
        check("%s：拍子坐标系是正交右手系" % kind, np.abs(R.T @ R - np.eye(3)).max() < 1e-9 and np.linalg.det(R) > 0.999)
        check("%s：手指让位后手网格穿进拍子 < 1%%、最深 < 4 mm" % kind, rep["穿模顶点比例"] < 0.01 and rep["最深穿入_mm"] < 4.0,
              "%.1f%% / %.1f mm；手指平均改 %.0f°、最大 %.0f°" % (rep["穿模顶点比例"] * 100, rep["最深穿入_mm"],
                                                        rep["手指平均改动_度"], rep["手指最大改动_度"]))
        check("%s：手指改动不大（平均 < 10°）" % kind, rep["手指平均改动_度"] < 10.0)
        J2 = template_joints(mano, th2, 1.0)
        bc = R @ racket_outline(kind)["blade_center"] + o
        check("%s：拍面中心离腕比虎口远" % kind, np.linalg.norm(bc) > np.linalg.norm(0.5 * (J2[2] + J2[5])))
        check("%s：正手面朝掌心一侧（不是整只拍子翻过来的镜像解）" % kind, float(R[:, 2] @ mano.n_rest) > 0.3,
              "正手面法向·掌心向 = %+.2f" % float(R[:, 2] @ mano.n_rest))
        if kind == "shake":
            face = FINGER_R + RK["blade_t"] / 2
            dist = -np.dot(J2[6] - o, R[:, 2])
            check("横板：食指贴住反手面（离中面 ≈ 指半径+半拍厚，误差 < 6 mm）", abs(dist - face) < 0.006,
                  "%.1f mm（目标 %.1f）" % (dist * 1000, face * 1000))
            check("横板：拇指在正手面一侧、食指在反手面一侧", np.dot(J2[4] - o, R[:, 2]) > np.dot(J2[6] - o, R[:, 2]))
            check("横板：虎口顶住拍柄（虎口到拍柄轴 < 30 mm）", rep["虎口到柄轴_mm"] < 30.0, "%.1f mm" % rep["虎口到柄轴_mm"])
            # 用户 11-13 按横拍标准握法：食指覆盖拍面、虎口贴拍肩、拍柄往手心抵
            pi = (np.asarray([J2[6], 0.5 * (J2[6] + J2[7]), J2[7]]) - o) @ R
            rr = np.sqrt((pi[:, 0] / (RK["blade_w"] / 2)) ** 2 + ((pi[:, 1] - (RK["blade_h"] / 2 - RK["shoulder"])) / (RK["blade_h"] / 2)) ** 2)
            check("横板：食指中节/末节压在拍面上（拍面轮廓内）", bool((rr < 1.0).all() and (pi[:, 1] > 0).all()),
                  "椭圆半径 %s，离拍肩 %s mm" % ("/".join("%.2f" % x for x in rr), "/".join("%.0f" % (y * 1000) for y in pi[:, 1])))
            yw = float(((0.5 * (J2[2] + J2[5]) - o) @ R)[1])
            check("横板：虎口贴在拍肩（沿拍柄离拍肩 −20～+10 mm）", -0.020 <= yw <= 0.010, "%.0f mm" % (yw * 1000))
            pc = (J2[0] + J2[9] + J2[13]) / 3.0
            dpc = float(_dist_to_axis(pc[None], o, R, kind)[0])
            check("横板：拍柄抵在手心（掌心中部离柄轴 ≤ 掌半厚+柄半厚+8 mm）", dpc <= PALM_HALF + 0.5 * (RK["handle_t"] + RK["handle_w"]) / 2 + 0.008,
                  "%.0f mm" % (dpc * 1000))
    # 判定：右手快且食指伸直 → 右手横板
    ev = [dict(rms=0.8, curls=np.array([60, 100, 100, 100, 100.0]), shake_sig=0.0, n=150),
          dict(rms=1.4, curls=np.array([65, 70, 115, 118, 120.0]), shake_sig=48.0, n=150)]
    h, ph, g, pg, _ = decide([ev])
    check("判定：右手快 + 食指伸直 → 右手、横板", h == 1 and g == "shake", "手 %.2f 握法 %.2f" % (ph, pg))
    ev2 = [dict(rms=1.5, curls=np.array([65, 70, 115, 118, 120.0]), shake_sig=48.0, n=150),
           dict(rms=0.7, curls=np.array([60, 100, 100, 100, 100.0]), shake_sig=0.0, n=150)]
    h, ph, g, pg, _ = decide([ev2])
    check("判定：证据明确指向左手时能推翻右手先验", h == 0, "把握 %.2f" % ph)
    print("自检 %s" % ("全部通过" if ok else "有失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    _only = ""
    if "--only" in sys.argv:
        _only = sys.argv[sys.argv.index("--only") + 1]
    sys.exit(main(_only))
