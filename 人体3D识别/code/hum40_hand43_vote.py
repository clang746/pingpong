# -*- coding: utf-8 -*-
"""任务-043 第 2 步 · hand43_track 的**可开关重投影投票派生版**。

派生来源：`E:\\乒乓球动作识别\\analysis\\hand43_track.py`（Claude 的文件，一字未改）。
为什么派生而不改原文件：README 硬规矩「主目录一个都不许动」，产物/提交都在 WB-040。

相对原文件只改了 6 处（详见 交接/任务-043-结果.md）：
  1. CFG 加 `reproj_w` / `reproj_huber` / `reproj_conf` 三个参数；
  2. `track_hand(..., reproj=None)` —— None 即关闭，行为与原版**逐字节一致**（开关）；
  3. 假设生成循环里，顺手把 4 个假设各自的 21 点投影到画面，存 `rp[t,i]`；
  4. Viterbi 一元项 `un[t,i] += reproj_w * Huber_loss`（只算 conf>0.3 的 RTMW 点）；
  5. `process_clip` 透传每只手的 reproj 数据；
  6. `main` 加 `--vote on/off`、`--out-dir`、`--rtmw-dir`，产物只进 `_wb_040`。

重投影为什么这样算（不用重跑 MANO forward）：
  设 `Jo = Rray @ J[t]` 是「原样假设」下的相机系 21 点（腕原点），
  各假设相对原样的相机系旋转就是 `Rk @ Rc.T`：
    原样→I、翻面→R_B、深度镜像→M_ref@(Rc@P_ref@Rc.T)（两次反射=合法旋转）。
  于是假设 i 的相机系点 = `Rk @ Rc.T @ Jo + wr[t]`，再用 `u=cx+f*x/z, v=cy+f*y/z` 投影。
  左手在 process_clip 里被 _mirror 成右手（x 取反），所以把 RTMW 的 u 也镜像成 W-u，
  两边才在同一坐标系——**绝不对网格或点再做一次手性镜像**。
  Thumb 换边（绕手长轴翻 180°）会因为拇指点跑到另一侧被惩罚；深度镜像在 2D 上
  几乎不变，正是任务单说的「深度镜像看不出、翻面一看就知道」。

用法（两版都跑 13 段，产物各进自己目录，绝不覆盖 Claude 的 out）：
  python analysis/hum40_hand43_vote.py --vote off
  python analysis/hum40_hand43_vote.py --vote on
  python analysis/hum40_hand43_vote.py --self-test
  可选：--one <段名>  --rtmw-dir <RTMW 2D 点目录>  --out-dir <输出目录>
输入沿用原版：_wb_040\\_hamer_result\\hamer_<段>.npz + _wb_040\\npz\\<段>.npz。
"""
import csv
import glob
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# hand43_mano.py 是 Claude 放在主目录的只读依赖；这里只 import，一个字节都不改。
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hand43_mano as HM  # noqa: E402
from hand43_mano import unit, exp_so3, log_so3, rot_between  # noqa: E402

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
SRC = os.path.join(DATA, "_wb_040")
H_DIR = os.path.join(SRC, "npz")                       # H 档骨架
RAW_DIR = os.path.join(SRC, "_hamer_result")           # 逐帧手部 21 点（hamer_<段>.npz：joints/meta）
# 任务-043：产物只进 _wb_040，绝不覆盖 Claude 的 _claude_手部诊断\out
OUT = os.path.join(DATA, "_wb_040", "h43_vote", "off")


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10

CFG = dict(
    # 解剖限位（度）——只用来否决"人做不到的姿态"，不用来判方向（方向靠前后帧）。
    # 来源（已核）：Lendner 2019（Hand 14(3):352，306 只健康腕）屈 74±13、伸 67±14、桡偏 29±11、尺偏 39±12；
    # CDC Soucie 2011 旋前 77-82、旋后 85-91。取均值 + 约 1.5-2 个标准差，给个体差异留余量。
    # 零位按 ISB（Wu 2005 §4.2.2）：屈肘 90°、拇指指向肩（掌心法向 ∥ 肘屈伸轴）。
    lim_twist=(-95.0, 100.0),     # 旋前(−) / 旋后(+)
    lim_flex=(-90.0, 95.0),       # 背伸(−) / 掌屈(+)
    lim_dev=(-60.0, 45.0),        # 尺偏(−) / 桡偏(+)；屈伸与偏斜合成椭圆限位（角上不放宽）
    lim_soft=15.0,
    twist_off_rel=0.35,           # 肘角 sin 低于它（肘几乎伸直）就不判旋前旋后限位：此时肩旋和前臂旋分不开
    # Viterbi
    vit_sigma_lim=15.0,           # 超出限位多少度算"1 个单位代价"
    vit_sigma_v=35.0,             # 静止时：相邻帧相对转动多少度算"1 个单位代价"
    vit_sigma_k=1.5,              # 动起来时 σ 再加 k × 前臂自身的角速度（°/帧）——前臂在甩，手也在甩
    # 文献（已核）：反手拉腕伸峰值 993-1117°/s（Bańkosz 2018）、球拍伸 1253±380°/s（Xia 2020）
    # → 30fps 下 33-45°/帧，前挥只有 3-4.5 帧。所以 σ、平滑、离群门限都必须随速度放宽，否则会把真动作抹掉。
    vit_cap=9.0,                  # 转动代价封顶（真快动作不能被无限惩罚）
    vit_bias=(0.0, 0.3, 0.6, 0.9),  # 原样 / 深度镜像 / 翻面 / 都翻 的固定偏置（略偏向原样）
    vit_prior=(1.0, 3.0),         # "不信这一帧"的代价 = a + b×置信度
    # 平滑
    smooth_lam=3.0,               # 静止时的二阶差分权重
    lam_speed=4.0,                # 前臂角速度（°/帧）到这个数时平滑权重降到 1/2；合成快挥拍上扫过：4→峰值保留 88-98%，8→73-79%，不随速度变→只剩 46-50%
    huber_deg=20.0,               # 静止时的离群门限
    huber_k=1.0,                  # 门限再加 k × 前臂角速度（°/帧）
    prior_mu=0.002,               # 向中立位的极弱回拉（只在完全没观测时起作用）
    flip_trust=0.6,               # 被判成翻面/镜像的帧，数据权重打折
    # 置信度
    hand_len_m=0.19,
    size_px=(20.0, 80.0),         # 手 ≤20px 置信度≈0，≥80px 置信度=1
    exposure=0.5,                 # 曝光时间占帧间隔的比例（不知道，取中间值）
    blur_frac=0.25,               # 模糊长度达到手长的 25% 时置信度减半
    # 模糊按"指尖速度"估：腕的像素速度 + 前臂角速度 × 手长（腕不动、手在甩的反手拧拉也算糊）
    # 手指
    free_pcs=3,
    free_lam=30.0,
    grip_shrink=10.0,             # 握姿向"高清段握姿先验"收缩的等效帧数
    dom_stiff=10.0,               # 握拍手的手指平滑强度倍数（握着拍，手指基本不动）
    dom_ratio=1.25,               # 两只手腕速 RMS 之比超过它才敢说谁是握拍手，否则两只手一视同仁
    # ---- 任务-043 第 2 步：独立 2D 手点（RTMW）给 Viterbi 假设投票 ----
    # reproj_w=0 即关闭；损失单位与 vit_bias / vit_sigma_lim 同量级（无量纲代价）。
    reproj_w=1.2,                 # 重投影 Huber 损失的权重（开）；关=0
    reproj_huber=0.35,            # 损失封顶：手长的 0.35 倍像素以上按线性增长（抗离群点）
    reproj_conf=0.3,              # 只算 RTMW 置信度 >0.3 的点（任务单口径）
)

E_Y = np.array([0.0, 1.0, 0.0])


# ---------------------------------------------------------------- 前臂解剖坐标系
def forearm_frames(sh, el, wr, win=3):
    """右臂约定。返回 F (T,3,3) 列=(a 肘轴/外侧, u 前臂轴, c)，rel (T,) = sin(肘角) 可靠度。

    中立位（肘屈、拇指朝上）时手的 (手背向, 纵向, 拇指向) 正好等于 (a, u, c)。
    肘接近伸直时 a 定不准：对 a 做按可靠度加权的时间平滑，再对 u 正交化。
    """
    u = unit(wr - el)
    b = unit(sh - el)
    cr = np.cross(u, b)
    s = np.linalg.norm(cr, axis=1)
    a_raw = cr / np.maximum(s[:, None], 1e-9)
    T = len(u)
    a = np.zeros((T, 3))
    for t in range(T):
        lo, hi = max(0, t - win), min(T, t + win + 1)
        k = np.exp(-0.5 * ((np.arange(lo, hi) - t) / max(win / 2.0, 1e-6)) ** 2)
        wgt = k * s[lo:hi] ** 2
        v = (a_raw[lo:hi] * wgt[:, None]).sum(0)
        a[t] = v
    # 整段都接近伸直的极端情况：用前一帧的 a
    for t in range(T):
        if np.linalg.norm(a[t]) < 1e-6:
            a[t] = a[t - 1] if t > 0 else np.array([1.0, 0, 0])
    a = unit(a - (a * u).sum(1, keepdims=True) * u)
    c = np.cross(a, u)
    F = np.stack([a, u, c], axis=2)
    return F, s


# ---------------------------------------------------------------- 腕的三个解剖角
def _rot_y(deg):
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def wrist_angles(W):
    """相对旋转 W（手相对前臂）→ (旋前旋后 φ, 屈伸 f, 桡尺偏 d)，单位度。

    W = R_y(φ) · S：先在前臂上绕前臂轴转 φ（旋前/旋后发生在前臂），再在转过的坐标系里摆动 S（腕）。
    """
    W = np.asarray(W, np.float64)
    # 四元数的 (w, y) 分量给出绕 y 的扭转
    qw = 0.5 * np.sqrt(max(1.0 + W[0, 0] + W[1, 1] + W[2, 2], 1e-12))
    qy = (W[0, 2] - W[2, 0]) / (4.0 * qw)
    if qw < 1e-4:                                    # 接近 180° 的旋转，用数值稳定的办法
        rv = log_so3(W)
        th = np.linalg.norm(rv)
        qw, qy = np.cos(th / 2.0), np.sin(th / 2.0) * (rv[1] / max(th, 1e-12))
    phi = np.degrees(2.0 * np.arctan2(qy, qw))
    phi = (phi + 180.0) % 360.0 - 180.0
    S = _rot_y(-phi) @ W
    s = S[:, 1]
    f = np.degrees(np.arctan2(-s[0], s[1]))
    d = np.degrees(np.arcsin(np.clip(s[2], -1.0, 1.0)))
    return np.array([phi, f, d])


def wrist_compose(phi, f, d):
    fr, dr = np.radians(f), np.radians(d)
    s = np.array([-np.sin(fr) * np.cos(dr), np.cos(fr) * np.cos(dr), np.sin(dr)])
    return _rot_y(phi) @ rot_between(E_Y, s)


def twist_gate(rel, cfg=CFG):
    """旋前旋后限位的可信度：肘越直越不可信，sin(肘角) < twist_off_rel 时为 0。"""
    r0 = cfg["twist_off_rel"]
    return float(np.clip((rel - r0) / r0, 0.0, 1.0))


def limit_excess(ang, rel=1.0, cfg=CFG):
    """超出限位多少度：[旋前旋后, 腕摆动（屈伸×偏斜的椭圆）, 0]。"""
    out = np.zeros(3)
    lo, hi = cfg["lim_twist"]
    out[0] = max(lo - ang[0], 0.0, ang[0] - hi) * twist_gate(rel, cfg)
    f, d = ang[1], ang[2]
    Fl = cfg["lim_flex"][1] if f >= 0 else -cfg["lim_flex"][0]
    Dl = cfg["lim_dev"][1] if d >= 0 else -cfg["lim_dev"][0]
    r = np.hypot(f / Fl, d / Dl)
    if r > 1.0:
        out[1] = (r - 1.0) * np.hypot(f, d) / r      # 沿径向超出的度数
    return out


def soft_clamp(ang, rel=1.0, cfg=CFG):
    out = np.array(ang, np.float64)
    soft = cfg["lim_soft"]
    for i, key in enumerate(("lim_twist", "lim_flex", "lim_dev")):
        if i == 0 and twist_gate(rel, cfg) <= 0.0:
            continue                                  # 肘几乎伸直：旋前零位本身不可信，不夹
        lo, hi = cfg[key]
        x = out[i]
        if x > hi:
            out[i] = hi + soft * np.tanh((x - hi) / soft)
        elif x < lo:
            out[i] = lo - soft * np.tanh((lo - x) / soft)
    return out


def geo_deg(A, B):
    return float(np.degrees(np.linalg.norm(log_so3(A.T @ B))))


# ---------------------------------------------------------------- 稳健平滑（Whittaker + Huber IRLS）
def robust_smooth(Y, w, lam, huber, mu=0.0, x0=None, iters=8):
    """Y (T,D) 观测（缺测行 w=0），w (T,) 数据权重。最小化
       Σ w_t ρ_t(|x_t−y_t|) + Σ lam_t |x_{t−1}−2x_t+x_{t+1}|² + mu Σ|x_t−x0|²。
       lam、huber 可以是标量，也可以逐帧给（快动作处小一点、宽一点）。"""
    Y = np.asarray(Y, np.float64)
    T, D = Y.shape
    w = np.asarray(w, np.float64).copy()
    w[~np.isfinite(Y).all(1)] = 0.0
    Yz = np.where(np.isfinite(Y), Y, 0.0)
    if x0 is None:
        x0 = np.zeros(D)
    if T < 3:
        m = w.sum()
        return np.tile((Yz * w[:, None]).sum(0) / m if m > 0 else x0, (T, 1))
    Dm = np.zeros((T - 2, T))
    for i in range(T - 2):
        Dm[i, i:i + 3] = (1.0, -2.0, 1.0)
    lam_v = np.broadcast_to(np.asarray(lam, np.float64), (T,))[1:-1]       # 二阶差分以中间帧为准
    huber = np.broadcast_to(np.asarray(huber, np.float64), (T,))
    P = Dm.T @ (lam_v[:, None] * Dm) + mu * np.eye(T)
    r = np.ones(T)
    X = None
    for it in range(iters):
        wd = w * r
        A = np.diag(wd) + P
        X = np.linalg.solve(A, wd[:, None] * Yz + mu * x0[None, :])
        res = np.linalg.norm(X - Yz, axis=1)
        r_new = np.where(res > huber, huber / np.maximum(res, 1e-12), 1.0)
        if it >= 2:
            r_new = np.where(res > 3.0 * huber, 0.0, r_new)      # 离得太远的直接不信（先 Huber 两轮站稳再剔）
        if np.abs(r_new - r).max() < 1e-3:
            break
        r = r_new
    return X


def weighted_median(X, w):
    """逐列加权中位数。X (N,D)，w (N,)。"""
    X = np.asarray(X, np.float64)
    w = np.asarray(w, np.float64)
    out = np.zeros(X.shape[1])
    for d in range(X.shape[1]):
        o = np.argsort(X[:, d])
        cw = np.cumsum(w[o])
        out[d] = X[o, d][min(np.searchsorted(cw, 0.5 * cw[-1]), len(o) - 1)]
    return out


# ---------------------------------------------------------------- 2D 重投影投票（任务-043 第 2 步）
def _reproj_loss(P3, rp, t, cfg):
    """假设下的 21 点（相机系绝对，米）投到画面，与 RTMW 手点比，返回鲁棒 Huber 损失。

    只算置信度 >reproj_conf 且在画面内的点（任务单口径）；距离按「手在画面里的像素大小」
    归一，使不同远近/焦距的段可比；少于 3 个可用点就返回 0（该帧不投票）。
    """
    pts = rp["pts"][t]
    cf = rp["conf"][t]
    ok = (cf > cfg["reproj_conf"]) & np.isfinite(pts).all(1) & (P3[:, 2] > 0.1)
    if ok.sum() < 3:
        return 0.0
    pp = P3[ok]
    u = rp["cx"] + rp["f"] * pp[:, 0] / pp[:, 2]
    v = rp["cy"] + rp["f"] * pp[:, 1] / pp[:, 2]
    d = np.hypot(u - pts[ok, 0], v - pts[ok, 1])
    hand_px = max(rp["f"] * cfg["hand_len_m"] / max(float(np.median(pp[:, 2])), 0.3), 20.0)
    e = d / hand_px
    c = cfg["reproj_huber"]
    rho = np.where(e <= c, e * e, 2.0 * c * e - c * c)
    return float(np.mean(rho))


# ---------------------------------------------------------------- 单只手（右手约定）
def track_hand(mano, arm, J, focal, fps=30.0, is_dom=True, grip_prior=None, cfg=CFG,
               reproj=None):
    """arm (T,3,3)=肩/肘/腕（相机系，右臂约定）；J (T,21,3) 逐帧手部点（腕原点，可含 NaN）。

    返回 dict：R0 (T,3,3) 整手朝向（模板→相机）、theta (T,45)、scale、angles (T,3) 最终解剖角、
    angles_obs (T,3)、state (T,)、conf (T,)、W_obs/W_fin 等。

    reproj（任务-043 第 2 步，可开关，默认 None=完全等价于 Claude 原版）：
      dict(pts=(T,21,2) RTMW 2D 手点、conf=(T,21) 置信度、cx/cy/f=相机参数)。
      左手在 process_clip 里已 _mirror 成右手，调用方须预先把 RTMW 的 u 镜像成 W-u。
      只在 4 个「有朝向」的假设上算鲁棒 Huber 损失，加进 Viterbi 一元项；
      没有 2D 点 / 置信度全低的帧，损失为 0，等价于该帧不投票（任务单兜底）。
    """
    T = len(arm)
    sh, el, wr = arm[:, 0], arm[:, 1], arm[:, 2]
    F, rel = forearm_frames(sh, el, wr)
    E = mano.E_rest
    P_ref = np.eye(3) - 2.0 * np.outer(mano.n_rest, mano.n_rest)      # 掌面反射（模板里）
    R_B = exp_so3(mano.p_rest * np.pi)                                 # 绕手长轴翻 180°

    # ---- 前臂自身的角速度（°/帧）：动作快不快的"不依赖手部检测"的指标
    om = np.zeros(T)
    if T > 1:
        dd = np.array([geo_deg(F[t], F[t + 1]) for t in range(T - 1)])
        om[1:] = dd
        om[0] = dd[0]
        om = np.maximum(om, np.r_[om[1:], om[-1]])             # 取前后两段里大的那个

    # ---- 置信度：手在画面里多大 × 糊不糊（模糊按指尖速度：腕的像素速度 + 前臂转动 × 手长）
    z = np.maximum(wr[:, 2], 0.3)
    hand_px = focal * cfg["hand_len_m"] / z
    v = np.zeros(T)
    if T > 1:
        img = wr[:, :2] / z[:, None] * focal
        d = np.linalg.norm(np.diff(img, axis=0), axis=1)
        v[1:] = d
        v[0] = d[0]
        v = np.maximum(v, np.r_[v[1:], v[-1]])
    v = v + np.radians(om) * hand_px
    blur_px = cfg["exposure"] * v
    lo, hi = cfg["size_px"]
    w_size = np.clip((hand_px - lo) / (hi - lo), 0.03, 1.0)
    w_blur = 1.0 / (1.0 + (blur_px / (cfg["blur_frac"] * hand_px)) ** 2)
    conf = w_size * w_blur

    # ---- 逐帧 IK + 5 个假设
    valid = np.isfinite(J).all(axis=(1, 2))
    theta = np.full((T, 45), np.nan)
    scales = np.full(T, np.nan)
    Wh = np.full((T, 5, 3, 3), np.nan)
    Wh[:, 4] = np.eye(3)                                               # 假设 4：中立位（不信这一帧）
    ang_h = np.full((T, 5, 3), np.nan)
    ang_h[:, 4] = 0.0
    rp = np.zeros((T, 4))                                              # 2D 重投影损失（关闭时恒 0）
    vote_on = reproj is not None and cfg.get("reproj_w", 0.0) > 0
    for t in np.where(valid)[0]:
        Rs, s = mano.ik(J[t])
        theta[t] = mano.theta_of(Rs)
        scales[t] = s
        r = unit(wr[t])                                                # 这只手的视线方向
        Rray = rot_between(np.array([0.0, 0.0, 1.0]), r)               # 裁剪图坐标 → 相机坐标的透视修正
        Rc = Rray @ Rs[0]
        M_ref = np.eye(3) - 2.0 * np.outer(r, r)                       # 过视线垂面的反射
        Ra = M_ref @ Rc @ P_ref                                        # 深度镜像（两次反射 = 一个合法旋转）
        cands = (Rc, Ra, Rc @ R_B, Ra @ R_B)
        for i, Rk in enumerate(cands):
            Wk = F[t].T @ Rk @ E
            Wh[t, i] = Wk
            ang_h[t, i] = wrist_angles(Wk)
            if vote_on:
                # 手指姿态 4 个假设共用，只有整手朝向不同 → 用「相对原样假设的旋转差」
                # 作用在相机系观测 21 点上，等价于对每个假设重跑一次 MANO forward，但不必
                # 逐假设算 778 顶点 LBS（13 段 ×2091 帧 ×2 手 ×4 假设，省掉约 1.7 万次）。
                # Jo = Rray @ J[t] 是相机系腕原点观测点；再加 wr[t] 锚到骨架腕（相机系绝对）。
                # J[t] 是 (21,3) 行点；旋转左乘要用右乘转置： (R @ J.T).T
                Jo = J[t] @ Rray.T
                P3 = Jo @ (Rk @ Rc.T).T + wr[t]
                rp[t, i] = _reproj_loss(P3, reproj, t, cfg)

    # 重投影损失按帧中心化：减去该帧 4 个假设里的最小值。
    # 不这么做会整体抬高「有朝向」的 4 个假设，反而让第 5 个假设「不信这帧」相对变便宜，
    # 推测占比会不降反升 —— 投票的语义是「在假设之间挑」，不是「削弱所有假设」。
    if vote_on:
        has = rp.sum(1) > 0
        rp[has] -= rp[has].min(1, keepdims=True)

    # ---- Viterbi：在 5 个假设里选一条最合理的路径（转动容忍度随前臂速度放宽）
    sig_v = cfg["vit_sigma_v"] + cfg["vit_sigma_k"] * om
    INF = 1e9
    un = np.full((T, 5), INF)
    for t in range(T):
        un[t, 4] = cfg["vit_prior"][0] + cfg["vit_prior"][1] * conf[t]
        if valid[t]:
            for i in range(4):
                ex = limit_excess(ang_h[t, i], rel[t], cfg)
                un[t, i] = (np.linalg.norm(ex) / cfg["vit_sigma_lim"]) ** 2 + cfg["vit_bias"][i]
                if vote_on:
                    un[t, i] += cfg["reproj_w"] * rp[t, i]
    cost = un[0].copy()
    back = np.zeros((T, 5), int)
    for t in range(1, T):
        new = np.full(5, INF)
        for j in range(5):
            if un[t, j] >= INF:
                continue
            best, bi = INF, 0
            for i in range(5):
                if cost[i] >= INF:
                    continue
                dd = geo_deg(Wh[t - 1, i], Wh[t, j])
                c = cost[i] + min((dd / sig_v[t]) ** 2, cfg["vit_cap"])
                if c < best:
                    best, bi = c, i
            new[j] = best + un[t, j]
            back[t, j] = bi
        cost = new
    state = np.zeros(T, int)
    state[-1] = int(np.argmin(cost))
    for t in range(T - 1, 0, -1):
        state[t - 1] = back[t, state[t]]

    # ---- 稳健平滑（在"手相对前臂"的旋转上做；前臂怎么动都不算手在抖）
    Y = np.full((T, 3), np.nan)
    wd = np.zeros(T)
    for t in range(T):
        if state[t] == 4:
            continue
        rv = log_so3(Wh[t, state[t]])
        if np.degrees(np.linalg.norm(rv)) > 150.0:
            continue
        Y[t] = rv
        wd[t] = conf[t] * (1.0 if state[t] == 0 else cfg["flip_trust"])
    lam_t = cfg["smooth_lam"] / (1.0 + (om / cfg["lam_speed"]) ** 2)        # 越快越不平滑
    hub_t = np.radians(cfg["huber_deg"] + cfg["huber_k"] * om)              # 越快离群门限越宽
    Xs = robust_smooth(Y, wd, lam_t, hub_t, mu=cfg["prior_mu"])
    ang_fin = np.zeros((T, 3))
    W_fin = np.zeros((T, 3, 3))
    R0 = np.zeros((T, 3, 3))
    for t in range(T):
        a = soft_clamp(wrist_angles(exp_so3(Xs[t])), rel[t], cfg)
        ang_fin[t] = a
        W_fin[t] = wrist_compose(*a)
        R0[t] = F[t] @ W_fin[t] @ E.T

    # ---- 手指（在局部旋转空间里统计）
    wf = conf ** 2 * np.where(state == 0, 1.0, np.where(state == 4, 0.1, 0.5))
    wf[~valid] = 0.0
    th_fin = np.tile(mano.hands_mean, (T, 1))
    n_eff = float(wf.sum())
    th_med = weighted_median(theta[valid], wf[valid]) if valid.any() and n_eff > 1e-6 else mano.hands_mean.copy()
    Z = np.full((T, 45), np.nan)
    Z[valid] = mano.pca_of(theta[valid])
    z_med = mano.pca_of(th_med)
    if is_dom and grip_prior is not None:                       # 握拍手：向"高清段握姿"收一点
        zp = mano.pca_of(np.asarray(grip_prior, np.float64))
        k = cfg["grip_shrink"]
        z_med = (n_eff * z_med + k * zp) / (n_eff + k)
    K = cfg["free_pcs"]
    lam = cfg["free_lam"] * (cfg["dom_stiff"] if is_dom else 1.0)
    zs = robust_smooth(Z[:, :K], wf, lam, 1.0, mu=0.02, x0=z_med[:K])
    Zf = np.tile(z_med, (T, 1))
    Zf[:, :K] = zs
    th_fin = mano.theta_of_pca(Zf)

    sc = np.nanmedian(scales[valid & (conf > np.nanmedian(conf[valid]))]) if valid.any() else 1.0
    sc = float(np.clip(sc if np.isfinite(sc) else 1.0, 0.88, 1.15))
    # 每帧来源：0 观测（原样且清楚）/ 1 改判（镜像或翻面后采用）/ 2 推测（不信这一帧或太糊，靠前后帧补）
    src = np.where((state == 0) & (conf >= 0.5), 0, np.where((state >= 1) & (state <= 3) & (conf >= 0.5), 1, 2))
    src[~valid] = 2
    return dict(src=src, om=om, R0=R0, theta=th_fin, theta_raw=theta, scale=sc, angles=ang_fin, angles_obs=ang_h[:, 0],
                state=state, conf=conf, valid=valid, F=F, rel=rel, W_hyp=Wh, W_fin=W_fin, hand_px=hand_px,
                theta_med=th_med, n_eff=n_eff)


# ---------------------------------------------------------------- 一段（两只手）
def _mirror(x):
    y = np.array(x, np.float64)
    y[..., 0] *= -1.0
    return y


def load_clip(name):
    H = np.load(os.path.join(H_DIR, name + ".npz"), allow_pickle=True)
    st = json.loads(str(H["settings"]))
    X = H["joints_cam"].astype(np.float64)
    T = X.shape[0]
    rr = np.load(os.path.join(RAW_DIR, "hamer_%s.npz" % name), allow_pickle=True)
    raw = np.full((T, 2, 21, 3), np.nan)
    for j, m in zip(rr["joints"], rr["meta"]):
        raw[m["i"], m["k"]] = j
    dom = st.get("W", {}).get("dom_arm")
    return X, raw, float(st["focal"]), float(H["fps"]), {"右": 1, "左": 0}.get(dom), st


def dom_by_speed(X, fps, ratio=1.25):
    """谁是握拍手：腕速 RMS 大的那只；差距不到 ratio 倍就返回 None（不硬判）。
    040 的 W.dom_arm 实测会来回变（同一段两次读到的不一样），这里不用它。"""
    sp = []
    for wr in (L_WR, R_WR):
        v = np.linalg.norm(np.diff(X[:, wr], axis=0), axis=1) * fps
        v = v[v < 12.0]                                         # 超过 12 m/s 的是锁错人的脏帧
        sp.append(float(np.sqrt((v ** 2).mean())) if len(v) else 0.0)
    if min(sp) < 1e-6 or max(sp) / min(sp) < ratio:
        return None
    return int(np.argmax(sp))


def process_clip(mano, name, grip_prior=None, cfg=CFG, rtmw=None):
    X, raw, focal, fps, _dom040, st = load_clip(name)
    dom = dom_by_speed(X, fps, cfg["dom_ratio"])
    T = X.shape[0]
    W, Hh = int(st["width"]), int(st["height"])
    res = {}
    j_cam = np.zeros((T, 2, 21, 3), np.float32)
    v_cam = np.zeros((T, 2, 778, 3), np.float32)
    for k in (0, 1):
        idx = (L_SH, L_EL, L_WR) if k == 0 else (R_SH, R_EL, R_WR)
        arm = X[:, idx]
        J = raw[:, k]
        rp = None
        if rtmw is not None:
            pts = np.asarray(rtmw["pts"][:, k], np.float64).copy()
            cf = np.asarray(rtmw["conf"][:, k], np.float64).copy()
            # 只有 k=0 左手在下面会被 _mirror 成右手（相机系 x 取反），
            # 所以左手的 2D 观测点才同步镜像 u -> W-u；右手保持原画面坐标。
            if k == 0:
                pts[..., 0] = W - pts[..., 0]
            rp = dict(pts=pts, conf=cf, cx=W / 2.0, cy=Hh / 2.0, f=focal)
        if k == 0:
            arm, J = _mirror(arm), _mirror(J)
        r = track_hand(mano, arm, J, focal, fps, is_dom=(k == dom),
                       grip_prior=grip_prior, cfg=cfg, reproj=rp)
        for t in range(T):
            v, j = mano.forward(mano.Rs_of(r["R0"][t], r["theta"][t]), scale=r["scale"], verts=True)
            v, j = v + arm[t, 2], j + arm[t, 2]
            if k == 0:
                v, j = _mirror(v), _mirror(j)
            v_cam[t, k], j_cam[t, k] = v, j
        res[k] = r
    return dict(name=name, X=X, raw=raw, focal=focal, fps=fps, dom=dom, res=res, j_cam=j_cam, v_cam=v_cam)


# ---------------------------------------------------------------- 指标
def _ang(a, b):
    return np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1)))


def _palm_n(J, k):
    n = unit(np.cross(J[..., 5, :] - J[..., 0, :], J[..., 17, :] - J[..., 0, :]))
    return n if k == 1 else -n


def metrics(clip, cfg=CFG):
    rows = []
    X, raw = clip["X"], clip["raw"]
    for k, side in ((0, "左"), (1, "右")):
        r = clip["res"][k]
        valid, st, conf = r["valid"], r["state"], r["conf"]
        n_raw = _palm_n(raw[:, k], k)
        n_new = _palm_n(clip["j_cam"][:, k].astype(np.float64), k)
        both = valid[1:] & valid[:-1]
        j_raw = _ang(n_raw[1:], n_raw[:-1])[both]
        # 前臂自己的转动要扣掉才算"手相对前臂抖不抖"：用相对旋转的帧间角
        Wr = r["W_hyp"][:, 0]
        rel_raw = np.array([geo_deg(Wr[t], Wr[t + 1]) for t in range(len(Wr) - 1) if valid[t] and valid[t + 1]])
        Wn = r["W_fin"]
        rel_new = np.array([geo_deg(Wn[t], Wn[t + 1]) for t in range(len(Wn) - 1)])
        ex_raw = np.array([np.linalg.norm(limit_excess(r["angles_obs"][t], r["rel"][t], cfg)) for t in np.where(valid)[0]])
        ex_new = np.array([np.linalg.norm(limit_excess(r["angles"][t], r["rel"][t], cfg)) for t in range(len(st))])
        hi = valid & (conf > 0.6) & (st == 0)
        fid = _ang(n_raw[hi], n_new[hi]) if hi.any() else np.array([np.nan])
        a = r["angles"]
        rows.append(dict(
            seg=clip["name"][8:], hand=side, role=("未判" if clip["dom"] is None else ("握拍" if k == clip["dom"] else "非握拍")), T=len(st),
            hand_px=int(np.median(r["hand_px"])), conf_med=round(float(np.median(conf)), 2),
            st_原样=int((st == 0).sum()), st_深度镜像=int((st == 1).sum()), st_翻面=int((st == 2).sum()),
            st_都翻=int((st == 3).sum()), st_不信=int((st == 4).sum()),
            观测占比=round(float((r["src"] == 0).mean()), 2), 改判占比=round(float((r["src"] == 1).mean()), 2),
            raw_相对抖动_med=round(float(np.median(rel_raw)), 1) if len(rel_raw) else np.nan,
            raw_相对抖动_p90=round(float(np.percentile(rel_raw, 90)), 1) if len(rel_raw) else np.nan,
            new_相对转动_med=round(float(np.median(rel_new)), 1), new_相对转动_p90=round(float(np.percentile(rel_new, 90)), 1),
            new_相对转动_max=round(float(rel_new.max()), 1),
            raw_超限帧pct=round(float((ex_raw > 15).mean() * 100), 0) if len(ex_raw) else np.nan,
            new_超限帧pct=round(float((ex_new > 15).mean() * 100), 0),
            高置信帧数=int(hi.sum()), 高置信帧_新旧掌心夹角_med=round(float(np.nanmedian(fid)), 1),
            旋前旋后_p5=round(float(np.percentile(a[:, 0], 5)), 0), 旋前旋后_p95=round(float(np.percentile(a[:, 0], 95)), 0),
            屈伸_p5=round(float(np.percentile(a[:, 1], 5)), 0), 屈伸_p95=round(float(np.percentile(a[:, 1], 95)), 0),
            桡尺偏_p5=round(float(np.percentile(a[:, 2], 5)), 0), 桡尺偏_p95=round(float(np.percentile(a[:, 2], 95)), 0),
            scale=round(r["scale"], 3), n_eff=round(r["n_eff"], 1)))
    return rows


def save_clip(clip):
    os.makedirs(OUT, exist_ok=True)
    r0, r1 = clip["res"][0], clip["res"][1]
    np.savez_compressed(
        os.path.join(OUT, "hand43_%s.npz" % clip["name"]),
        hand3d_cam=clip["j_cam"], verts_cam=clip["v_cam"].astype(np.float16),
        mano_R0=np.stack([r0["R0"], r1["R0"]], 1).astype(np.float32),            # 右手约定（左手是镜像后的）
        mano_theta=np.stack([r0["theta"], r1["theta"]], 1).astype(np.float32),
        mano_scale=np.array([r0["scale"], r1["scale"]], np.float32),
        angles=np.stack([r0["angles"], r1["angles"]], 1).astype(np.float32),     # 旋前旋后/屈伸/桡尺偏（度）
        state=np.stack([r0["state"], r1["state"]], 1).astype(np.int8),           # 0 原样 1 深度镜像 2 翻面 3 都翻 4 不信
        conf=np.stack([r0["conf"], r1["conf"]], 1).astype(np.float32),
        src=np.stack([r0["src"], r1["src"]], 1).astype(np.int8),               # 0 观测 1 改判 2 推测
        dom=np.int8(-1 if clip["dom"] is None else clip["dom"]), note=np.str_("hand43：姿态空间跟踪；左手=镜像右手；mano_R0/theta 为右手约定"))


def main():
    global H_DIR, RAW_DIR, OUT
    vote = _arg("--vote", "off")                       # off=重投影关（等价 Claude 原版）/ on=开
    rtmw_dir = _arg("--rtmw-dir", os.path.join(DATA, "_wb_040", "h43"))
    if "--out-dir" not in sys.argv:
        OUT = os.path.join(DATA, "_wb_040", "h43_vote", vote)
    H_DIR, RAW_DIR = _arg("--h-dir", H_DIR), _arg("--raw-dir", RAW_DIR)
    if "--out-dir" in sys.argv:
        OUT = _arg("--out-dir", OUT)
    cfg = dict(CFG)
    cfg["reproj_w"] = 0.0 if vote == "off" else CFG["reproj_w"]
    mano = HM.Mano()
    names = sorted(os.path.basename(p)[6:-4] for p in glob.glob(os.path.join(RAW_DIR, "hamer_H_*.npz")))
    if "--one" in sys.argv:
        names = [sys.argv[sys.argv.index("--one") + 1]]
    # 开时逐段加载 RTMW 2D 点；跑不出的段 rtmw=None（任务单兜底：那段照旧）
    rtmw = {}
    if vote == "on":
        for n in names:
            p = os.path.join(rtmw_dir, "rtmw_" + n + ".npz")
            if os.path.exists(p):
                d = np.load(p, allow_pickle=True)
                rtmw[n] = dict(pts=np.asarray(d["pts"], np.float64),
                               conf=np.asarray(d["conf"], np.float64))
            else:
                print("  %s 无 RTMW 手点，照旧（不投票）" % n, flush=True)
    print("重投影投票：%s，reproj_w=%.2f，有 2D 点的段 %d/%d" %
          (vote, cfg["reproj_w"], len(rtmw), len(names)), flush=True)
    # 第一遍：不带握姿先验，找出"握拍手最清楚"的段，取它们的握姿当先验（高清段教低清段）
    first = {}
    for n in names:
        first[n] = process_clip(mano, n, grip_prior=None, cfg=cfg, rtmw=rtmw.get(n))
    cand = sorted(((c["res"][c["dom"]]["n_eff"], n) for n, c in first.items() if c["dom"] is not None), reverse=True)
    top = [n for ne, n in cand[:3] if ne > 20]
    grip_prior = None
    if top:
        ths = np.stack([first[n]["res"][first[n]["dom"]]["theta_med"] for n in top])
        ws = np.array([first[n]["res"][first[n]["dom"]]["n_eff"] for n in top])
        grip_prior = (ths * ws[:, None]).sum(0) / ws.sum()
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, "_grip_prior.json"), "w", encoding="utf-8") as f:
            json.dump({"from": top, "theta": [round(float(x), 5) for x in grip_prior]}, f, ensure_ascii=False)
        print("握姿先验取自：%s" % "、".join(top))
    rows = []
    for n in names:
        clip = process_clip(mano, n, grip_prior=grip_prior, cfg=cfg, rtmw=rtmw.get(n))
        save_clip(clip)
        rows += metrics(clip)
        print("  %s 完成" % n, flush=True)
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "hand43_指标_%s.csv" % vote), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    A = lambda k: np.array([r[k] for r in rows], float)
    print("\n共 %d 条手轨。相对前臂的帧间转动：原始 中位 %.1f° / p90 %.1f° → 新 中位 %.1f° / p90 %.1f°"
          % (len(rows), np.nanmedian(A("raw_相对抖动_med")), np.nanmedian(A("raw_相对抖动_p90")),
             np.median(A("new_相对转动_med")), np.median(A("new_相对转动_p90"))))
    print("解剖超限帧：原始 %.0f%% → 新 %.0f%%；高置信帧新旧掌心夹角中位 %.1f°"
          % (np.nanmean(A("raw_超限帧pct")), np.mean(A("new_超限帧pct")), np.nanmedian(A("高置信帧_新旧掌心夹角_med"))))
    return 0


# ---------------------------------------------------------------- 自检
def _self_test():
    ok = True
    rng = np.random.default_rng(43)
    mano = HM.Mano()

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print("  [%s] %s %s" % ("PASS" if cond else "FAIL", name, detail))

    # 1 解剖角 ↔ 旋转 往返
    e = []
    for _ in range(500):
        a = np.array([rng.uniform(-170, 170), rng.uniform(-85, 85), rng.uniform(-60, 60)])
        e.append(np.abs(wrist_angles(wrist_compose(*a)) - a).max())
    check("解剖角↔旋转往返", max(e) < 1e-6, "最大误差 %.1e°" % max(e))

    # 2 右臂解剖正确性：人面对相机，上臂下垂、前臂朝前（朝相机），相机系 x右 y下 z前
    S = np.array([0.0, 0.0, 3.0]); El = S + [0, 0.3, 0]; Wr = El + [0, 0, -0.25]
    arm = np.tile(np.stack([S, El, Wr]), (5, 1, 1))
    F, rel = forearm_frames(arm[:, 0], arm[:, 1], arm[:, 2])
    a, u, c = F[0][:, 0], F[0][:, 1], F[0][:, 2]
    check("肘轴指向身体外侧（人的右手边=相机的 −x）", np.allclose(a, [-1, 0, 0], atol=1e-9))
    check("第三轴朝上（相机 −y）", np.allclose(c, [0, -1, 0], atol=1e-9))

    def hand_R(palm_normal, fingers, thumb):
        """给定掌心法向/手指方向/拇指方向（相机系），造整手朝向 R0。"""
        G = np.stack([-unit(palm_normal), unit(fingers), unit(thumb)], 1)
        return G @ mano.E_rest.T

    cases = {
        "中立（拇指朝上，掌心朝内）": (hand_R([1, 0, 0], [0, 0, -1], [0, -1, 0]), (0, 0, 0)),
        "旋前 90°（掌心朝下）": (hand_R([0, 1, 0], [0, 0, -1], [1, 0, 0]), (-90, 0, 0)),
        "旋后 90°（掌心朝上）": (hand_R([0, -1, 0], [0, 0, -1], [-1, 0, 0]), (90, 0, 0)),
        "掌屈 30°（手指向掌心侧=人的左边偏）": (hand_R([np.cos(np.radians(30)), 0, np.sin(np.radians(30))],
                                           [np.sin(np.radians(30)), 0, -np.cos(np.radians(30))], [0, -1, 0]), (0, 30, 0)),
        "桡偏 20°（手指向拇指侧=上偏）": (hand_R([1, 0, 0], [0, -np.sin(np.radians(20)), -np.cos(np.radians(20))],
                                       [0, -np.cos(np.radians(20)), np.sin(np.radians(20))]), (0, 0, 20)),
    }
    for nm, (R, want) in cases.items():
        got = wrist_angles(F[0].T @ R @ mano.E_rest)
        check("解剖角：" + nm, np.abs(got - np.array(want)).max() < 1e-6, "得到 (%.1f, %.1f, %.1f)" % tuple(got))

    # 3 深度镜像假设：掌面内的点在弱透视下投影不变
    R = exp_so3(rng.normal(size=3))
    r = unit(np.array([0.2, -0.1, 1.0]))
    Mref = np.eye(3) - 2 * np.outer(r, r)
    Pref = np.eye(3) - 2 * np.outer(mano.n_rest, mano.n_rest)
    Ra = Mref @ R @ Pref
    pts = [mano.p_rest * 0.09, mano.q_rest * 0.04, mano.p_rest * 0.05 - mano.q_rest * 0.03]
    ex = unit(np.cross(r, [0, 1, 0])); ey = np.cross(r, ex)
    d = max(np.hypot((R @ p - Ra @ p) @ ex, (R @ p - Ra @ p) @ ey) for p in pts)
    check("深度镜像假设是合法旋转且掌面点投影不变", abs(np.linalg.det(Ra) - 1) < 1e-9 and d < 1e-12, "投影差 %.1e" % d)

    # 4 端到端合成：已知真值的一段挥拍，观测里加噪声+随机翻面+缺帧，看能不能找回来
    T = 150
    tt = np.arange(T) / 30.0
    sh = np.tile(np.array([-0.2, -0.3, 3.0]), (T, 1))
    ang_el = np.radians(80 + 25 * np.sin(2 * np.pi * 0.8 * tt))
    yaw = np.radians(20 * np.sin(2 * np.pi * 0.8 * tt + 0.5))
    el = sh + np.array([0.02, 0.29, 0.0])
    fdir = np.stack([np.sin(yaw) * np.sin(ang_el), -np.cos(ang_el), -np.cos(yaw) * np.sin(ang_el)], 1)
    wr = el + 0.25 * unit(fdir)
    arm = np.stack([sh, el, wr], 1)
    F, rel = forearm_frames(sh, el, wr)
    gt_ang = np.stack([-20 + 50 * np.sin(2 * np.pi * 0.8 * tt), 10 * np.sin(2 * np.pi * 0.8 * tt + 1.0) - 10,
                       -10 + 8 * np.sin(2 * np.pi * 0.8 * tt + 2.0)], 1)
    th_gt = mano.theta_of_pca(np.r_[1.5, -0.5, 0.3, np.zeros(42)])
    J = np.zeros((T, 21, 3))
    flips = rng.random(T) < 0.25
    miss = rng.random(T) < 0.10
    R_B = exp_so3(mano.p_rest * np.pi)
    for t in range(T):
        R0 = F[t] @ wrist_compose(*gt_ang[t]) @ mano.E_rest.T
        Rray = rot_between(np.array([0.0, 0.0, 1.0]), unit(wr[t]))
        Rcrop = Rray.T @ R0                                            # 模型看到的是"裁剪图坐标"里的朝向
        Rcrop = Rcrop @ exp_so3(rng.normal(size=3) * np.radians(6))    # 6° 噪声
        if flips[t]:
            Rcrop = Rcrop @ R_B                                        # 掌背认反
        th = th_gt + rng.normal(size=45) * 0.15
        _, j = mano.forward(mano.Rs_of(Rcrop, th))
        J[t] = j + rng.normal(size=(21, 3)) * 0.002
    J[miss] = np.nan
    out = track_hand(mano, arm, J, focal=1100.0, is_dom=True)
    err = np.array([geo_deg(wrist_compose(*gt_ang[t]), out["W_fin"][t]) for t in range(T)])
    raw_err = np.array([geo_deg(wrist_compose(*gt_ang[t]), out["W_hyp"][t, 0]) for t in range(T) if not miss[t]])
    check("合成挥拍：25% 翻面 + 10% 缺帧 + 6° 噪声 → 朝向误差中位 < 6°", np.median(err) < 6.0,
          "原始 中位 %.1f° / p90 %.1f° → 跟踪后 中位 %.1f° / p90 %.1f° / 最大 %.1f°"
          % (np.median(raw_err), np.percentile(raw_err, 90), np.median(err), np.percentile(err, 90), err.max()))
    fl = flips & ~miss
    check("合成挥拍：翻面帧被识别出来的比例 > 90%", (out["state"][fl] != 0).mean() > 0.9,
          "%.0f%%（%d/%d）；没翻的帧被误判 %.0f%%" % ((out["state"][fl] != 0).mean() * 100, (out["state"][fl] != 0).sum(), fl.sum(),
                                           (out["state"][~flips & ~miss] != 0).mean() * 100))
    amp_gt = np.percentile(gt_ang[:, 0], 95) - np.percentile(gt_ang[:, 0], 5)
    amp = np.percentile(out["angles"][:, 0], 95) - np.percentile(out["angles"][:, 0], 5)
    check("合成挥拍：旋前旋后幅度保留 > 85%（不能把真动作抹平）", amp / amp_gt > 0.85, "真值 %.0f° → 跟踪 %.0f°（%.0f%%）" % (amp_gt, amp, amp / amp_gt * 100))
    cfg0 = dict(CFG); cfg0["grip_shrink"] = 0.0
    out0 = track_hand(mano, arm, J, focal=1100.0, is_dom=True, cfg=cfg0)
    _, jg = mano.forward(mano.Rs_of(np.eye(3), th_gt))
    _, je = mano.forward(mano.Rs_of(np.eye(3), out0["theta"][0]))
    gerr = np.linalg.norm(jg - je, axis=1).max() * 1000
    check("合成挥拍：握姿关节位置最大误差 < 8 mm（每帧手指噪声约 9°）", gerr < 8.0, "%.1f mm" % gerr)
    # 骨长：输出的手骨长必须和 MANO 一致
    _, j = mano.forward(mano.Rs_of(out["R0"][10], out["theta"][10]), scale=out["scale"])
    _, j_ref = mano.forward(np.stack([np.eye(3)] * 16), scale=out["scale"])
    bl = lambda q: np.array([np.linalg.norm(q[b] - q[a]) for a, b in HM.BONES_OP if b not in (4, 8, 12, 16, 20)])
    check("输出的手骨长 = MANO 骨长", np.abs(bl(j) - bl(j_ref)).max() < 1e-9)

    # 4b 快挥拍（按文献速度）：反手拧拉 3-4 帧内伸腕约 40°、旋后约 15°，前臂同时在甩；
    #    翻面成串出现在快的那几帧（糊的时候最容易翻），手臂关节也带 2 cm 噪声
    T = 120
    tt = np.arange(T)
    sh = np.tile(np.array([0.15, -0.35, 2.6]), (T, 1))
    gt = np.zeros((T, 3))
    elbow_deg = np.full(T, 100.0)
    fast = np.zeros(T, bool)
    for t0 in (20, 55, 90):                                   # 三拍
        prep = (tt >= t0 - 12) & (tt < t0)                    # 引拍：慢慢屈腕、旋前
        gt[prep, 1] += 35.0 * (tt[prep] - (t0 - 12)) / 12.0
        gt[prep, 0] += -20.0 * (tt[prep] - (t0 - 12)) / 12.0
        sw = (tt >= t0) & (tt < t0 + 4)                       # 前挥 4 帧：余弦加速
        ph = (tt[sw] - t0 + 1) / 4.0
        prof = 0.5 - 0.5 * np.cos(np.pi * ph)
        gt[sw, 1] += 35.0 - 75.0 * prof                       # 掌屈 35 → 背伸 40（共 75°）
        gt[sw, 0] += -20.0 + 35.0 * prof                      # 旋前 20 → 旋后 15
        elbow_deg[sw] = 100.0 + 50.0 * prof                   # 肘伸 50°
        fast[sw] = True
        rec = (tt >= t0 + 4) & (tt < t0 + 14)                 # 随挥后慢慢回中立
        ph2 = (tt[rec] - (t0 + 4)) / 10.0
        gt[rec, 1] += -40.0 * (1 - ph2)
        gt[rec, 0] += 15.0 * (1 - ph2)
        elbow_deg[rec] = 150.0 - 50.0 * ph2
    el = sh + np.array([0.05, 0.28, 0.02])
    ang_e = np.radians(elbow_deg)
    up = unit(sh - el)
    fdir = -np.cos(ang_e)[:, None] * up + np.sin(ang_e)[:, None] * np.array([0.0, 0.0, -1.0])
    wr = el + 0.25 * unit(fdir)
    arm_true = np.stack([sh, el, wr], 1)
    F_true, _ = forearm_frames(sh, el, wr)
    arm_obs = arm_true + rng.normal(size=arm_true.shape) * 0.02
    arm_obs[:, 0] = arm_true[:, 0]
    J = np.zeros((T, 21, 3))
    burst = fast.copy()
    burst[np.where(fast)[0][::4] + 4] = True                  # 前挥后一帧也常翻
    flips2 = burst & (rng.random(T) < 0.6)
    for t in range(T):
        R0 = F_true[t] @ wrist_compose(*gt[t]) @ mano.E_rest.T
        Rcrop = rot_between(np.array([0.0, 0.0, 1.0]), unit(wr[t])).T @ R0 @ exp_so3(rng.normal(size=3) * np.radians(8))
        if flips2[t]:
            Rcrop = Rcrop @ R_B
        _, j = mano.forward(mano.Rs_of(Rcrop, th_gt))
        J[t] = j
    out = track_hand(mano, arm_obs, J, focal=1100.0, is_dom=True)
    W_gt = np.stack([wrist_compose(*gt[t]) for t in range(T)])
    Rg = np.stack([F_true[t] @ W_gt[t] for t in range(T)])            # 真值：手在相机里的朝向
    Re = np.stack([out["R0"][t] @ mano.E_rest for t in range(T)])
    err = np.array([geo_deg(Rg[t], Re[t]) for t in range(T)])
    stroke = fast | np.r_[False, fast[:-1]]
    v_gt = np.array([geo_deg(W_gt[t], W_gt[t + 1]) for t in range(T - 1)])
    v_es = np.array([geo_deg(out["W_fin"][t], out["W_fin"][t + 1]) for t in range(T - 1)])
    keep = []
    for t0 in (20, 55, 90):
        win = slice(t0 - 1, t0 + 5)
        keep.append(v_es[win].max() / v_gt[win].max())
    amp_gt = np.ptp(gt[:, 1])
    amp_es = np.ptp(out["angles"][:, 1])
    check("快挥拍（3-4 帧伸腕 75°、翻面成串、手臂带 2cm 噪声）→ 整体朝向误差中位 < 10°", np.median(err) < 10.0,
          "中位 %.1f° / p90 %.1f°；前挥那几帧中位 %.1f°" % (np.median(err), np.percentile(err, 90), np.median(err[stroke])))
    check("快挥拍：前挥最快那一帧的腕转速保留 > 70%（真动作不能被抹平）", min(keep) > 0.70,
          "三拍分别 %s；真值峰 %.0f°/帧" % ("、".join("%.0f%%" % (k * 100) for k in keep), v_gt.max()))
    check("快挥拍：屈伸幅度保留 > 85%", amp_es / amp_gt > 0.85, "真值 %.0f° → 跟踪 %.0f°" % (amp_gt, amp_es))
    fl2 = flips2
    check("快挥拍：成串翻面被识别 > 80%", (out["state"][fl2] != 0).mean() > 0.8 if fl2.any() else True,
          "%d/%d" % ((out["state"][fl2] != 0).sum(), fl2.sum()))

    # 5 平滑器：阶跃离群点不带偏结果、缺测能补
    y = np.sin(np.linspace(0, 6, 120))[:, None] * 0.5
    yo = y.copy(); yo[30] += 2.0; yo[70:80] = np.nan
    xs = robust_smooth(yo, np.ones(120), 3.0, 0.3)
    check("稳健平滑：离群点 + 缺测", np.abs(xs - y).max() < 0.08, "最大偏差 %.3f" % np.abs(xs - y).max())
    print("自检 %s" % ("全部通过" if ok else "有失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(_self_test())
    sys.exit(main())
