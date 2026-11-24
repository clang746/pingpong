# -*- coding: utf-8 -*-
"""racket45 · 造两只"标准握拍手"（横板 / 直板）：手指和拍子一起摆，按用户 11-12 的规则贴住、不穿模。

为什么要造：持拍手在画面里只有 70-180 像素，还被球拍挡着，手指本来就看不清（hand43 里也是"低维模型+中位手形"）。
用户的思路是"按握法把拍子锁死在手上"——那握拍的手指也应该按握法摆好，而不是用一只没对着拍子摆的手硬套拍子
（那样手指会穿进拍柄、拍面）。所以这里一次性造两只标准握拍手，整段都用它，手的朝向仍然逐帧来自 hand43。

规则（用户原话的几何化）：
  横板：拍柄斜躺在手掌里，中指、无名指、小指绕过来握住它；虎口顶住拍柄另一侧；食指那一条线贴住反手面；
        拇指搭在正手面靠近拍肩的地方。
  直板：拍柄穿过虎口（抵住）；中指、无名指、小指弯在拍子后面，贴住反手面；拇指、食指在正手面钩住拍肩。
求解：手指 45 个关节角 + 拍子相对手的 6 个自由度，一起做最小二乘（贴合项 + 不穿模项 + 别离自然手形太远）。

输出：<DATA_ROOT>/_claude_手部诊断\\racket\\grip_<shake|pen>.json：
  theta（45，右手 MANO 局部旋转）、R（3×3，拍子→手）、o（肩在手系的位置，米，手大小 scale=1 时）、各项残差。

用法：python analysis/racket45_canon.py            # 造两只，打印贴合/穿模读数
      python analysis/racket45_canon.py --render   # 另出三视角图（合成手，没有任何视频画面）
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand43_mano as HM  # noqa: E402
from hand43_mano import unit, exp_so3  # noqa: E402
import racket45_grip as RG  # noqa: E402

OUT = os.path.join(RG.DATA, "_claude_手部诊断", "racket")
# MANO 关节（16）编号：1-3 食指 / 4-6 中指 / 7-9 小指 / 10-12 无名指 / 13-15 拇指；theta 每关节 3 个数
IDX, MID, LIT, RNG, THB = (1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12), (13, 14, 15)


# ---------------------------------------------------------------- 解剖参数化的手（每个关节只按人能做的方式弯）
# 直接拿 MANO 每关节 3 个自由度去优化，手指会被拧成人做不到的样子（试过：贴合项一强，手指就互相穿插）。
# 这里改成解剖参数：四指各 [外展, 掌指屈, 近节屈, 远节屈]，拇指 [腕掌屈, 腕掌外展, 腕掌旋, 掌指屈, 指间屈]，
# 每个都有活动范围上下限（单位：度）。
FINGERS = {"idx": (1, 2, 3, 17), "mid": (4, 5, 6, 18), "rng": (10, 11, 12, 19), "lit": (7, 8, 9, 20)}
LIM_F = [(-20, 20), (-10, 90), (0, 110), (0, 80)]
LIM_T = [(-20, 60), (-30, 60), (-40, 70), (0, 60), (-10, 80)]
NP = 4 * 4 + 5


def _axes(mano):
    """每根手指的屈曲轴、外展轴（MANO 静止手系）。"""
    rest, n = mano.rest, mano.n_rest
    ax = {}
    for nm, (j1, j2, j3, tip) in FINGERS.items():
        d = unit(rest[j2] - rest[j1])
        ax[nm] = dict(flex=unit(np.cross(d, n)), abd=n)
    j1, j2, j3, tip = 13, 14, 15, 16
    d = unit(rest[j2] - rest[j1])
    ax["thb"] = dict(flex=unit(np.cross(d, n)), abd=n, roll=d)
    return ax


def theta_from_params(mano, q, ax):
    """解剖参数（度）→ MANO 45 维局部旋转（轴角）。"""
    Rs = [np.eye(3)] * 16
    k = 0
    for nm in ("idx", "mid", "rng", "lit"):
        j1, j2, j3, _ = FINGERS[nm]
        abd, mcp, pip, dip = np.radians(q[k:k + 4])
        k += 4
        fl = ax[nm]["flex"]
        Rs[j1] = exp_so3(ax[nm]["abd"] * abd) @ exp_so3(fl * mcp)
        Rs[j2] = exp_so3(fl * pip)
        Rs[j3] = exp_so3(fl * dip)
    cf, ca, cr, mcp, ip = np.radians(q[k:k + 5])
    t = ax["thb"]
    Rs[13] = exp_so3(t["abd"] * ca) @ exp_so3(t["flex"] * cf) @ exp_so3(t["roll"] * cr)
    Rs[14] = exp_so3(t["flex"] * mcp)
    Rs[15] = exp_so3(t["flex"] * ip)
    return mano.theta_of(np.stack(Rs))


def init_params(kind):
    if kind == "shake":
        f = [0, 15, 15, 5] + [0, 60, 80, 40] + [0, 65, 85, 40] + [0, 70, 85, 40]
        t = [20, 25, 20, 15, 10]
    else:
        # 直板：食指钩住拍肩（掌指、近节屈得多）；中/无名/小指中度弯曲、指尖朝前压拍背（并排，不叠）
        f = [0, 45, 80, 30] + [0, 40, 55, 25] + [0, 40, 55, 25] + [0, 40, 55, 25]
        t = [30, 35, 30, 20, 20]
    return np.array(f + t, float)


def bounds_params():
    lo = [b[0] for _ in range(4) for b in LIM_F] + [b[0] for b in LIM_T]
    hi = [b[1] for _ in range(4) for b in LIM_F] + [b[1] for b in LIM_T]
    return np.array(lo, float), np.array(hi, float)


def solve(mano, kind, iters=1500):
    ax = _axes(mano)
    q0 = init_params(kind)
    th0 = theta_from_params(mano, q0, ax)
    J0 = RG.template_joints(mano, th0, 1.0)
    R0, o0, _ = RG.grip_initial(J0, mano.n_rest, kind)
    if kind == "pen":
        # 直板起点（11-13 重摆）：拍面在手心前方往下垂、和手长轴约 35°（往掌侧前倾），三指尖从后面压拍背；
        # 食指从拍子上沿钩到正手面；拍柄从拍肩往上往后穿过虎口（虎口在柄上离拍肩约 3 cm）。
        # 原来的起点让拍柄横着从手边伸出去，解出来四指都压在拍背、拇指食指没在正手面。
        p0 = unit(J0[9] - J0[0])
        yv = unit(np.cos(np.radians(35.0)) * p0 + np.sin(np.radians(35.0)) * mano.n_rest)
        zv = unit(mano.n_rest - np.dot(mano.n_rest, yv) * yv)
        R0 = RG._frame(yv, zv)
        o0 = 0.5 * (J0[2] + J0[5]) + yv * 0.03
    s_ht = RG.RK["handle_t"] / 2.0
    s_hw = RG.RK["handle_w"] / 2.0
    s_h = 0.5 * (s_ht + s_hw)
    face = RG.FINGER_R + RG.RK["blade_t"] / 2.0
    p_axis = unit(J0[9] - J0[0])

    st = {"R0": R0, "o0": o0}

    def unpack(x):
        th = theta_from_params(mano, x[:NP], ax)
        Rr = exp_so3(x[NP:NP + 3]) @ st["R0"]
        oo = st["o0"] + x[NP + 3:NP + 6]
        return th, Rr, oo

    def res(x):
        th, Rr, oo = unpack(x)
        V, J = mano.forward(mano.Rs_of(np.eye(3), th), verts=True)
        P = lambda X: (np.atleast_2d(X) - oo) @ Rr
        W = 0.5 * (J[2] + J[5])
        out = [300.0 * RG._solid_depth(P(V), kind, margin=0.0015)]          # 不穿模
        if kind == "shake":
            wrap = [0.5 * (J[a] + J[b]) for a, b in ((9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20))]
            out.append(40.0 * (RG._dist_to_axis(np.asarray(wrap), oo, Rr, kind) - (s_h + RG.FINGER_R)))   # 三指绕柄
            palm = np.asarray([J[9], J[13], J[17], J[0] + 0.35 * (J[17] - J[0])])
            out.append(30.0 * (RG._dist_to_axis(palm, oo, Rr, kind) - (s_h + RG.PALM_HALF)))             # 柄贴掌心
            out.append(60.0 * (RG._dist_to_axis(W[None], oo, Rr, kind) - (s_h + 0.5 * RG.FINGER_R)))      # 虎口顶柄
            back = np.asarray([0.5 * (J[5] + J[6]), J[6], 0.5 * (J[6] + J[7]), J[7]])
            out.append(60.0 * (P(back)[:, 2] + face))                                                     # 食指贴反手面
            front = np.asarray([0.5 * (J[3] + J[4]), J[4]])
            out.append(30.0 * (P(front)[:, 2] - face))                                                    # 拇指搭正手面
            yy = np.r_[P(back)[:, 1], P(front)[:, 1]]
            out.append(30.0 * np.clip(-0.005 - yy, 0, None) + 30.0 * np.clip(yy - 0.09, 0, None))
        else:
            # 直板（用户 11-13 定）：中指、无名指、小指三根**并排贴在拍背上（不是重叠），指尖一定压在拍背上**；
            # 横板这三根是握在拍柄上——两种握法最大的区别。拇指、食指在正手面钳住拍肩；拍柄穿过虎口。
            L = RG.RK["handle_len_pen"]
            cy = RG.RK["blade_h"] / 2 - RG.RK["shoulder"]
            tips = np.asarray([J[12], J[16], J[20]])                                                        # 指尖（皮肤上的点）
            pt = P(tips)
            out.append(80.0 * (pt[:, 2] + RG.RK["blade_t"] / 2 + 0.001))                                   # 三个指尖压在拍背上
            rt = np.sqrt((pt[:, 0] / (RG.RK["blade_w"] / 2)) ** 2 + ((pt[:, 1] - cy) / (RG.RK["blade_h"] / 2)) ** 2)
            out.append(40.0 * np.clip(rt - 0.88, 0, None) * RG.RK["blade_h"] / 2)                           # 在拍面轮廓里
            out.append(40.0 * np.clip(0.012 - pt[:, 1], 0, None))                                           # 在拍面上、不是拍柄旁
            pads = np.asarray([0.5 * (J[11] + J[12]), 0.5 * (J[15] + J[16]), 0.5 * (J[19] + J[20])])      # 远节指腹也靠上去
            out.append(20.0 * np.clip(P(pads)[:, 2] + face + 0.004, 0, None) + 20.0 * np.clip(-(P(pads)[:, 2] + face) - 0.012, 0, None))
            out.append(60.0 * (RG._dist_to_axis(W[None], oo, Rr, kind) - (s_h + 0.5 * RG.FINGER_R)))      # 柄穿虎口
            yw = P(W)[0, 1]
            out.append(np.atleast_1d(60.0 * (np.clip(-L + 0.008 - yw, 0, None) + np.clip(yw + 0.003, 0, None))))   # 虎口卡在柄上
            front = np.asarray([J[4], 0.5 * (J[3] + J[4]), 0.5 * (J[6] + J[7])])                           # 拇指尖、拇指远节、食指中节
            out.append(np.r_[40.0, 30.0, 40.0] * (P(front)[:, 2] - np.r_[RG.RK["blade_t"] / 2 + 0.001, face, face]))   # 钳在正手面
            yf = P(front)[:, 1]
            out.append(30.0 * np.clip(-0.015 - yf, 0, None) + 30.0 * np.clip(yf - 0.03, 0, None))          # 在拍肩附近
            # 拇指、食指分在拍柄两边（钳形：拇指压一侧拍肩、食指压另一侧拍肩）
            xf = P(np.asarray([J[4], 0.5 * (J[6] + J[7])]))[:, 0]
            out.append(np.atleast_1d(40.0 * np.clip(xf[0] * xf[1] / 0.01 + 0.3, 0, None) * 0.01))
            # 不再要求"正手面朝掌心"、"柄尾露在手背侧"：直板是手从上方扣住拍子上沿，这两条是负责人猜的、和用户给的规则冲突
        out.append(np.atleast_1d(3.0 * np.clip(0.3 - np.dot(Rr[:, 1], p_axis), 0, None)))   # 拍头朝手的远端
        out.append(0.01 * (x[:NP] - q0))                                    # 每偏 10° 记 0.1
        out.append(np.r_[0.02 * x[NP:NP + 3], 2.0 * x[NP + 3:NP + 6]])
        return np.concatenate([np.atleast_1d(r).ravel() for r in out])

    lo, hi = bounds_params()
    x0 = np.r_[q0, np.zeros(6)]
    lb = np.r_[lo, np.full(3, -np.pi), np.full(3, -0.1)]
    ub = np.r_[hi, np.full(3, np.pi), np.full(3, 0.1)]
    starts = [(R0, o0)]
    if kind == "pen":                                                  # 直板多起点：前倾角 × 绕拍柄转 × 拍肩离虎口
        starts = []
        p0 = unit(J0[9] - J0[0])
        for beta in (20.0, 45.0, 70.0, 90.0):
            yv = unit(np.cos(np.radians(beta)) * p0 + np.sin(np.radians(beta)) * mano.n_rest)
            zv = unit(mano.n_rest - np.dot(mano.n_rest, yv) * yv)
            for roll in (-60.0, -30.0, 0.0, 30.0, 60.0):
                Rb = exp_so3(yv * np.radians(roll)) @ RG._frame(yv, zv)
                for dsh in (0.02, 0.035):
                    starts.append((Rb, 0.5 * (J0[2] + J0[5]) + yv * dsh))
    best = None
    for Rs_, os_ in starts:
        st["R0"], st["o0"] = Rs_, os_
        s_ = least_squares(res, x0, bounds=(lb, ub), diff_step=1e-3, max_nfev=iters,
                           x_scale=np.r_[np.full(NP, 10.0), np.full(3, 0.3), np.full(3, 0.02)])
        if best is None or s_.cost < best[0].cost:
            best = (s_, Rs_, os_)
    sol = best[0]
    st["R0"], st["o0"] = best[1], best[2]
    th, Rr, oo = unpack(sol.x)
    V, J = mano.forward(mano.Rs_of(np.eye(3), th), verts=True)
    frac, dep = RG.penetration(V, Rr, oo, kind)
    W = 0.5 * (J[2] + J[5])
    q = sol.x[:NP]
    rep = dict(kind=kind, cost=round(float(sol.cost), 4), nfev=int(sol.nfev),
               穿模顶点比例=round(frac, 4), 最深穿入_mm=round(dep * 1000, 1),
               虎口到柄轴_mm=round(float(RG._dist_to_axis(W[None], oo, Rr, kind)[0] * 1000), 1),
               关节角_度=dict(食指=[int(round(v)) for v in q[0:4]], 中指=[int(round(v)) for v in q[4:8]],
                           无名指=[int(round(v)) for v in q[8:12]], 小指=[int(round(v)) for v in q[12:16]],
                           拇指=[int(round(v)) for v in q[16:21]]),
               拍柄与手长轴夹角_度=round(float(np.degrees(np.arccos(np.clip(np.dot(Rr[:, 1], p_axis), -1, 1)))), 1))
    if kind == "shake":
        Pp = (np.asarray([J[6], J[7]]) - oo) @ Rr
        rep["食指到反手面_mm"] = [round(float(-z * 1000 - face * 1000), 1) for z in Pp[:, 2]]
    else:
        Pt = (np.asarray([J[12], J[16], J[20]]) - oo) @ Rr
        cy = RG.RK["blade_h"] / 2 - RG.RK["shoulder"]
        rt = np.sqrt((Pt[:, 0] / (RG.RK["blade_w"] / 2)) ** 2 + ((Pt[:, 1] - cy) / (RG.RK["blade_h"] / 2)) ** 2)
        rep["三指尖到拍背_mm"] = [round(float(-z * 1000 - RG.RK["blade_t"] / 2 * 1000), 1) for z in Pt[:, 2]]
        rep["三指尖在拍面轮廓里_椭圆半径"] = [round(float(v), 2) for v in rt]
        rep["三指尖离拍肩_mm"] = [round(float(v * 1000)) for v in Pt[:, 1]]
        Pf = (np.asarray([J[4], 0.5 * (J[6] + J[7])]) - oo) @ Rr
        rep["拇指尖_食指中节到正手面_mm"] = [round(float(Pf[0, 2] * 1000 - RG.RK["blade_t"] / 2 * 1000), 1), round(float((Pf[1, 2] - face) * 1000), 1)]
        rep["虎口在柄上_离拍肩_mm"] = round(float(((W - oo) @ Rr)[1] * 1000))
        rep["柄尾在手背侧_mm"] = round(float(-np.dot(oo + Rr[:, 1] * (-RG.RK["handle_len_pen"]) - W, mano.n_rest) * 1000))
    rep["q"] = [round(float(v), 3) for v in q]                          # 解剖参数原值（握拍调整台的初始值）
    return th, Rr, oo, rep


def render(mano, grips, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
    E = mano.E_rest
    # (屏幕 x, 屏幕 y, 朝向观众)；E 的列 = (手背向, 手长轴, 拇指向)，右手系
    views = {"从手心看": (E[:, 2], E[:, 1], -E[:, 0]), "从拇指侧看": (E[:, 0], E[:, 1], E[:, 2]),
             "从手背看": (-E[:, 2], E[:, 1], E[:, 0]), "从指尖看": (E[:, 2], E[:, 0], E[:, 1])}
    fig, axes = plt.subplots(len(grips), len(views), figsize=(4.2 * len(views), 4.6 * len(grips)))
    for ri, (kind, (th, Rr, oo, rep)) in enumerate(grips.items()):
        V, J = mano.forward(mano.Rs_of(np.eye(3), th), verts=True)
        geo = RG.racket_outline(kind, n=48)
        blade = geo["blade"] @ Rr.T + oo
        L = RG.RK["handle_len_shake"] if kind == "shake" else RG.RK["handle_len_pen"]
        # 拍柄画成方条的 4 条棱
        hw, ht = RG.RK["handle_w"] / 2, RG.RK["handle_t"] / 2
        box = np.array([[sx * hw, y, sz * ht] for y in (-L, 0.0) for sx in (-1, 1) for sz in (-1, 1)]) @ Rr.T + oo
        bad = RG._solid_depth((V - oo) @ Rr, kind) > 0
        for ci, (vn, (ax_x, ax_y, ax_d)) in enumerate(views.items()):
            ax = axes[ri, ci]
            prj = lambda X: np.stack([X @ ax_x, X @ ax_y], -1)
            items = []
            tri = V[mano.faces]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            shade = 0.35 + 0.6 * np.abs(n @ unit(ax_d))
            for i in range(len(tri)):
                c = (0.85, 0.15, 0.15) if bad[mano.faces[i]].any() else (0.93 * shade[i], 0.76 * shade[i], 0.66 * shade[i])
                items.append((float(tri[i] @ ax_d @ np.ones(3) / 3), prj(tri[i]), c, 1.0))
            bd = float((blade @ ax_d).mean())
            items.append((bd, prj(blade), (0.2, 0.45, 0.75), 0.55))
            for f in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
                q = box[list(f)]
                items.append((float((q @ ax_d).mean()), prj(q), (0.45, 0.3, 0.2), 0.85))
            items.sort(key=lambda it: it[0])
            for _, poly, col, al in items:
                ax.add_collection(PolyCollection([poly], facecolors=[col + (al,)], edgecolors="none"))
            ax.autoscale()
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title("%s · %s" % ({"shake": "横板", "pen": "直板"}[kind], vn), fontsize=11)
        axes[ri, 0].set_ylabel("穿模 %.1f%% / 最深 %.1f mm" % (rep["穿模顶点比例"] * 100, rep["最深穿入_mm"]))
    fig.tight_layout()
    fig.savefig(out_png, dpi=95)
    return out_png


def main():
    mano = HM.Mano()
    os.makedirs(OUT, exist_ok=True)
    grips = {}
    for kind in ("shake", "pen"):
        th, Rr, oo, rep = solve(mano, kind)
        grips[kind] = (th, Rr, oo, rep)
        with open(os.path.join(OUT, "grip_%s.json" % kind), "w", encoding="utf-8") as f:
            json.dump(dict(theta=[round(float(v), 6) for v in th], R=np.round(Rr, 6).tolist(),
                           o=[round(float(v), 6) for v in oo], report=rep, handedness="right",
                           note="拍子坐标系：原点=肩，y 沿拍柄指向拍头，z=正手面法向；手系=MANO 右手、腕原点、scale=1"),
                      f, ensure_ascii=False, indent=1)
        print(kind, json.dumps(rep, ensure_ascii=False), flush=True)
    if "--render" in sys.argv:
        print(render(mano, grips, os.path.join(OUT, "标准握拍手.png")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
