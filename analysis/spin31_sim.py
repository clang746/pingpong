# -*- coding: utf-8 -*-
"""任务-031 第 3 步：乒乓球物理仿真器（自研 ODE 版，numpy 成批算）。

做什么
  在球台坐标系（见 spin31_common.py）里积分球的运动：
      dv/dt = g − k_d·|v|·v + k_m·(ω×v)
      dω/dt = −k_w·ω
  台面弹跳用「滑动/滚动」两种情况的冲量模型（Garwin 1969 / Nakashima 2010 思路）；
  挂网、落地、出界都标出来。RK4 步长 1 ms，单条最长 1.5 s。
  所有参数成批向量化（N 条球一起算），用于第 4 步批量造数据。

命令
  python analysis/spin31_sim.py --selftest        # 自测 a–e（f 需要 mujoco，服务器跑）
  python analysis/spin31_sim.py --demo            # 画一条典型轨迹的数值表（无图）

参数表（值 / 单位 / 出处 / 不确定度）
  g        9.81 m/s²          标准重力                    -
  m        2.7 g  r=20 mm     ITTF 器材规定                -
  I        (2/3)·m·r²         薄球壳（乒乓空调球）力学标准  -
  ρ        1.225 kg/m³        海平面 20°C，与原版 MuJoCo 一致 (mujocosimulation.py:63)  ±5%
  C_D      0.40–0.50          旋转球阻力系数文献常见范围（Mehta 1985 综述量级；
                              原版 MuJoCo 椭球模型的钝体系 0.235 是另一种公式，不可直接比） ±0.05
  C_S      0.6–1.5            Magnus 升力对自旋参数 S=rω/|v| 的线性斜率
                              （Nathan 2008, Am. J. Phys. 76:119 棒球数据斜率≈1.2；
                              乒乓球具体值不确定 → 随机化让模型不依赖单一值） ±50%
  e        0.87–0.92          ITTF：30.5 cm 落下弹起 23–26 cm → e=√(h/H)  ±0.02
  μ        0.15–0.35          球-台摩擦（冲量模型文献量级；具体值不确定 → 随机化） ±0.1
  k_w      0（默认）          转速衰减无可靠文献值 → 设 0 并写明；留参数位

输出格式（simulate_batch 返回）
  pos (N,T,3) 米（终止后 NaN）；vel/omega 同形；t (T,) 秒；
  events: list[dict]，每球一条：bounce_times (秒)、bounce_points (米)、
          net_fault、ground_hit、out_of_bound、t_end。

自测（--selftest，每条打 PASS/FAIL 和数字）
  a 无空气不转 vs 解析抛物线 <1 mm     b 只有阻力收尾速度 vs √(g/k_d)
  c 旋转符号：上旋先落、下旋后落、侧旋往 ẑ×d̂ 偏
  d 弹跳：上旋弹起后水平速度变大、下旋变小
  e 无空气弹跳能量比 ≈ e²
  f 与原版 MuJoCo 交叉比（需要 mujoco，服务器端 --selftest-mj）
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.spin31_common import (TABLE_LENGTH, TABLE_WIDTH, TABLE_HEIGHT,
                                    NET_HEIGHT, NET_Y_HALF, BALL_RADIUS,
                                    BALL_MASS, G, RHO_AIR, FLOOR_Z)

DT = 1e-3          # 积分步长（秒）
T_MAX = 1.5        # 单条最长（秒）
CONTACT_Z = BALL_RADIUS   # 球心触台高度（台面 z=0）

# 出界判定照原版（mujocosimulation.py:177 的 |x|>4、|y|>2 换算到台中心坐标系）
OUT_X = 4.0
OUT_Y = 2.0


def kd(CD, rho=RHO_AIR, m=BALL_MASS, r=BALL_RADIUS):
    """阻力一次系数：F = k_d·|v|·v → k_d = ρ·C_D·A/(2m)。"""
    A = np.pi * r * r
    return rho * CD * A / (2.0 * m)


def vt_terminal(CD, rho=RHO_AIR, m=BALL_MASS, r=BALL_RADIUS):
    """收尾速度 √(2mg/(ρ C_D A)) = √(g/k_d)。"""
    return np.sqrt(2.0 * m * G / (rho * CD * np.pi * r * r))


class SimParams:
    """每球一组参数（存成 (N,) 数组即可向量化）。"""

    def __init__(self, CD=0.45, CS=1.0, e=0.89, mu=0.25, kw=0.0,
                 rho=RHO_AIR, m=BALL_MASS, r=BALL_RADIUS):
        self.CD, self.CS, self.e, self.mu, self.kw = CD, CS, e, mu, kw
        self.rho, self.m, self.r = rho, m, r

    def as_dict(self):
        return dict(CD=self.CD, CS=self.CS, e=self.e, mu=self.mu, kw=self.kw,
                    rho=self.rho, m=self.m, r=self.r)


def _accel(v, w, p):
    """v,w: (N,3)；p: SimParams（标量或 (N,) 数组）。返回 dv/dt, dw/dt。"""
    N = len(v)
    kd_ = np.broadcast_to(np.asarray(kd(p.CD, p.rho, p.m, p.r), float), (N,))
    # Magnus：F = km·(ω×v)，km = ½ρA·C_S·r（C_S 是 C_L 对自旋参数 S=rω/|v| 的斜率，
    # 见参数表）；加速度要除以质量。等价形式：a = ½ρA·C_S·r/m ·(ω×v)。
    km_acc = np.broadcast_to(
        np.asarray(0.5 * p.rho * (np.pi * p.r ** 2) * p.CS * p.r / p.m, float), (N,))
    a = np.empty_like(v)
    a[:, 0] = 0.0
    a[:, 1] = 0.0
    a[:, 2] = -G
    a -= kd_[:, None] * np.linalg.norm(v, axis=1, keepdims=True) * v
    a += km_acc[:, None] * np.cross(w, v)
    dw = -p.kw * w
    return a, dw


def _rk4_step(x, v, w, p, dt):
    """完整 RK4：状态 (x,v,w)，dx/dt=v。返回 (x_new, v_new, w_new)。"""
    k1v, k1w = _accel(v, w, p);                k1x = v
    k2v, k2w = _accel(v + 0.5 * dt * k1v, w + 0.5 * dt * k1w, p); k2x = v + 0.5 * dt * k1v
    k3v, k3w = _accel(v + 0.5 * dt * k2v, w + 0.5 * dt * k2w, p); k3x = v + 0.5 * dt * k2v
    k4v, k4w = _accel(v + dt * k3v, w + dt * k3w, p);             k4x = v + dt * k3v
    x_new = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
    v_new = v + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
    w_new = w + dt / 6.0 * (k1w + 2 * k2w + 2 * k3w + k4w)
    return x_new, v_new, w_new


class _PSub:
    """按 idx 切出子批参数（数组参数切对应位置，标量原样）。"""
    def __init__(self, p, idx):
        self._p, self._idx = p, idx
    def __getattr__(self, k):
        v = getattr(self._p, k)
        v = np.asarray(v)
        if v.ndim == 0:
            return float(v)
        return v[self._idx]


class _P1:
    """取整批参数里的第 gi 个，退化成标量，供单球 _bounce 用。"""
    def __init__(self, p, gi):
        for k in ("CD", "CS", "e", "mu", "kw", "rho", "m", "r"):
            v = getattr(p, k)
            v = np.asarray(v)
            setattr(self, k, float(v.ravel()[gi]) if v.ndim else float(v))


def _bounce(v, w, p):
    """台面冲量弹跳（z 用 CONTACT_Z 判触）。v,w: (N,3) 触台瞬间的值。原地更新。

    接触点=球底；接触点水平速度 u = v_xy − r·(ω_y, −ω_x)（推导见文件头注释）。
    冲量 P 后：u' = u + (5/2)·P/m（薄球壳 I=2/3·m·r²）。
    滚动（粘着）：|P_need| = (2/5)·m·|u| ≤ μ·m·(1+e)|v_z|，取 P=−(2/5)m·u；
    滑动：|P| = μ·m·(1+e)|v_z|，方向 −û。
    Δω = (3/(2 m r))·(P_y, −P_x, 0)。
    """
    m, r = p.m, p.r
    I = (2.0 / 3.0) * m * r * r
    vz = v[:, 2]
    ux = v[:, 0] - r * w[:, 1]
    uy = v[:, 1] + r * w[:, 0]
    u = np.stack([ux, uy], axis=1)
    un = np.linalg.norm(u, axis=1)
    jt = p.mu * m * (1.0 + p.e) * np.abs(vz)          # 可用摩擦冲量大小
    p_stick = (2.0 / 5.0) * m * un                    # 粘着所需冲量
    stick = p_stick <= jt
    P = np.zeros_like(u)
    # 滑动
    slide = ~stick & (un > 1e-12)
    P[slide] = -jt[slide, None] * u[slide] / un[slide, None]
    # 粘着
    P[stick] = -(2.0 / 5.0) * m * u[stick]
    v[:, 0] += P[:, 0] / m
    v[:, 1] += P[:, 1] / m
    v[:, 2] = -p.e * vz
    w[:, 0] += (3.0 * P[:, 1]) / (2.0 * m * r)
    w[:, 1] += -(3.0 * P[:, 0]) / (2.0 * m * r)


def simulate_batch(pos0, vel0, omg0, params, dt=DT, t_max=T_MAX):
    """成批仿真。参数形状 (N,3) / SimParams。

    终止条件（每球独立，终止后该球记录 NaN）：
      第二次台面弹跳（对方或己方都算——切段在第 4 步做）、挂网、落地、出界、t_max。
    返回 pos, vel, omg (N,T,3)、t (T,)、events list[dict]。
    """
    pos0 = np.atleast_2d(np.asarray(pos0, float))
    vel0 = np.atleast_2d(np.asarray(vel0, float))
    omg0 = np.atleast_2d(np.asarray(omg0, float))
    N = len(pos0)
    T = int(round(t_max / dt)) + 1
    if not isinstance(params, SimParams):
        params = SimParams(**params)
    pos = np.full((N, T, 3), np.nan)
    vel = np.full((N, T, 3), np.nan)
    omg = np.full((N, T, 3), np.nan)
    t_grid = np.arange(T) * dt

    x = pos0.copy(); v = vel0.copy(); w = omg0.copy()
    active = np.ones(N, bool)
    nbounce = np.zeros(N, int)
    events = [dict(bounce_times=[], bounce_points=[], net_fault=False,
                   ground_hit=False, out_of_bound=False, t_end=None) for _ in range(N)]
    pos[:, 0] = x; vel[:, 0] = v; omg[:, 0] = w

    for k in range(T - 1):
        if not active.any():
            break
        idx = np.where(active)[0]
        x_new = x.copy(); v_new = v.copy(); w_new = w.copy()
        xn, vn, wn = _rk4_step(x[idx], v[idx], w[idx], _PSub(params, idx), dt)
        x_new[idx] = xn; v_new[idx] = vn; w_new[idx] = wn

        # ---- 事件检测（只对 active 球）----
        zi = x[idx, 2]; zn = x_new[idx, 2]
        vi = v[idx]; vn2 = v_new[idx]
        # 台面弹跳：z 下穿 CONTACT_Z
        cross = (zi > CONTACT_Z) & (zn <= CONTACT_Z) & (vi[:, 2] < 0)
        for j in np.where(cross)[0]:
            gi = idx[j]
            # 线性插值找精确触台时刻
            f = (zi[j] - CONTACT_Z) / max(zi[j] - zn[j], 1e-12)
            t_hit = t_grid[k] + f * dt
            v_hit = vi[j] + f * (vn2[j] - vi[j])
            w_hit = w[gi] + f * (w_new[gi] - w[gi])
            x_hit = x[gi] + f * (x_new[gi] - x[gi])
            events[gi]["bounce_times"].append(round(float(t_hit), 6))
            events[gi]["bounce_points"].append([float(x_hit[0]), float(x_hit[1])])
            # 在触台瞬间做冲量，再飞剩余 (1-f)·dt；结果写进「新状态」数组
            vv = v_hit[None, :].copy(); ww = w_hit[None, :].copy()
            _bounce(vv, ww, _P1(params, gi))
            dt_rest = (1.0 - f) * dt
            an, aw = _accel(vv, ww, _P1(params, gi))
            vv2 = vv + dt_rest * an
            v_new[gi] = vv2[0]
            w_new[gi] = ww[0]
            x_new[gi] = x_hit + dt_rest * vv[0]
            nbounce[gi] += 1
            if nbounce[gi] >= 2:
                active[gi] = False
                events[gi]["t_end"] = float(t_grid[k + 1])
        # 挂网：x 变号时 z 低于网高
        xi = x[idx, 0]; xn = x_new[idx, 0]
        crossed_net = (xi * xn < 0) & (x_new[idx, 2] < NET_HEIGHT) & \
                      (np.abs(x_new[idx, 1]) <= NET_Y_HALF)
        for j in np.where(crossed_net)[0]:
            gi = idx[j]
            if not events[gi]["net_fault"]:
                events[gi]["net_fault"] = True
                active[gi] = False
                events[gi]["t_end"] = float(t_grid[k + 1])
        # 落地
        ground = x_new[idx, 2] < (FLOOR_Z + BALL_RADIUS)
        for j in np.where(ground & np.array([active[gi] for gi in idx]))[0]:
            gi = idx[j]
            events[gi]["ground_hit"] = True
            active[gi] = False
            events[gi]["t_end"] = float(t_grid[k + 1])
        # 出界
        outb = (np.abs(x_new[idx, 0]) > OUT_X) | (np.abs(x_new[idx, 1]) > OUT_Y)
        for j in np.where(outb & np.array([active[gi] for gi in idx]))[0]:
            gi = idx[j]
            events[gi]["out_of_bound"] = True
            active[gi] = False
            events[gi]["t_end"] = float(t_grid[k + 1])

        x, v, w = x_new, v_new, w_new
        pos[:, k + 1] = x; vel[:, k + 1] = v; omg[:, k + 1] = w
        # 终止球不再写 NaN 覆盖：把刚终止的球最后一列之后的都置 NaN（初始就是 NaN）
    for gi in range(N):
        if events[gi]["t_end"] is None:
            events[gi]["t_end"] = float(t_grid[-1])
        te = events[gi]["t_end"]
        k_end = min(int(round(te / dt)) + 1, T)
        pos[gi, k_end:] = np.nan; vel[gi, k_end:] = np.nan; omg[gi, k_end:] = np.nan
    return pos, vel, omg, t_grid, events


def simulate_one(pos0, vel0, omg0, params=None, **kw):
    if params is None:
        params = SimParams(**kw)
        kw = {}
    pos, vel, omg, t, ev = simulate_batch(pos0, vel0, omg0, params, **kw)
    return pos[0], vel[0], omg[0], t, ev[0]


# ---------------------------------------------------------------- 自测
def _selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS" if cond else "FAIL"), name, detail)
        ok = ok and bool(cond)

    p0 = SimParams(CD=0.0, CS=0.0, e=0.9, mu=0.25)

    # a) 无空气不转：抛物线 <1 mm（0.5 s，不触台）
    x0 = np.array([-1.0, 0.2, 1.6]); v0 = np.array([3.0, -0.5, 1.0])
    pos, vel, _, t, ev = simulate_one(x0, v0, [0, 0, 0], p0, t_max=0.5)
    T = np.isfinite(pos[:, 0])
    ana = x0[None, :] + v0[None, :] * t[:, None] + 0.5 * np.array([0, 0, -G]) * t[:, None] ** 2
    err = np.nanmax(np.abs(pos[T][:len(ana[T])] - ana[T]))
    check("a 抛物线<1mm", err < 1e-3, "max err %.3f mm" % (err * 1e3))

    # b) 只有阻力：收尾速度（从 50 m 高落，3 s 内不触地）
    p1 = SimParams(CD=0.5, CS=0.0)
    pos, vel, _, t, ev = simulate_one([0, 0, 50.0], [0, 0, 0], [0, 0, 0], p1, t_max=3.0)
    fin = vel[-1][2]
    vt = vt_terminal(0.5)
    ana = -vt * np.tanh(G * 3.0 / vt)   # v(t)=−vt·tanh(gt/vt)
    check("b 收尾速度", abs(fin - ana) < 0.02 * vt,
          "sim %.3f vs 解析 %.3f (vt=%.3f)" % (fin, ana, vt))

    # c) 旋转符号：同初速，上旋先落台、下旋后落台、侧旋往 +y（d̂=x̂ 时 ẑ×d̂=ŷ）
    x0 = np.array([-1.37, 0, 1.0]); v0 = np.array([6.0, 0, -1.0])
    w0s = {"none": [0, 0, 0], "top": [0, 200, 0], "back": [0, -200, 0], "side": [0, 0, 200]}
    bt = {}
    land_y = {}
    for k2, w0 in w0s.items():
        pos, vel, _, t, ev = simulate_one(x0, v0, w0, SimParams(CD=0.45, CS=1.0, e=0.89, mu=0.25))
        bt[k2] = ev["bounce_times"][0] if ev["bounce_times"] else None
        land_y[k2] = ev["bounce_points"][0][1] if ev["bounce_points"] else None
    check("c 上旋先落", bt["top"] < bt["none"], "top %.3f none %.3f" % (bt["top"], bt["none"]))
    check("c 下旋后落", bt["back"] > bt["none"], "back %.3f none %.3f" % (bt["back"], bt["none"]))
    check("c 侧旋偏+y", land_y["side"] > land_y["none"],
          "side y=%.3f none y=%.3f" % (land_y["side"], land_y["none"]))

    # d) 弹跳后水平速度：上旋变快、下旋变慢（取弹后第一帧有限值）
    res = {}
    for k2 in ("top", "back"):
        pos, vel, omg, t, ev = simulate_one(x0, v0, w0s[k2], SimParams(CD=0.45, CS=1.0, e=0.89, mu=0.3))
        j = np.searchsorted(t, ev["bounce_times"][0])
        pre = vel[j - 1][0]
        post = None
        for jj in range(j, len(t)):
            if np.isfinite(vel[jj, 0]):
                post = vel[jj, 0]
                break
        res[k2] = (pre, post)
    check("d 上旋弹后更快", res["top"][1] > res["top"][0] + 0.05,
          "pre %.2f post %.2f" % res["top"])
    check("d 下旋弹后更慢", res["back"][1] < res["back"][0] - 0.05,
          "pre %.2f post %.2f" % res["back"])

    # e) 无空气弹跳能量比 ≈ e²（竖直分量）
    p2 = SimParams(CD=0.0, CS=0.0, e=0.9, mu=0.0)
    pos, vel, _, t, ev = simulate_one(np.array([0, 0, 1.5]), [0, 0, 0], [0, 0, 0], p2, t_max=2.0)
    j = np.searchsorted(t, ev["bounce_times"][0])
    vz_pre = vel[j - 1][2]
    vz_post = None
    for jj in range(j, len(t)):
        if np.isfinite(vel[jj, 2]):
            vz_post = vel[jj, 2]
            break
    ratio = (vz_post / vz_pre) ** 2
    check("e 能量比≈e²", abs(ratio - p2.e ** 2) < 0.01, "ratio %.4f e² %.4f" % (ratio, p2.e ** 2))

    print("ALL", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(_selftest())
    if a.demo:
        pos, vel, omg, t, ev = simulate_one(
            [-1.5, 0.3, 1.0], [7.0, 0, -0.5], [0, 150, 0],
            SimParams(CD=0.45, CS=1.0, e=0.89, mu=0.25))
        for k in range(0, len(t), 50):
            if np.isfinite(pos[k, 0]):
                print("t=%.2f x=%+.3f y=%+.3f z=%+.3f  |v|=%.1f  |w|=%.0f" %
                      (t[k], pos[k, 0], pos[k, 1], pos[k, 2],
                       np.linalg.norm(vel[k]), np.linalg.norm(omg[k])))
        print("events:", ev)
        raise SystemExit(0)
    print(__doc__)
