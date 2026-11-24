#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
乒乓球飞行物理仿真(方案 Tier 3 延伸:过网/上桌预测)。

原理(不是机器学习,是牛顿力学):
    已知球某一时刻的位置、速度、旋转,数值积分运动方程:
        a = g + 空气阻力 + 马格努斯力(旋转产生的升力/坠力)
    即可外推整条飞行轨迹,判断:过不过网、落不落在台面上、落点在哪。

模型(文献标准形式):
    a = g_vec - kd*|v|*v + km*(ω × v)
    kd = 0.5*ρ*Cd*A/m   (阻力系数项, 本参数下 ≈ 0.112 m⁻¹, 与文献 ~0.12 一致)
    km = 0.5*ρ*A*r/m    (马格努斯项,   本参数下 ≈ 5.6e-3,  与文献 ~4.9e-3 同量级)

坐标系:
    x: 沿球台长边,击球方在 x<0 一侧向 +x 打; 网在 x=1.37m
    y: 高于台面的高度(台面 y=0)
    z: 横向(台面中线 z=0, 半宽 0.7625m)

⚠️ 诚实边界:
    - Cd/升力模型是文献近似值,精确到"判断过网/上桌、落点误差十几厘米"量级,
      不是毫米级弹道学。方案要求的验证(已知发球机/测速枪)仍不可跳过。
    - 反推"旋转"(由轨迹反解 ω)是另一个模块(难度更高),本模块只做正向仿真。

用法:
    python ball_flight.py --selftest                     # 自检(解析解对照+物理定性)
    python ball_flight.py --v0 6 --angle 5 --height 0.3 --spin 3000 --plot out.png
        (从 x=-0.3, 高于台面 0.3m, 以 6m/s、仰角 5°、上旋 3000rpm 击出)
"""

import argparse
import sys

import numpy as np

# 物理常数(标准 40mm 乒乓球)
M = 0.0027          # kg
R = 0.020           # m
A = np.pi * R ** 2  # m^2
RHO = 1.204         # kg/m^3 (20°C)
CD = 0.40           # 阻力系数(文献 0.36~0.5)
G = 9.81

KD = 0.5 * RHO * CD * A / M
KM = 0.5 * RHO * A * R / M

# 球台几何(国际标准)
TABLE_LEN = 2.74
TABLE_HALF_W = 0.7625
NET_X = TABLE_LEN / 2       # 1.37
NET_H = 0.1525


def accel(v, omega):
    """v: 速度向量, omega: 角速度向量(rad/s)。返回加速度。"""
    speed = np.linalg.norm(v)
    drag = -KD * speed * v
    magnus = KM * np.cross(omega, v)
    return np.array([0.0, -G, 0.0]) + drag + magnus


def simulate(p0, v0, omega=(0, 0, 0), dt=0.001, t_max=3.0, drag=True, magnus=True):
    """RK4 数值积分。返回 dict: 轨迹、过网信息、落点、判定。

    p0/v0: 3 维 (x, y, z),y 为高于台面的高度。omega: rad/s。
    """
    p = np.array(p0, dtype=float)
    v = np.array(v0, dtype=float)
    w = np.array(omega, dtype=float)

    def f(state):
        pp, vv = state[:3], state[3:]
        aa = accel(vv, w) if (drag or magnus) else np.array([0.0, -G, 0.0])
        if not drag or not magnus:
            aa = np.array([0.0, -G, 0.0])
            if drag:
                aa += -KD * np.linalg.norm(vv) * vv
            if magnus:
                aa += KM * np.cross(w, vv)
        return np.concatenate([vv, aa])

    state = np.concatenate([p, v])
    traj = [state.copy()]
    t = 0.0
    net_clearance = None
    landing = None
    while t < t_max:
        k1 = f(state)
        k2 = f(state + dt / 2 * k1)
        k3 = f(state + dt / 2 * k2)
        k4 = f(state + dt * k3)
        new = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        # 过网检测(x 跨越 NET_X)
        if net_clearance is None and state[0] < NET_X <= new[0]:
            frac = (NET_X - state[0]) / (new[0] - state[0])
            y_at_net = state[1] + frac * (new[1] - state[1])
            net_clearance = y_at_net - NET_H
        # 落台面高度检测(y 下穿 0 且在下降)
        if state[1] > 0 >= new[1]:
            frac = state[1] / (state[1] - new[1])
            landing = state[:3] + frac * (new[:3] - state[:3])
            traj.append(new.copy())
            break
        state = new
        traj.append(state.copy())
        t += dt

    traj = np.array(traj)
    crosses_net = net_clearance is not None and net_clearance > 0
    lands_on_table = (landing is not None
                      and NET_X < landing[0] <= TABLE_LEN
                      and abs(landing[2]) <= TABLE_HALF_W)
    return {
        "trajectory": traj,
        "net_clearance_m": net_clearance,
        "landing": landing,
        "crosses_net": crosses_net,
        "lands_on_table": bool(crosses_net and lands_on_table),
        "hits_net": net_clearance is not None and net_clearance <= 0,
    }


def rpm_to_omega(rpm, kind="topspin"):
    """转速转角速度向量。上旋: 沿 -z 轴(使球向下坠);下旋: +z;侧旋: y 轴。"""
    w = rpm * 2 * np.pi / 60
    axis = {"topspin": (0, 0, -1), "backspin": (0, 0, 1), "sidespin": (0, 1, 0)}[kind]
    return w * np.array(axis, dtype=float)


def selftest():
    print("=" * 62)
    print("球飞行仿真自检")
    print("=" * 62)
    failures = 0

    # 1) 关闭阻力与马格努斯 → 应与真空抛物线解析解一致
    p0, v0 = (0.0, 0.5, 0.0), (4.0, 1.0, 0.0)
    res = simulate(p0, v0, (0, 0, 0), dt=0.0005, drag=False, magnus=False)
    traj = res["trajectory"]
    # 解析: y(t) = y0 + vy*t - g t²/2, x(t) = x0 + vx t
    n = len(traj)
    t = np.arange(n) * 0.0005
    x_ana = p0[0] + v0[0] * t
    y_ana = p0[1] + v0[1] * t - 0.5 * G * t ** 2
    err = max(np.abs(traj[:, 0] - x_ana).max(), np.abs(traj[:, 1] - y_ana).max())
    ok = err < 1e-3
    failures += not ok
    print(f"[{'通过' if ok else '失败'}] 1. 无阻力时与解析抛物线一致 (最大误差 {err:.2e} m)")

    # 2) 加阻力 → 射程应比真空短
    res_vac = simulate((0, 0.3, 0), (8, 0.5, 0), drag=False, magnus=False)
    res_drag = simulate((0, 0.3, 0), (8, 0.5, 0), drag=True, magnus=False)
    ok = (res_drag["landing"] is not None and res_vac["landing"] is not None
          and res_drag["landing"][0] < res_vac["landing"][0])
    failures += not ok
    print(f"[{'通过' if ok else '失败'}] 2. 空气阻力使射程变短 "
          f"({res_drag['landing'][0]:.3f} < {res_vac['landing'][0]:.3f} m)")

    # 3) 上旋应比不旋更快下坠(落点更近),下旋更远
    base = simulate((0, 0.3, 0), (6, 0.8, 0))["landing"][0]
    top = simulate((0, 0.3, 0), (6, 0.8, 0), rpm_to_omega(3000, "topspin"))["landing"][0]
    back = simulate((0, 0.3, 0), (6, 0.8, 0), rpm_to_omega(3000, "backspin"))["landing"][0]
    ok = top < base < back
    failures += not ok
    print(f"[{'通过' if ok else '失败'}] 3. 上旋坠得快、下旋飘得远 "
          f"(上旋 {top:.3f} < 不旋 {base:.3f} < 下旋 {back:.3f} m)")

    # 4) 侧旋应产生横向偏移
    side = simulate((0, 0.3, 0), (6, 0.8, 0), rpm_to_omega(3000, "sidespin"))["landing"]
    ok = abs(side[2]) > 0.05
    failures += not ok
    print(f"[{'通过' if ok else '失败'}] 4. 侧旋产生横向偏移 (z = {side[2]:+.3f} m)")

    # 5) 判定逻辑: 一记明显下网的球
    res = simulate((-0.2, 0.05, 0), (3.0, -0.2, 0))
    ok = not res["crosses_net"] and not res["lands_on_table"]
    failures += not ok
    print(f"[{'通过' if ok else '失败'}] 5. 低平快球判定为不过网")

    print("-" * 62)
    print("全部通过 ✅" if failures == 0 else f"{failures} 项失败 ❌")
    return failures


def main():
    ap = argparse.ArgumentParser(description="乒乓球飞行仿真")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--v0", type=float, default=6.0, help="出手速度 m/s")
    ap.add_argument("--angle", type=float, default=5.0, help="仰角 度")
    ap.add_argument("--height", type=float, default=0.3, help="出手点高于台面 m")
    ap.add_argument("--x0", type=float, default=-0.3, help="出手点 x(负值=台外)")
    ap.add_argument("--spin", type=float, default=0.0, help="转速 rpm")
    ap.add_argument("--spin-type", choices=["topspin", "backspin", "sidespin"],
                    default="topspin")
    ap.add_argument("--plot", default=None, help="保存侧视轨迹图 PNG")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(1 if selftest() else 0)

    ang = np.radians(args.angle)
    v0 = (args.v0 * np.cos(ang), args.v0 * np.sin(ang), 0.0)
    omega = rpm_to_omega(args.spin, args.spin_type) if args.spin else (0, 0, 0)
    res = simulate((args.x0, args.height, 0.0), v0, omega)

    print(f"出手: x={args.x0}m, 高 {args.height}m, {args.v0}m/s @ {args.angle}°, "
          f"{args.spin:.0f}rpm {args.spin_type if args.spin else ''}")
    if res["net_clearance_m"] is None:
        print("→ 球没到网前就落下/超时")
    elif res["hits_net"]:
        print(f"→ ❌ 挂网(过网高度差 {res['net_clearance_m']*100:+.1f} cm)")
    else:
        print(f"→ 过网 ✅(净空 {res['net_clearance_m']*100:.1f} cm)")
    if res["landing"] is not None:
        x, _, z = res["landing"]
        onto = "✅ 上桌" if res["lands_on_table"] else "❌ 未落在对方台面"
        print(f"→ 落点 x={x:.3f}m, z={z:+.3f}m  {onto}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        traj = res["trajectory"]
        plt.figure(figsize=(10, 4))
        plt.plot(traj[:, 0], traj[:, 1], "b-")
        plt.plot([0, TABLE_LEN], [0, 0], "k-", linewidth=3)
        plt.plot([NET_X, NET_X], [0, NET_H], "r-", linewidth=2)
        plt.xlabel("x (m)"); plt.ylabel("height above table (m)")
        plt.title("ball trajectory (side view)")
        plt.axis("equal"); plt.grid(alpha=0.3)
        plt.savefig(args.plot, dpi=120, bbox_inches="tight")
        print(f"轨迹图: {args.plot}")


if __name__ == "__main__":
    main()
