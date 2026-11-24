# -*- coding: utf-8 -*-
"""任务-031 公共约定：球台坐标系、单位、旋转分解、坐标系转换。

坐标约定（全任务统一，写进每个 spin31_*.py 的说明）
  球台坐标系：原点=台面中心；x 沿长边（2.74 m），正方向指向**离镜头远**的一端；
  y 沿短边（1.525 m），x、y、z 成右手系（y = ẑ×x̂）；z 向上。
  台面 z=0；地面 z=−0.76；网在 x=0，高 0.1525，沿 y 伸到台边外 0.1525。
  单位：米、秒、角速度 rad/s；报表同时给转/秒（rps = rad/s ÷ 2π）。

  论文（Kienzle）坐标系：x 沿长边但**近端 −L/2、远端 +L/2**（同我们），y 沿宽，
  z 原点在**地面**（台面 z=TABLE_HEIGHT=0.76）。差异只有 z 平移 0.76 m。
  原版仿真里球往 −x 飞（φ∈[110°,250°]），即它的 +x 是「靠近镜头」端 —— 与我们
  的「+x 指向远端」**相反**，所以论文坐标→我们坐标是 (x,y,z−0.76) 再 x 取反？
  不对：论文 table_points 近端在 −L/2 且它的仿真初速朝 −x（飞向"对面"）……
  以 table_points 的注释为准：他们的 x 正方向是"far"（远端）。仿真朝 −x 飞
  只是抽的初速方向，与轴定义无关。故论文→我们 = (x, y, z−TABLE_HEIGHT)，x 不反。

  13 个关键点（顺序已核实与两篇论文一致，见任务-031-结果.md 第 1 步表 #5）：
    0 近端左 1 近端右 2 中线左沿 3 中线右沿 4 远端左 5 远端右
    6 网柱左下 7 网柱右下 8 网中心底 9 网柱左上 10 网柱右上
    11 近端边线中点 12 远端边线中点
  （论文的"左"是 y=+W/2 侧。）

旋转分解（任务单约定）
  d̂ = 水平飞行方向单位向量；ẑ = (0,0,1)：
    上旋分量  = ω·(ẑ×d̂)，正=上旋、负=下旋（轮子向前滚：ω_y>0 顶面向前）
    侧旋分量  = ω·ẑ
    绕飞行轴  = ω·d̂ —— 不产生 Magnus 力，轨迹原理上看不出，评估单列不计分。

自测
  python analysis/spin31_common.py --selftest
"""
import argparse
import numpy as np

# ---- 常量（ITTF 器材规格） ----
TABLE_LENGTH = 2.74
TABLE_WIDTH = 1.525
TABLE_HEIGHT = 0.76          # 台面离地
NET_HEIGHT = 0.1525
NET_Y_HALF = TABLE_WIDTH / 2 + NET_HEIGHT   # 网沿 y 伸出台边
BALL_RADIUS = 0.02
BALL_MASS = 0.0027
G = 9.81
RHO_AIR = 1.225
FLOOR_Z = -TABLE_HEIGHT      # 地面在球台坐标系里的 z

# ---- 13 个关键点（我们的球台坐标系，z=0 为台面） ----
def table_points13():
    L2, W2 = TABLE_LENGTH / 2, TABLE_WIDTH / 2
    return np.array([
        [-L2,  W2, 0],   # 0 近端左（近=靠镜头，y+=论文的 left）
        [-L2, -W2, 0],   # 1 近端右
        [0.0,  W2, 0],   # 2 中线左沿
        [0.0, -W2, 0],   # 3 中线右沿
        [ L2,  W2, 0],   # 4 远端左
        [ L2, -W2, 0],   # 5 远端右
        [0.0,  NET_Y_HALF, 0],              # 6 网柱左下
        [0.0, -NET_Y_HALF, 0],              # 7 网柱右下
        [0.0,  0.0, 0],                     # 8 网中心底
        [0.0,  NET_Y_HALF, NET_HEIGHT],     # 9 网柱左上
        [0.0, -NET_Y_HALF, NET_HEIGHT],     # 10 网柱右上
        [-L2,  0.0, 0],  # 11 近端边线中点
        [ L2,  0.0, 0],  # 12 远端边线中点
    ], dtype=np.float64)

# ---- 坐标转换：论文(z 原点在地面, x 近端为负) <-> 我们(z 原点在台面) ----
def paper_to_ours(p):
    """论文坐标 -> 我们坐标：z 减台高。p: (...,3)"""
    p = np.asarray(p, dtype=np.float64)
    out = p.copy()
    out[..., 2] = p[..., 2] - TABLE_HEIGHT
    return out


def ours_to_paper(p):
    """我们坐标 -> 论文坐标：z 加台高。"""
    p = np.asarray(p, dtype=np.float64)
    out = p.copy()
    out[..., 2] = p[..., 2] + TABLE_HEIGHT
    return out


# ---- 旋转分解 ----
def spin_components(omega, d_hat):
    """(ω, d̂) -> (上旋分量 rad/s, 侧旋分量 rad/s, 绕飞行轴分量 rad/s)。

    d_hat 须是水平单位向量（z 分量≈0），内部归一化。
    """
    omega = np.asarray(omega, dtype=np.float64)
    d = np.asarray(d_hat, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    zhat = np.array([0.0, 0.0, 1.0])
    topspin = omega @ (np.cross(zhat, d))    # ẑ×d̂
    side = omega @ zhat
    along = omega @ d
    return topspin, side, along


def rps(rad_per_s):
    """rad/s -> 转/秒。"""
    return np.asarray(rad_per_s, dtype=np.float64) / (2.0 * np.pi)


# ---- 临时分档（阈值是参数，待用户定；绝不合并类别） ----
SPIN_CLASSES = ("topspin", "backspin", "side", "nospin")

def classify_spin(omega, d_hat, rps_thresh=5.0):
    """按任务单的临时阈值分 4 类，返回 (类名, 概率向量)。

    概率是临时的软版本：用各分量的相对大小造 softmax，仅作展示，
    不代表校准过的置信度。分不开就照实分不开。
    """
    t, s, _ = spin_components(omega, d_hat)
    t_rps, s_rps = abs(rps(t)), abs(rps(s))
    if t_rps < rps_thresh and s_rps < rps_thresh:
        name = "nospin"
    elif s_rps > t_rps:
        name = "side"
    else:
        name = "topspin" if t > 0 else "backspin"
    # 软概率（临时）：logits = 各类相对强度
    import math
    logits = {
        "topspin": max(rps(t), 0.0),
        "backspin": max(-rps(t), 0.0),
        "side": s_rps,
        "nospin": rps_thresh * 0.5 / (1.0 + t_rps + s_rps),
    }
    m = max(logits.values())
    ex = {k: math.exp(v - m) for k, v in logits.items()}
    z = sum(ex.values())
    prob = {k: v / z for k, v in ex.items()}
    return name, prob


# ---- 自测 ----
def _selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS" if cond else "FAIL"), name, detail)
        ok = ok and bool(cond)

    P = table_points13()
    check("13点形状", P.shape == (13, 3))
    check("四角", np.allclose(P[:6:5] if False else [P[0], P[1], P[4], P[5]],
          [[-1.37, .7625, 0], [-1.37, -.7625, 0], [1.37, .7625, 0], [1.37, -.7625, 0]]))
    check("网顶高0.1525", P[9][2] == NET_HEIGHT and P[10][2] == NET_HEIGHT)
    check("网柱伸出台边", abs(abs(P[6][1]) - (TABLE_WIDTH / 2 + 0.1525)) < 1e-12)
    check("中线在x=0", P[2][0] == 0 and P[3][0] == 0)

    # 右手系：x̂×ŷ=ẑ 由构造保证（y 任意固定后手性由使用方保证）；
    # 这里验证 ẑ×x̂=ŷ（spin_components 的上旋方向依赖它）
    zhat = np.array([0., 0., 1.])
    check("ẑ×x̂=ŷ", np.allclose(np.cross(zhat, [1, 0, 0]), [0, 1, 0]))

    # 论文坐标转换 round trip + 网顶绝对高度
    pp = ours_to_paper(P)
    check("round trip", np.allclose(paper_to_ours(pp), P))
    check("论文网顶=0.9125", abs(pp[9][2] - (TABLE_HEIGHT + NET_HEIGHT)) < 1e-12)

    # 上旋符号：球往 +x 飞（d̂=x̂），上旋 ω=+ŷ（顶面向前）
    t, s, a = spin_components([0, 10, 0], [1, 0, 0])
    check("上旋分量正", abs(t - 10) < 1e-12 and abs(s) < 1e-12 and abs(a) < 1e-12)
    # 下旋：ω=−ŷ
    t2, _, _ = spin_components([0, -10, 0], [1, 0, 0])
    check("下旋分量负", t2 < 0)
    # 侧旋：ω=+ẑ
    _, s3, _ = spin_components([0, 0, 5], [1, 0, 0])
    check("侧旋分量", abs(s3 - 5) < 1e-12)
    # 斜方向 d̂
    d = np.array([1.0, 1.0, 0.0]); d /= np.linalg.norm(d)
    t4, s4, a4 = spin_components([0, 10, 0], d)
    check("斜方向分解守恒", abs(np.linalg.norm([t4, s4, a4]) - 10) < 1e-9)

    # 分档：不转 / 上旋 / 侧旋为主
    n1, _ = classify_spin([0, 0, 0], [1, 0, 0], rps_thresh=5.0)
    n2, _ = classify_spin([0, 2 * np.pi * 30, 0], [1, 0, 0])       # 30 rps 上旋
    n3, _ = classify_spin([0, 2 * np.pi * 2, 2 * np.pi * 10], [1, 0, 0])  # 侧旋为主
    check("分档不转", n1 == "nospin")
    check("分档上旋", n2 == "topspin")
    check("分档侧旋", n3 == "side")

    print("ALL", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(_selftest())
    print(__doc__)
