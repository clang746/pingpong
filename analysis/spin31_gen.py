# -*- coding: utf-8 -*-
"""任务-031 第 4 步：批量造合成数据（纯 numpy，CPU 可跑，不吃 GPU 锁）。

做什么
  用 spin31_sim 造 50,000 条轨迹。每条：参数全部随机（C_D∈[0.40,0.50]、
  C_S∈[0.6,1.5]、e∈[0.87,0.92]、μ∈[0.15,0.35]）；初速朝 +x（远端），
  v∈[3,14] m/s、水平偏 ±35°、俯仰 [-25°,+15°]；ω 按 4 类抽：
  上旋/下旋/侧旋/不转各 25%，大小 ∈{0,10,...,60} rps（上旋=ω·(ẑ×d̂)>0），
  方向随机；初位 x∈[-2.2,-1.6]、y∈[-1,1]、z∈[0.5,1.8]。
  合格判据：恰好 1 次台面弹跳、弹点在对方半台内(|x|≤L/2+0.15、|y|≤W/2+0.15)、
  不挂网、不落地、时长 ≤0.8 s（论文口径）。不合格重抽。
  两种切段在第 7/8 步用 bounce_times 现场切（学长切=[0,t弹1]，
  论文切=[0,t弹1+rand(0.1,0.3)]），npz 里存到第二次弹跳或 0.9 s。
  帧率：存 1 kHz 原始，训练时随机 20–65 fps 采样（照升级版 data.py:84）。

命令
  python analysis/spin31_gen.py --n 50000 --out E:/pingpong_data/_wb_031/synth
  python analysis/spin31_gen.py --n 500 --out ... --tag smoke   # 冒烟

输出
  <out>/trajectories_<tag>.npz：
    r_world (M,T,3) 米、omega_true (M,T,3) rad/s、times (M,T) 秒（不足 NaN）
    params (M,4) CD/CS/e/mu、spin_type (M,) 0上1下2侧3不转、bounce_times (M,2) 秒
    bounce_points (M,2,2) 米、t_end (M,)、ic (M,9) 初态 x,y,z,vx,vy,vz,wx,wy,wz
  <out>/meta_<tag>.json：数量、合格率、类别分布、耗时、sim 参数范围
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.spin31_sim import SimParams, simulate_batch
from analysis.spin31_common import (TABLE_LENGTH, TABLE_WIDTH, spin_components,
                                    rps as to_rps)

L2, W2 = TABLE_LENGTH / 2, TABLE_WIDTH / 2
T_MAX = 0.9          # 每条最长（覆盖 0.8 s 论文口径 + 弹后余量）
BATCH = 600   # 16G 机器上有别的会话在跑，2500 会 OOM（11-06 实测）
MARGIN = 0.15


def sample_ics(rng, n, aim=False):
    """初态 + 参数 + 旋转类别。

    aim=True：不再盲抽方向，而是先抽一个对方半台的落点目标，按无空气弹道
    （低伸解）反解俯仰角，再加速度/角度抖动。诊断显示盲抽时 37.2% 第一落点
    不在对方台面、36.1% 出界（见任务-031 结果第 4 步），瞄着发能把大量的
    「根本没朝台子飞」的样本省掉。
    """
    x0 = rng.uniform(-2.2, -1.6, n)
    y0 = rng.uniform(-1.0, 1.0, n)
    z0 = rng.uniform(0.5, 1.8, n)
    if aim:
        xt = rng.uniform(0.25, 1.45, n)
        yt = rng.uniform(-0.65, 0.65, n)
        dx, dy = xt - x0, yt - y0
        d = np.hypot(dx, dy)
        y = -z0                     # 落点 z=0 相对发射点的高度差（向上为正）
        g = 9.81
        vmin = np.sqrt(g * (y + np.hypot(y, d))) * 1.03
        speed = vmin + rng.uniform(0, 5.0, n)
        speed = np.clip(speed, 3.0, 17.0)
        disc = speed ** 4 - g * (g * d * d + 2 * y * speed ** 2)
        disc = np.maximum(disc, 0.0)
        tanth = (speed ** 2 - np.sqrt(disc)) / (g * np.maximum(d, 1e-6))
        theta = np.arctan(tanth) + np.deg2rad(rng.uniform(-3.5, 3.5, n))
        phi = np.arctan2(dy, dx) + np.deg2rad(rng.uniform(-4, 4, n))
        speed = speed * (1 + rng.uniform(-0.05, 0.05, n))
    else:
        speed = rng.uniform(3.0, 14.0, n)
        phi = np.deg2rad(rng.uniform(-35, 35, n))      # 绕 z，0=+x
        theta = np.deg2rad(rng.uniform(-25, 15, n))    # 俯仰，负=向下
    v0 = np.stack([speed * np.cos(theta) * np.cos(phi),
                   speed * np.cos(theta) * np.sin(phi),
                   speed * np.sin(theta)], axis=1)
    stype = rng.integers(0, 4, n)                  # 0上 1下 2侧 3不转
    mag_rps = rng.choice([0, 10, 20, 30, 40, 50, 60], n).astype(float)
    wmag = mag_rps * 2 * np.pi
    w = np.zeros((n, 3))
    # 单位向量：轴向随机，再按类别投影约定组装
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    d = v0 / np.linalg.norm(v0, axis=1, keepdims=True)
    zhat = np.array([0.0, 0.0, 1.0])
    axis_perp = np.cross(zhat, d)                  # 上旋轴方向
    axis_perp /= np.linalg.norm(axis_perp, axis=1, keepdims=True) + 1e-12
    for i in range(n):
        k = stype[i]
        m = wmag[i]
        if k == 3 or m == 0:
            continue
        if k == 0:      # 上旋：ω ∝ +(ẑ×d̂) 加少量抖动
            w[i] = m * (axis_perp[i] + 0.2 * u[i])
        elif k == 1:    # 下旋
            w[i] = -m * (axis_perp[i] + 0.2 * u[i])
        else:           # 侧旋为主：ω·ẑ 大，少量其他
            w[i] = m * (zhat + 0.3 * u[i])
    prm = np.stack([rng.uniform(0.40, 0.50, n), rng.uniform(0.6, 1.5, n),
                    rng.uniform(0.87, 0.92, n), rng.uniform(0.15, 0.35, n)], axis=1)
    ic = np.concatenate([np.stack([x0, y0, z0], 1), v0, w], axis=1)
    return ic, v0, w, prm, stype


def valid(ev, prm_ok=True):
    """events -> bool：恰好1次弹跳、弹点在对方半台内、不挂网不落地不出界。"""
    bt, bp = ev["bounce_times"], ev["bounce_points"]
    if ev["net_fault"] or ev["ground_hit"] or ev["out_of_bound"]:
        return False
    if len(bt) < 1:
        return False
    px, py = bp[0]
    if not (0.05 < px <= L2 + MARGIN and abs(py) <= W2 + MARGIN):
        return False
    if bt[0] > 0.8:
        return False
    return True


def diag(n=20000, seed=77, aim=False):
    """诊断：跑 n 次抽样，统计每条筛选各自刷掉多少（按优先级归类，不重复计）。"""
    rng = np.random.default_rng(seed)
    cnt = dict(net_fault=0, ground_hit=0, out_of_bound=0, no_bounce=0,
               bounce_not_opponent=0, bounce_too_late=0, ok=0)
    n_try = 0
    bx_all = []
    while n_try < n:
        m = min(BATCH, n - n_try)
        ic, v0, w0, prm, st = sample_ics(rng, m, aim=aim)
        p_ = SimParams(CD=prm[:, 0], CS=prm[:, 1], e=prm[:, 2], mu=prm[:, 3])
        pos, vel, omg, tg, evs = simulate_batch(ic[:, :3], ic[:, 3:6], ic[:, 6:9], p_,
                                                t_max=T_MAX)
        n_try += m
        for ev in evs:
            bt, bp = ev["bounce_times"], ev["bounce_points"]
            if ev["net_fault"]:
                cnt["net_fault"] += 1
            elif ev["ground_hit"]:
                cnt["ground_hit"] += 1
            elif ev["out_of_bound"]:
                cnt["out_of_bound"] += 1
            elif len(bt) == 0:
                cnt["no_bounce"] += 1
            else:
                px, py = bp[0]
                bx_all.append(px)
                if not (0.05 < px <= L2 + MARGIN and abs(py) <= W2 + MARGIN):
                    cnt["bounce_not_opponent"] += 1
                elif bt[0] > 0.8:
                    cnt["bounce_too_late"] += 1
                else:
                    cnt["ok"] += 1
    tot = sum(cnt.values())
    print("诊断 %d 次抽样（优先归类，不重复计）：" % tot)
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print("  %-20s %7d  %5.1f%%" % (k, v, 100.0 * v / max(tot, 1)))
    if bx_all:
        a = np.array(bx_all)
        print("  首次弹点 x 分位: P10 %.2f P50 %.2f P90 %.2f 米（对方半台要求 >0.05）" % (
            np.percentile(a, 10), np.percentile(a, 50), np.percentile(a, 90)))
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", type=int, default=0, help="只做拒绝原因诊断 N 次")
    ap.add_argument("--n", type=int, default=50000)
    _root = os.environ.get("SPIN31_ROOT", r"E:/pingpong_data/_wb_031")
    ap.add_argument("--out", default=os.path.join(_root, "synth"))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--aim", action="store_true", help="瞄着对方台面发球（默认关闭）")
    a = ap.parse_args()
    if a.diag:
        diag(a.diag, aim=a.aim)
        return
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    kept = {"r": [], "w": [], "t": [], "prm": [], "st": [], "bt": [], "bp": [],
            "te": [], "ic": []}
    n_try = n_ok = 0
    cls_cnt = [0, 0, 0, 0]
    while n_ok < a.n:
        n_want = min(BATCH, max(int((a.n - n_ok) * 1.8), 256))
        ic, v0, w0, prm, st = sample_ics(rng, n_want, aim=a.aim)
        p = SimParams(CD=prm[:, 0], CS=prm[:, 1], e=prm[:, 2], mu=prm[:, 3])
        pos, vel, omg, tg, evs = simulate_batch(ic[:, :3], ic[:, 3:6], ic[:, 6:9], p,
                                                t_max=T_MAX)
        n_try += n_want
        for i in range(n_want):
            if not valid(evs[i]):
                continue
            T = int(round(evs[i]["t_end"] / 1e-3)) + 1
            bt = evs[i]["bounce_times"]
            bp = evs[i]["bounce_points"]
            kept["r"].append(pos[i, :T])
            kept["w"].append(omg[i, :T])
            kept["t"].append(tg[:T])
            kept["prm"].append(prm[i])
            kept["st"].append(st[i])
            kept["bt"].append([bt[0], bt[1] if len(bt) > 1 else np.nan])
            kept["bp"].append([bp[0], bp[1] if len(bp) > 1 else [np.nan, np.nan]])
            kept["te"].append(evs[i]["t_end"])
            kept["ic"].append(ic[i])
            cls_cnt[int(st[i])] += 1
            n_ok += 1
            if n_ok >= a.n:
                break
        if n_try % (BATCH * 4) == 0:
            print("  试 %d 合格 %d (%.1f%%) %.0fs" % (n_try, n_ok, 100 * n_ok / n_try,
                                                     time.time() - t0))
    M = n_ok
    Tm = max(len(k) for k in kept["t"])
    R = np.full((M, Tm, 3), np.nan); W = np.full((M, Tm, 3), np.nan)
    TT = np.full((M, Tm), np.nan)
    for i, (r_, w_, t_) in enumerate(zip(kept["r"], kept["w"], kept["t"])):
        R[i, :len(r_)] = r_; W[i, :len(w_)] = w_; TT[i, :len(t_)] = t_
    np.savez_compressed(
        os.path.join(a.out, "trajectories_%s.npz" % a.tag),
        r_world=R.astype(np.float32), omega_true=W.astype(np.float32),
        times=TT.astype(np.float32), params=np.array(kept["prm"], np.float32),
        spin_type=np.array(kept["st"], np.int8),
        bounce_times=np.array(kept["bt"], np.float32),
        bounce_points=np.array(kept["bp"], np.float32),
        t_end=np.array(kept["te"], np.float32), ic=np.array(kept["ic"], np.float32))
    meta = dict(n=M, tried=n_try, pass_rate=round(n_ok / n_try, 4),
                spin_class_names=["topspin", "backspin", "side", "nospin"],
                spin_class_counts=cls_cnt, seed=a.seed, t_max=T_MAX,
                param_ranges=dict(CD=[0.40, 0.50], CS=[0.6, 1.5], e=[0.87, 0.92],
                                  mu=[0.15, 0.35]),
                seconds=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(a.out, "meta_%s.json" % a.tag), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=1)
    print("→ %d 条（试 %d，合格率 %.1f%%），类别 上/下/侧/不转 = %s，%.0f s" % (
        M, n_try, 100 * M / n_try, cls_cnt, time.time() - t0))


if __name__ == "__main__":
    main()
