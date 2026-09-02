#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DTW(动态时间规整)动作对比模块。

用途(方案 Tier 1 第二阶段):
    把一次挥拍的关节角度时间序列,与参考模板(教练示范/参考库测量)对比:
      - 两人挥拍速度不同没关系,DTW 先做时间对齐再比形状
      - 输出: 归一化距离(越小越像) + 偏差最大的位置(测试序列的第几帧)
    "偏差最大在第几帧" 直接对应产品输出原则(方案第 3 节):
    定位到具体关键帧 → 截图给教练/选手看,不谈数学。

为什么自己实现(≈40 行)而不装库:
    依赖越少越稳;Sakoe-Chiba 带宽约束 + 路径回溯足够本项目使用。

自检:
    python dtw_compare.py --selftest
"""

import argparse
import sys

import numpy as np


def znorm(x):
    """按列 z 标准化(消除均值/幅度差异,只比形状)。std≈0 时返回去均值。"""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    sd[sd < 1e-9] = 1.0
    return (x - mu) / sd


def dtw(a, b, band_ratio=0.2):
    """DTW 距离与对齐路径。

    a: (n,) 或 (n,d); b: (m,) 或 (m,d)。返回 (归一化距离, 路径 list[(i,j)])。
    band_ratio: Sakoe-Chiba 带宽,占较长序列长度的比例(限制过度扭曲)。
    归一化距离 = 累计代价 / 路径长度(与序列长度无关,可跨样本比较)。
    """
    a, b = np.atleast_2d(np.asarray(a, float).T).T, np.atleast_2d(np.asarray(b, float).T).T
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    n, m = len(a), len(b)
    band = max(int(band_ratio * max(n, m)), abs(n - m) + 1)

    INF = np.inf
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0, j1 = max(1, i - band), min(m, i + band)
        for j in range(j0, j1 + 1):
            cost = np.linalg.norm(a[i - 1] - b[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    # 回溯路径
    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        if k == 0:
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return float(D[n, m] / len(path)), path


def compare_stroke(test, ref, feature_names=None, band_ratio=0.2):
    """对比一次挥拍与参考模板(多特征)。

    test/ref: (n, d) / (m, d) 角度矩阵(每列一个关节角);或一维单特征。
    返回 dict:
      overall_dist   : 所有特征联合的归一化 DTW 距离
      per_feature    : 每个特征单独的距离(找"哪个关节最不像")
      worst_test_idx : 联合路径上逐点残差最大的位置(测试序列帧号)
      worst_feature  : 该位置上残差最大的特征名
    """
    test = np.asarray(test, float)
    ref = np.asarray(ref, float)
    if test.ndim == 1:
        test = test[:, None]
    if ref.ndim == 1:
        ref = ref[:, None]
    d = test.shape[1]
    names = feature_names or [f"f{i}" for i in range(d)]

    tz, rz = znorm(test), znorm(ref)
    overall, path = dtw(tz, rz, band_ratio)

    # 沿路径找残差最大的点
    residuals = np.array([np.abs(tz[i] - rz[j]) for i, j in path])  # (L, d)
    total_res = residuals.sum(axis=1)
    worst_k = int(np.argmax(total_res))
    worst_test_idx = path[worst_k][0]
    worst_feature = names[int(np.argmax(residuals[worst_k]))]

    per_feature = {}
    for c in range(d):
        dist_c, _ = dtw(tz[:, c], rz[:, c], band_ratio)
        per_feature[names[c]] = round(dist_c, 4)

    return {
        "overall_dist": round(overall, 4),
        "per_feature": per_feature,
        "worst_test_idx": worst_test_idx,
        "worst_feature": worst_feature,
    }


# ---------------- 自检 ----------------

def selftest():
    print("=" * 62)
    print("DTW 对比自检")
    print("=" * 62)
    rng = np.random.default_rng(3)
    fails = 0
    t = np.linspace(0, 2 * np.pi, 120)
    sine = np.sin(t)

    # 1. 自己和自己 → 距离≈0
    d0, path = dtw(znorm(sine), znorm(sine))
    ok = d0 < 1e-9
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 1. 相同曲线距离≈0 (d={d0:.2e})")

    # 2. 路径端点与单调性
    ok = path[0] == (0, 0) and path[-1] == (119, 119) and \
        all(p2[0] >= p1[0] and p2[1] >= p1[1] for p1, p2 in zip(path, path[1:]))
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 2. 路径端点正确且单调")

    # 3. 时间扭曲的同形曲线距离 << 异形曲线
    t_warp = np.linspace(0, 1, 90) ** 1.5 * 2 * np.pi   # 非均匀采样(先慢后快)
    sine_warp = np.sin(t_warp) + rng.normal(0, 0.02, 90)
    saw = 2 * (t / (2 * np.pi) % 1) - 1                  # 锯齿波
    d_warp, _ = dtw(znorm(sine), znorm(sine_warp))
    d_saw, _ = dtw(znorm(sine), znorm(saw))
    ok = d_warp < 0.15 and d_saw > 3 * d_warp
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 3. 变速同形 {d_warp:.3f} << 异形 {d_saw:.3f}")

    # 4. 缺陷定位: 在已知位置注入鼓包,worst_test_idx 应落在附近
    bump_at = 70
    test = sine.copy()
    test[bump_at - 8: bump_at + 8] += np.hanning(16) * 1.5
    res = compare_stroke(test, sine, ["elbow"])
    ok = abs(res["worst_test_idx"] - bump_at) <= 10
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 4. 缺陷定位: 注入@{bump_at}, "
          f"检出@{res['worst_test_idx']} (要求±10)")

    # 5. 多特征: 只有第 2 个特征异常时,per_feature 应指认它
    test2 = np.column_stack([sine, sine])
    ref2 = np.column_stack([sine, saw])
    res2 = compare_stroke(test2, ref2, ["肘", "膝"])
    ok = res2["per_feature"]["膝"] > 3 * res2["per_feature"]["肘"]
    fails += not ok
    print(f"[{'通过' if ok else '失败'}] 5. 特征归因: 肘 {res2['per_feature']['肘']} "
          f"vs 膝 {res2['per_feature']['膝']}(膝应显著更大)")

    print("-" * 62)
    print("全部通过 ✅" if fails == 0 else f"{fails} 项失败 ❌")
    return fails


def main():
    ap = argparse.ArgumentParser(description="DTW 动作对比")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(1 if selftest() else 0)
    ap.error("目前只有 --selftest;实际对比由 analyze_session 调用 compare_stroke()")


if __name__ == "__main__":
    main()
