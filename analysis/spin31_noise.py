# -*- coding: utf-8 -*-
"""任务-031 第 6 步：噪声模型（在 TTST 上量真实检测的点噪声与缺失）。

做什么
  1. 点噪声：对每条 TTST 轨迹的每个点，用前后各 2 帧的局部二次拟合预测该点，
     残差 = 观测 − 预测；取稳健标准差 σ = 1.4826·MAD（对异常点不敏感）。
     **不要用二阶差分**：实测中位 5.83 px，里面混着真实抛物线曲率
     （50 fps 下 a·Δt²≈4 mm ≈ 4–10 px），会把噪声高估。
  2. 缺失：TTST 标注是全的（40/40 无 NaN），量不到真实漏检率；用升级版
     评估脚本的 Drop_transform(0.1, 0.1) 作依据，设 p_drop=0.10，写明出处。
  3. 帧率：训练时 20–65 fps 随机（升级版 data.py:69），评估 50 fps。
  输出 E:/pingpong_data/_wb_031/noise_model.json（服务器版写 out/ 下）。

命令（服务器）
  /gemini/code/envs/spin31/bin/python analysis/spin31_noise.py \
      --ttst /gemini/code/zoo/spin31/data/ttst \
      --out /gemini/code/zoo/spin31/out/noise_model.json
"""
import argparse
import glob
import json
import os

import numpy as np


def robust_sigma(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return float(1.4826 * mad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ttst", required=True)
    ap.add_argument("--out", default="noise_model.json")
    a = ap.parse_args()
    res = []
    lengths, rates = [], []
    for d in sorted(glob.glob(os.path.join(a.ttst, "trajectory_*"))):
        r = np.load(os.path.join(d, "r_img.npy"))
        t = np.load(os.path.join(d, "times.npy"))
        if len(r) < 5:
            continue
        lengths.append(len(r))
        rates.append(1.0 / np.median(np.diff(t)))
        for i in range(2, len(r) - 2):
            # 局部二次拟合（5 点），用帧号做自变量
            idx = np.arange(i - 2, i + 3, dtype=float)
            for c in range(2):
                coef = np.polyfit(idx, r[i - 2:i + 3, c], 2)
                pred = np.polyval(coef, float(i))
                res.append(r[i, c] - pred)
    r = np.array(res)
    sigma_resid = robust_sigma(r)           # 残差口径（5 点二次拟合，中心点杠杆≈0.6）
    # 残差方差 = σ²(1−h)；中心点 h≈0.6 → σ ≈ σ_resid/√0.4
    sigma_px = sigma_resid / np.sqrt(0.4)   # 2560×1440 口径（已修正杠杆）
    out = dict(
        source="TTST 修正版（50 条真实转播轨迹，2560×1440，50 fps）",
        sigma_px_2560=round(sigma_px, 3),
        sigma_px_per_1000=round(sigma_px / 2.56, 3),
        sigma_norm=round(sigma_px / 2560.0, 6),
        residual_p90_px=round(float(np.percentile(np.abs(r), 90)), 3),
        n_residuals=int(len(r)),
        traj_length=dict(min=int(min(lengths)), max=int(max(lengths)),
                         median=int(np.median(lengths))),
        fps_measured=round(float(np.median(rates)), 2),
        p_drop=0.10,
        p_drop_evidence="升级版 inference_uplifting.py 的 Drop_transform(0.1, 0.1)；"
                        "TTST 标注本身无缺失（40/40 无 NaN），真实漏检率量不到",
        fps_train_range=[20, 65],
        fps_train_evidence="uplifting/data.py:69 fps_bounds=(20,65)",
        note="训练时：点噪声按 sigma_norm×画面短边加高斯；缺失按 p_drop 随机丢帧"
             "（丢的帧从序列移除、times 同步，mask 相应缩短——与升级版做法一致）"
    )
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
