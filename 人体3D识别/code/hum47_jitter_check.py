# -*- coding: utf-8 -*-
"""任务-047 第二轮 · 负责人的核对尺子（11-14）：保极值的同时，抖动有没有被放进来。

第一轮新 H（_wb_047/pz）的问题不在"峰保没保住"，而在**静止时也更抖了**：
放开上半身的速度项后，不动的那些帧也跟着 2D 噪声晃。这把尺子把抖动按
「身体部位 × 挥拍时/静止时」拆开量，并单独量"之字形"——真动作的加速度是连着几帧
同一个方向的，来回反转的才是噪声。

用法：
  python analysis/hum47_jitter_check.py                                  # 默认量 _wb_047/pz
  python analysis/hum47_jitter_check.py --new <DATA_ROOT>/_wb_047/pz_r2

口径（写死，不随结果改）：
  - 握拍手 = 右手（用户 11-13 确认 6 个视频都是右手；W.dom_arm 不可靠，不用）
  - 挥拍时 = 原始 F 握拍腕速度（5 帧滑动平均）高于本段第 70 百分位的帧；静止时 = 低于第 40 百分位
  - 加速度 = 关节位置二阶差分的模（厘米/帧²），取 p95
  - 之字形 = 相邻两帧的加速度方向夹角余弦 < -0.5 的比例
  - 峰 = 握拍腕速度 3 帧中值后的最大值，H/F 之比
  - 伸展落差 = 在 F 的肩→腕距离上找转折点（±3 帧内极值、和相邻反向转折点差 ≥3 cm），
    相邻反向转折点之间的落差 H/F；最外侧往回收 = F 伸到最远那几帧 H 比 F 短多少厘米
"""
import argparse
import glob
import os

import numpy as np
from paths import DATA_ROOT

D = os.environ.get("PINGPONG_DATA", DATA_ROOT)
OLD = os.path.join(D, "_wb_040", "npz")
GROUPS = {"握拍臂": [6, 8, 10], "另一臂": [5, 7, 9], "头躯干": [0, 1, 2, 3, 4, 11, 12], "腿": [13, 14, 15, 16]}
SH, WR = 6, 10


def acc(J):
    return np.linalg.norm(J[2:] - 2 * J[1:-1] + J[:-2], axis=-1) * 100


def zig(J):
    a = J[2:] - 2 * J[1:-1] + J[:-2]
    c = (a[1:] * a[:-1]).sum(-1) / (np.linalg.norm(a[1:], axis=-1) * np.linalg.norm(a[:-1], axis=-1) + 1e-12)
    return c < -0.5


def med3(x):
    y = x.copy()
    y[1:-1] = np.median(np.stack([x[:-2], x[1:-1], x[2:]]), 0)
    return y


def turning(x, prom=0.03, width=3):
    out = []
    for t in range(width, len(x) - width):
        seg = x[t - width:t + width + 1]
        k = 1 if x[t] == seg.max() else (-1 if x[t] == seg.min() else 0)
        if not k:
            continue
        if out and out[-1][1] == k and t - out[-1][0] <= width:
            if (k == 1 and x[t] > x[out[-1][0]]) or (k == -1 and x[t] < x[out[-1][0]]):
                out[-1] = (t, k)
            continue
        out.append((t, k))
    keep = []
    for i, (t, k) in enumerate(out):
        nb = [x[out[j][0]] for j in (i - 1, i + 1) if 0 <= j < len(out) and out[j][1] != k]
        if nb and min(abs(x[t] - v) for v in nb) >= prom:
            keep.append((t, k))
    return keep


def one(nm, new_dir, fps=30.0):
    Jn = np.load(os.path.join(new_dir, "H_" + nm), allow_pickle=True)["joints_cam"].astype(float)
    Jo = np.load(os.path.join(OLD, "H_" + nm), allow_pickle=True)["joints_cam"].astype(float)
    Jf = np.load(os.path.join(OLD, "F_" + nm), allow_pickle=True)["joints_cam"].astype(float)
    r = {}
    v = np.linalg.norm(np.diff(Jf[:, WR], axis=0), axis=-1)
    v = np.convolve(v, np.ones(5) / 5, "same")[1:]
    swing, quiet = v > np.percentile(v, 70), v < np.percentile(v, 40)
    for g, idx in GROUPS.items():
        for ph, m in (("静", quiet), ("挥", swing)):
            r["acc_%s_%s" % (g, ph)] = [np.percentile(acc(J)[:, idx][m], 95) for J in (Jo, Jn)]
            r["zig_%s_%s" % (g, ph)] = [zig(J)[:, idx][m[1:]].mean() * 100 for J in (Jo, Jn)]
    sp = [med3(np.linalg.norm(np.diff(J[:, WR], axis=0), axis=-1) * fps) for J in (Jf, Jo, Jn)]
    r["peak"] = [sp[1].max() / sp[0].max(), sp[2].max() / sp[0].max()]
    ef, eo, en = [np.linalg.norm(J[:, WR] - J[:, SH], axis=-1) for J in (Jf, Jo, Jn)]
    tp = turning(ef)
    pairs = [(a, b) for (a, ka), (b, kb) in zip(tp[:-1], tp[1:]) if ka != kb]
    if pairs:
        r["amp"] = [np.median([(e[a] - e[b]) / (ef[a] - ef[b]) for a, b in pairs]) for e in (eo, en)]
    mx = [t for t, k in tp if k == 1]
    if mx:
        r["short_cm"] = [np.median([ef[t] - e[t] for t in mx]) * 100 for e in (eo, en)]
    for nmb, (a, b) in (("上臂", (6, 8)), ("前臂", (8, 10))):
        r["骨长抖_mm_" + nmb] = [0.0, np.linalg.norm(Jn[:, a] - Jn[:, b], axis=-1).std() * 1000]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=os.path.join(D, "_wb_047", "pz"))
    a = ap.parse_args()
    names = sorted(os.path.basename(p)[2:] for p in glob.glob(os.path.join(a.new, "H_hum40_*.npz")))
    R = {nm: one(nm, a.new) for nm in names}
    keys = list(dict.fromkeys(k for r in R.values() for k in r))
    print("新 H：%s（%d 段）；旧 H：_wb_040/npz\n" % (a.new, len(names)))
    # 11-15 值班建议：基数小的格子比值尾巴很长（如 +600%），加一列绝对差（新−旧，单位同该行）方便判断是不是真的变差
    print("%-22s %8s %8s %8s %8s   %s" % ("项目（13 段中位）", "旧 H", "新 H", "变化", "绝对差", "最差段（比值 / 绝对差）"))
    for k in keys:
        vals = np.array([R[n][k] for n in names if k in R[n]])
        o, nw = np.median(vals[:, 0]), np.median(vals[:, 1])
        if k.startswith(("acc", "zig")):
            ch = (vals[:, 1] / np.maximum(vals[:, 0], 1e-9) - 1) * 100
            i = int(np.argmax(ch)) if len(ch) else 0
            worst = names[i] if len(ch) else ""
            print("%-22s %8.2f %8.2f %+7.0f%% %+8.2f   %s %+.0f%% / %+.2f" % (
                k, o, nw, (nw / o - 1) * 100, nw - o, worst[6:-4], ch.max(), vals[i, 1] - vals[i, 0]))
        elif k == "peak" or k == "amp":
            i = int(np.argmin(vals[:, 1]))
            print("%-22s %8.3f %8.3f %8s   %s %.3f" % (k, o, nw, "", [n for n in names if k in R[n]][i][6:-4], vals[i, 1]))
        else:
            print("%-22s %8.2f %8.2f" % (k, o, nw))


if __name__ == "__main__":
    main()
