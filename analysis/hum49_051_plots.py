# -*- coding: utf-8 -*-
"""任务-051 三张曲线（本机）：
①B vs C 腕速（varc series，server 拉回）②F vs H 腕速（game_1_014383）③三件套 30/60/120 H 腕速。
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W51 = r"E:/pingpong_data/_wb_051"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def load(pat):
    hit = glob.glob(os.path.join(W51, pat))
    return np.load(hit[0], allow_pickle=True) if hit else None


def smooth(v, fps, ms=100.0):
    k = max(1, int(round(fps * ms / 1000.0)))
    if k % 2 == 0:
        k += 1
    pad = k // 2
    vp = np.pad(np.asarray(v, float), pad, mode="edge")
    return np.median(np.stack([vp[i:i + len(v)] for i in range(k)]), axis=0)


def wrist_max_series(path):
    """左右腕取速度更快的那只（持拍手），返回 (v, fps)。"""
    z = np.load(path, allow_pickle=True)
    J = np.asarray(z["joints_cam"], np.float64)
    fps = float(z["fps"])
    vs = []
    for idx in (9, 10):
        d = np.linalg.norm(np.diff(J[:, idx], axis=0), axis=-1)
        vs.append(np.r_[d, d[-1]] / (1.0 / fps))
    i = int(np.argmax([v.max() for v in vs]))
    return vs[i], fps


def main():
    # ① B vs C（varc 合并的 series，服务器拉回 series_BC_<tag>.npz）
    hits = sorted(glob.glob(os.path.join(W51, "series_BC_*.npz")))
    if hits:
        z = np.load(hits[0], allow_pickle=True)
        tag = os.path.basename(hits[0])[len("series_BC_"):-len(".npz")]
        t_c = (z["fr_c"] - z["fr_c"][0]) / 120.0
        t_b = (z["fr_b"] - z["fr_b"][0]) / 120.0
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(t_c, z["v_c"], lw=0.9, alpha=0.5, label="C 拼回120fps 原始")
        ax.plot(t_c, smooth(z["v_c"], 120.0), lw=1.8, label="C 100ms 中值")
        ax.plot(t_b, smooth(z["v_b"], 30.0), lw=1.8, label="B 30fps 100ms 中值")
        ax.set_xlabel("击球相对时间 (s)"); ax.set_ylabel("持拍腕速度 (m/s)")
        ax.set_title("① 采样损失：%s  B=%.2f vs C=%.2f m/s" %
                     (tag, smooth(z["v_b"], 30.0).max(), smooth(z["v_c"], 120.0).max()))
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(W51, "曲线1_BC.png"), dpi=130)
        print("曲线1 ok")

    # ② F vs H（同一 30fps 窗）
    hf = {}
    for pre in ("H", "F"):
        hit = glob.glob(os.path.join(W51, "npz", "%s_hum40_vgame_1_014383_*.npz" % pre))
        if hit:
            hf[pre] = wrist_max_series(hit[0])
    if len(hf) == 2:
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for pre, lab, c in (("F", "F", "tab:blue"), ("H", "H", "tab:red")):
            v, fps = hf[pre]
            t = np.arange(len(v)) / fps
            ax.plot(t, v, lw=0.8, alpha=0.35, color=c, label="%s 原始" % lab)
            ax.plot(t, smooth(v, fps), lw=1.8, color=c, label="%s 100ms 中值" % lab)
        vf = smooth(hf["F"][0], hf["F"][1]).max()
        vh = smooth(hf["H"][0], hf["H"][1]).max()
        ax.set_xlabel("时间 (s)"); ax.set_ylabel("持拍腕速度 (m/s)")
        ax.set_title("② 处理损失：game_1_014383  F峰=%.2f vs H峰=%.2f m/s" % (vf, vh))
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(W51, "曲线2_FH.png"), dpi=130)
        print("曲线2 ok")

    # ③ 三件套 30/60/120（H，同一源窗）
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name, lab, c in (("g1s4", "30fps", "tab:green"), ("g1s2", "60fps", "tab:orange"),
                         ("g1s1", "120fps", "tab:red")):
        hit = glob.glob(os.path.join(W51, "npz", "H_hum40_v%s_*.npz" % name))
        if not hit:
            continue
        v, fps = wrist_max_series(hit[0])
        t = np.arange(len(v)) / fps
        ax.plot(t, smooth(v, fps), lw=1.6, color=c,
                label="%s H 100ms 中值 (峰 %.2f)" % (lab, smooth(v, fps).max()))
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("持拍腕速度 (m/s)")
    ax.set_title("③ 帧率一致性：game_1 f=12314 同窗 30/60/120 → H")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(W51, "曲线3_三帧率.png"), dpi=130)
    print("曲线3 ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
