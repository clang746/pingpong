# -*- coding: utf-8 -*-
"""任务-047：对比曲线（纯数字，无画面）——握拍手腕速度、肩→腕伸展距离，F / 旧 H / 新 H 三条线。"""
import json
import os
import sys

import numpy as np
import matplotlib
from paths import DATA_ROOT
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OLD = DATA_ROOT + "/_wb_040/npz"
NEW = DATA_ROOT + "/_wb_047/pz"
OUT = DATA_ROOT + "/_wb_047"
SEGS = ["hum40_v71_0_89", "hum40_v74_0_113", "hum40_v70_526_622"]


def main():
    for s in SEGS:
        F = np.load(os.path.join(OLD, "F_%s.npz" % s), allow_pickle=True)
        H = np.load(os.path.join(OLD, "H_%s.npz" % s), allow_pickle=True)
        N = np.load(os.path.join(NEW, "H_%s.npz" % s), allow_pickle=True)
        fps = float(F["fps"])
        XF = np.asarray(F["joints_cam"], float)
        XH = np.asarray(H["joints_cam"], float)
        XN = np.asarray(N["joints_cam"], float)
        sh, wr = 6, 10
        def sp(X):
            return np.r_[np.linalg.norm(np.diff(X[:, wr], axis=0), axis=1) * fps, np.nan]
        def ext(X):
            return np.linalg.norm(X[:, wr] - X[:, sh], axis=-1)
        t = np.arange(len(XF)) / fps
        fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
        ax[0].plot(t, sp(XF), color="#9aa0a6", lw=1.0, label="F（H 的输入）")
        ax[0].plot(t, sp(XH), color="#d9480f", lw=1.3, label="旧 H")
        ax[0].plot(t, sp(XN), color="#1971c2", lw=1.3, label="新 H（保极值）")
        ax[0].set_ylabel("握拍手腕速度 (m/s)")
        ax[0].legend(loc="upper right", fontsize=9)
        ax[1].plot(t, ext(XF), color="#9aa0a6", lw=1.0, label="F")
        ax[1].plot(t, ext(XH), color="#d9480f", lw=1.3, label="旧 H")
        ax[1].plot(t, ext(XN), color="#1971c2", lw=1.3, label="新 H（保极值）")
        ax[1].set_ylabel("肩→腕伸展距离 (m)")
        ax[1].set_xlabel("时间 (s)")
        ax[1].legend(loc="upper right", fontsize=9)
        fig.suptitle("%s：速度与伸展（只有曲线，无画面）" % s[6:])
        fig.tight_layout()
        p = os.path.join(OUT, "curves_%s.png" % s[6:])
        fig.savefig(p, dpi=130)
        plt.close(fig)
        print("写出", p)
    print("PLOTS_OK")


if __name__ == "__main__":
    main()
