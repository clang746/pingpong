# -*- coding: utf-8 -*-
"""任务-047 第二轮：四条线的对比曲线（纯数字，无画面）。

F（H 的输入）/ 旧 H（_wb_040/npz）/ 第一轮（_wb_047/pz）/ 第二轮（pz_r2）。
上排：握拍手腕速度 m/s；下排：肩→腕伸展距离 m。
左列整段，右列放大一段「人几乎不动」的窗口——抖不抖在整段里看不出来，放大才看得出来。
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OLD = r"E:/pingpong_data/_wb_040/npz"
R1 = r"E:/pingpong_data/_wb_047/pz"
OUT = r"E:/pingpong_data/_wb_047"
SEGS = ["hum40_v71_0_89", "hum40_v74_0_113", "hum40_v73_13_201"]
SH, WR = 6, 10


def quiet_window(v, fps, sec=0.8):
    """找一段最安静的窗口：窗口内**最大**速度最小的那 sec 秒（平均最小会挑到还带峰的地方）。"""
    n = max(8, int(sec * fps))
    v = np.nan_to_num(np.asarray(v, float))
    best, bi = np.inf, 0
    for i in range(0, max(1, len(v) - n)):
        m = float(np.max(v[i:i + n]))
        if m < best:
            best, bi = m, i
    return bi, min(len(v), bi + n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=os.path.join(OUT, "pz_r2"))
    ap.add_argument("--segs", nargs="*", default=SEGS)
    a = ap.parse_args()
    for s in a.segs:
        F = np.load(os.path.join(OLD, "F_%s.npz" % s), allow_pickle=True)
        H = np.load(os.path.join(OLD, "H_%s.npz" % s), allow_pickle=True)
        R = np.load(os.path.join(R1, "H_%s.npz" % s), allow_pickle=True)
        N = np.load(os.path.join(a.new, "H_%s.npz" % s), allow_pickle=True)
        fps = float(F["fps"])
        XF = np.asarray(F["joints_cam"], float)
        XH = np.asarray(H["joints_cam"], float)
        XR = np.asarray(R["joints_cam"], float)
        XN = np.asarray(N["joints_cam"], float)

        def sp(X):
            return np.r_[np.linalg.norm(np.diff(X[:, WR], axis=0), axis=1) * fps, np.nan]

        def ext(X):
            return np.linalg.norm(X[:, WR] - X[:, SH], axis=-1)

        v = sp(XF)
        i0, i1 = quiet_window(v, fps, 0.8)
        t = np.arange(len(XF)) / fps
        fig, ax = plt.subplots(3, 2, figsize=(13, 8.6))
        def ac(X):
            a = np.linalg.norm(X[2:] - 2 * X[1:-1] + X[:-2], axis=-1)[:, WR] * 100
            return np.r_[np.nan, a, np.nan]
        series = [("F（H 的输入）", sp(XF), ext(XF), "#9aa0a6", 1.0),
                  ("旧 H", sp(XH), ext(XH), "#d9480f", 1.2),
                  ("第一轮（上体一刀切）", sp(XR), ext(XR), "#2f9e44", 1.1),
                  ("第二轮（按快慢压）", sp(XN), ext(XN), "#1971c2", 1.3)]
        accs = [("F", ac(XF), "#9aa0a6", 1.0), ("旧 H", ac(XH), "#d9480f", 1.2),
                ("第一轮", ac(XR), "#2f9e44", 1.1), ("第二轮", ac(XN), "#1971c2", 1.3)]
        for col, (lo, hi, tag) in enumerate(((0, len(t), "整段"), (i0, i1, "放大：最安静的 0.8 秒"))):
            for name, sv, ev, c, lw in series:
                ax[0, col].plot(t[lo:hi], sv[lo:hi], color=c, lw=lw, label=name)
                ax[1, col].plot(t[lo:hi], ev[lo:hi], color=c, lw=lw, label=name)
            for name, av, c, lw in accs:
                ax[2, col].plot(t[lo:hi], av[lo:hi], color=c, lw=lw, label=name)
            ax[0, col].set_title(tag, fontsize=10)
            ax[2, col].set_xlabel("时间 (s)")
            if col == 0:
                ax[0, col].set_ylabel("握拍手腕速度 (m/s)")
                ax[1, col].set_ylabel("肩→腕伸展距离 (m)")
                ax[2, col].set_ylabel("握拍腕加速度 (cm/帧²)")
                ax[0, col].legend(loc="upper right", fontsize=8)
        fig.suptitle("%s：速度与伸展（只有曲线，无画面）" % s[6:])
        fig.tight_layout()
        p = os.path.join(OUT, "curves_r2_%s.png" % s[6:])
        fig.savefig(p, dpi=130)
        plt.close(fig)
        print("写出", p)
    print("PLOTS_OK")


if __name__ == "__main__":
    main()
