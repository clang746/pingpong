# -*- coding: utf-8 -*-
"""hand43 · 把旧版/原始/新版的手画成纯 3D 对比图（只有骨架和网格，**不含任何视频画面**）。

每列一帧；每只手三行：
  旧版（040 刚体化模板，21 点连线）/ 原始逐帧 HaMeR（21 点连线）/ 新版 hand43（MANO 网格 + 骨架）。
视角 = 相机视角（x 向右、y 向下），外加一条灰线表示前臂（肘→腕）。

用法：python analysis/hand43_render.py H_hum40_v66_0_274 [帧数=8]
输出：<DATA_ROOT>/_claude_手部诊断\\render_<段>.png
"""
import json
import os
import sys

import numpy as np
import matplotlib
from paths import DATA_ROOT
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand43_mano as HM  # noqa: E402

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
SRC = os.path.join(DATA, "_wb_040")
OUTD = os.path.join(DATA, "_claude_手部诊断")
FINGER_COL = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd"]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False


def draw_skel(ax, J, lw=1.6, alpha=1.0):
    for f in range(5):
        idx = [0] + [1 + 4 * f + i for i in range(4)]
        ax.plot(J[idx, 0], J[idx, 1], "-", color=FINGER_COL[f], lw=lw, alpha=alpha, solid_capstyle="round")
    ax.plot(J[:, 0], J[:, 1], ".", color="k", ms=2.5, alpha=alpha)


def draw_mesh(ax, V, faces):
    tri = V[faces]                                         # (F,3,3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    light = np.array([0.3, -0.5, -0.8]); light /= np.linalg.norm(light)
    sh = np.clip(np.abs(n @ light), 0, 1) * 0.65 + 0.3
    order = np.argsort(-tri[:, :, 2].mean(1))              # 远的先画
    cols = np.stack([0.93 * sh, 0.76 * sh, 0.66 * sh, np.ones_like(sh)], 1)[order]
    ax.add_collection(PolyCollection(tri[order][:, :, :2], facecolors=cols, edgecolors="none", antialiased=False))


def main():
    name = sys.argv[1]
    ncol = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    mano = HM.Mano()
    H = np.load(os.path.join(SRC, "npz", name + ".npz"), allow_pickle=True)
    X = H["joints_cam"].astype(np.float64)
    T = X.shape[0]
    old = np.load(os.path.join(SRC, "hands", "hand_%s.npz" % name), allow_pickle=True)["hand3d_cam"].astype(np.float64)
    rr = np.load(os.path.join(SRC, "_hamer_result", "hamer_%s.npz" % name), allow_pickle=True)
    raw = np.full((T, 2, 21, 3), np.nan)
    for j, m in zip(rr["joints"], rr["meta"]):
        raw[m["i"], m["k"]] = j
    new = np.load(os.path.join(OUTD, "out", "hand43_%s.npz" % name), allow_pickle=True)
    Jn, Vn, st = new["hand3d_cam"].astype(np.float64), new["verts_cam"].astype(np.float64), new["state"]
    frames = np.linspace(2, T - 3, ncol).astype(int)
    lab_state = {0: "原样", 1: "深度镜像", 2: "翻面", 3: "都翻", 4: "不信这帧"}
    fig, axes = plt.subplots(6, ncol, figsize=(2.1 * ncol, 12.6))
    R = 0.16
    for ci, t in enumerate(frames):
        for k in (0, 1):
            wr = X[t, 9 + k]
            el = X[t, 7 + k]
            for ri, kind in enumerate(("旧版", "原始", "新版")):
                ax = axes[k * 3 + ri, ci]
                ax.plot([el[0], wr[0]], [el[1], wr[1]], "-", color="#888", lw=5, alpha=0.5, solid_capstyle="round")
                if kind == "旧版":
                    J = old[t, k]
                    if np.isfinite(J).all():
                        draw_skel(ax, J)
                elif kind == "原始":
                    J = raw[t, k]
                    if np.isfinite(J).all():
                        draw_skel(ax, J - J[0] + wr)
                else:
                    V = Vn[t, k]
                    f = mano.faces if k == 1 else mano.faces[:, ::-1]
                    draw_mesh(ax, V, f)
                    draw_skel(ax, Jn[t, k], lw=0.8, alpha=0.7)
                ax.set_xlim(wr[0] - R, wr[0] + R)
                ax.set_ylim(wr[1] + R, wr[1] - R)          # y 向下
                ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])
                if ci == 0:
                    ax.set_ylabel("%s手 · %s" % ("左" if k == 0 else "右", kind), fontsize=11)
                ttl = "帧 %d" % t if (k == 0 and ri == 0) else ""
                if kind == "新版":
                    ttl = lab_state[int(st[t, k])]
                ax.set_title(ttl, fontsize=8)
    fig.suptitle("%s  —  旧版(040 刚体化) / 原始逐帧 / 新版(hand43)；灰粗线=前臂；纯 3D 渲染，无视频画面" % name, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = os.path.join(OUTD, "render_%s.png" % name)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
