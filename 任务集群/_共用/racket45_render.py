# -*- coding: utf-8 -*-
r"""racket45 · 纯 3D 渲染核对图（只有手的网格和拍子，**没有任何视频画面**）。

每段挑 8 帧：上排 = 相机视角，下排 = 绕竖直轴转 90° 的侧视角（看拍面朝向）。
用法：python analysis/racket45_render.py H_hum40_v74_766_923 [帧数]
输出：<DATA_ROOT>/_claude_手部诊断\racket\render_<段>.png
"""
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
from hand43_mano import unit  # noqa: E402
import racket45_grip as RG  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]


def main():
    name = sys.argv[1]
    ncol = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    mano = HM.Mano()
    r = np.load(os.path.join(RG.OUT, "racket45_%s.npz" % name), allow_pickle=True)
    hv = np.load(os.path.join(RG.OUT, "racket45_%s_handverts.npy" % name)).astype(np.float64)
    h43 = np.load(os.path.join(RG.H43_DIR, "hand43_%s.npz" % name), allow_pickle=True)
    X = np.load(os.path.join(RG.H_DIR, name + ".npz"), allow_pickle=True)["joints_cam"].astype(np.float64)
    k = int(r["hand"])
    T = X.shape[0]
    frames = np.linspace(2, T - 3, ncol).astype(int)
    fig, axes = plt.subplots(2, ncol, figsize=(2.3 * ncol, 5.0))
    faces_r = mano.faces if k == 1 else mano.faces[:, ::-1]
    faces_o = mano.faces if k == 0 else mano.faces[:, ::-1]
    for ci, t in enumerate(frames):
        wr = X[t, 9 + k]
        # 相机系 → 两个视角：相机视角(x 右, y 下) / 侧视(绕过腕的竖直轴转 90°)
        ups = np.array([0.0, -1.0, 0.0])
        for ri in range(2):
            ax = axes[ri, ci]
            if ri == 0:
                ex, ey, ed = np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, -1.0])   # ed 指向观众
            else:
                ex, ey, ed = np.array([0, 0, 1.0]), np.array([0, -1.0, 0]), np.array([1.0, 0, 0])
            prj = lambda P: np.stack([(P - wr) @ ex, (P - wr) @ ey], -1)
            items = []

            def add_mesh(V, F, base):
                tri = V[F]
                n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
                sh = 0.35 + 0.6 * np.abs(n @ ed)
                dep = (tri @ ed).mean(1)
                for i in range(len(tri)):
                    items.append((dep[i], prj(tri[i]), tuple(c * sh[i] for c in base) + (1.0,)))
            add_mesh(hv[t], faces_r, (0.93, 0.76, 0.66))
            vo = h43["verts_cam"][t, 1 - k].astype(np.float64)
            add_mesh(vo, faces_o, (0.80, 0.80, 0.86))
            bl = r["blade"][t].astype(np.float64)
            items.append(((bl @ ed).mean(), prj(bl), (0.85, 0.2, 0.2, 0.55)))
            hd = r["handle"][t].astype(np.float64)
            for side in (-1, 1):
                pass
            items.sort(key=lambda it: it[0])
            for _, poly, col in items:
                ax.add_collection(PolyCollection([poly], facecolors=[col], edgecolors="none"))
            h2 = prj(hd)
            ax.plot(h2[:, 0], h2[:, 1], "-", color="#6b4226", lw=5, alpha=0.9, solid_capstyle="round")
            el = X[t, 7 + k]
            f2 = prj(np.stack([el, wr]))
            ax.plot(f2[:, 0], f2[:, 1], "-", color="#999", lw=6, alpha=0.5, solid_capstyle="round")
            c2 = prj(r["center"][t][None].astype(np.float64))[0]
            n2 = prj((r["center"][t] + 0.08 * r["normal"][t])[None].astype(np.float64))[0]
            ax.annotate("", xy=n2, xytext=c2, arrowprops=dict(arrowstyle="->", color="#c00", lw=1.5))
            ax.set_xlim(-0.22, 0.22)
            ax.set_ylim(-0.22, 0.22)
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title("帧 %d" % t, fontsize=9)
            if ci == 0:
                ax.set_ylabel("相机视角" if ri == 0 else "侧视（转 90°）")
    g = {"shake": "横板", "pen": "直板"}[str(r["grip"])]
    fig.suptitle("%s · 持拍手=%s · %s · 红=拍面（箭头=正手面朝向）褐=拍柄 灰=前臂；纯 3D 渲染，无视频画面" % (name, "左右"[k], g), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(RG.OUT, "render_%s.png" % name)
    fig.savefig(out, dpi=100)
    print(out)


if __name__ == "__main__":
    main()
