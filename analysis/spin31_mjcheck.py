# -*- coding: utf-8 -*-
"""任务-031 第 3 步 f：与原版 MuJoCo 仿真交叉验证（服务器上跑，需 mujoco + 原仓库）。

做什么
  取原版 `SpinAndTrajectoryTableTennis/simulation/mujocosimulation.py` 的 XML
  （含它真实的球几何/fluidcoef/contact 参数），把球的初态设成和我们仿真器
  完全一样，积分 0.2 s（不触台/不触网），逐步对比位置。
  同时用我们的 RK4 仿真器跑同一初态（CD=0.235 对应 MuJoCo 的钝体阻力系数；
  MuJoCo 的 Magnus 系数 C_M 与我们 C_S 的换算关系按 ½ρA·C_S·r = ½ρV·C_M 推，
  C_S = 4/3·C_M，代码里两种都试并报差）。

命令（服务器）
  /gemini/code/envs/spin31/bin/python analysis/spin31_mjcheck.py \
      --repo /gemini/code/zoo/spin31/repos/SpinAndTrajectoryTableTennis \
      --n 100 --out /gemini/code/zoo/spin31/out/mjcheck.json

输出
  mjcheck.json：每组初态的 MuJoCo 与自研仿真的位置差 RMS/最大（毫米），
  以及按 CD 拟合后的最优值。
"""
import argparse
import json
import os
import sys

import numpy as np


def run_mujoco(xml, ic, T=0.2, dt=1e-3):
    import mujoco
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    n = int(round(T / dt))
    data.qpos[0:3] = ic[:3]
    data.qvel[0:3] = ic[3:6]
    data.qvel[3:6] = ic[6:9]
    pos = np.zeros((n + 1, 3))
    for k in range(n + 1):
        pos[k] = data.qpos[0:3]
        mujoco.mj_step(model, data)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="mjcheck.json")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.repo, "simulation"))
    sys.path.insert(0, a.repo)
    # 原版模块 import 了渲染用的 mujoco_viewer，我们只要物理，塞个空壳
    import types
    if "mujoco_viewer" not in sys.modules:
        stub = types.ModuleType("mujoco_viewer")
        stub.MujocoViewer = object
        sys.modules["mujoco_viewer"] = stub
    import mujocosimulation as M   # 原版模块：XML 已在导入时格式化好

    sys.path.insert(0, os.getcwd())   # 保证 analysis.* 先于 repo 解析
    from analysis.spin31_sim import SimParams, simulate_one

    os.chdir(a.repo)   # XML 里的贴图是相对路径 simulation/black.png
    rng = np.random.default_rng(31)
    rows = []
    for i in range(a.n):
        # 初态：台面上方 1.2-2.0 m，朝 +x 飞，带旋转，0.2 s 内不触台
        x0 = np.array([rng.uniform(-1.5, 0.5), rng.uniform(-0.5, 0.5),
                       rng.uniform(1.2, 2.0)])
        v0 = np.array([rng.uniform(3, 10), rng.uniform(-1, 1), rng.uniform(-1, 1)])
        w0 = rng.uniform(-150, 150, 3)
        ic = np.concatenate([x0, v0, w0])
        mj = run_mujoco(M.XML, ic)
        # 我们的仿真：CD=0.235（MuJoCo 钝体系），C_S=4/3（C_M=1 的换算）
        for cs, tag in ((4.0 / 3.0, "cs4_3"), (1.0, "cs1")):
            pos, vel, omg, t, ev = simulate_one(x0, v0, w0,
                                                SimParams(CD=0.235, CS=cs, e=0.9, mu=0.25),
                                                t_max=0.2)
            mj_n = mj[:len(pos)]
            d = np.linalg.norm(pos - mj_n, axis=1) * 1000  # mm
            rows.append(dict(i=i, tag=tag, rms_mm=float(np.sqrt(np.mean(d ** 2))),
                             max_mm=float(d.max())))
    import collections
    summary = {}
    for tag in ("cs4_3", "cs1"):
        v = [r["rms_mm"] for r in rows if r["tag"] == tag]
        mx = [r["max_mm"] for r in rows if r["tag"] == tag]
        summary[tag] = dict(rms_mean=float(np.mean(v)), rms_p90=float(np.percentile(v, 90)),
                            max_mean=float(np.mean(mx)))
    json.dump(dict(summary=summary, rows=rows), open(a.out, "w"), indent=1)
    print("MuJoCo vs 自研仿真（%d 组初态，0.2 s）：" % a.n)
    for tag, s in summary.items():
        print("  %-6s RMS 均值 %.1f mm  P90 %.1f mm  最大 %.1f mm" % (
            tag, s["rms_mean"], s["rms_p90"], s["max_mean"]))


if __name__ == "__main__":
    main()
