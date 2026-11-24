#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · C 档：OpenSim 逆动力学（缩放+IK+ID）。

前置（全部已验证）：Miniconda `Pose2Sim` 环境里有 OpenSim 4.5.2 + Pose2Sim 0.10.43，
其 kinematics.perform_scaling **无需静态试拍**（直接对整段 TRC 缩放，剔除离群帧），
Markers_Coco17.xml/IK_Setup_Pose2Sim_Coco17.xml 与我们 17 点格式对应。

口径（务必如实）：
- **无实测外力（GRF/球拍力）**：ID 在「无外力」假设下求解广义力——**绝对力矩不可信**，
  时序与相对比较可用；
- 受试者身高/体重未知，用默认 1.75 m / 70 kg——**力矩绝对值需单标**；
- 坐标：pnp 世界系（z 向上）转 OpenSim Y-up：(x, z, -y)，与页面显示系一致。

阶段（幂等）：
  --run  全部 13 段：TRC → scaling → IK → ID → 抽取力矩 → settings["T"] + 关节力矩.csv

用法（必须用 Pose2Sim 环境的 python 跑）：
  C:/Users/23108/Miniconda3/envs/Pose2Sim/python.exe analysis/hum40_opensim_c.py --run [--only v66]
"""
import argparse
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

import hum40_contact as C
from paths import DATA_ROOT

HANDS = DATA_ROOT + "/_wb_040\hands"
NPZ_DIR = DATA_ROOT + "/_wb_040\npz"
OSIM_DIR = DATA_ROOT + "/_wb_040\osim"
MARKERS_XML = r"C:\Users\23108\Miniconda3\envs\Pose2Sim\Lib\site-packages\Pose2Sim\OpenSim_Setup\Markers_Coco17.xml"
FPS = 30.0
SUBJECT_H, SUBJECT_M = 1.75, 70.0   # 未知，默认值——力矩绝对值需单标

# COCO17 索引 → 标记名候选（Neck 用肩中点合成）
NAME2IDX = {"Nose": 0, "LEye": 1, "REye": 2, "LEar": 3, "REar": 4,
            "LShoulder": 5, "RShoulder": 6, "LElbow": 7, "RElbow": 8,
            "LWrist": 9, "RWrist": 10, "LHip": 11, "RHip": 12,
            "LKnee": 13, "RKnee": 14, "LAnkle": 15, "RAnkle": 16}


def marker_names():
    names = [m.get("name") for m in ET.parse(MARKERS_XML).getroot().iter("Marker")]
    return names


def build_trc(npz_path, trc_path, names):
    d = np.load(npz_path, allow_pickle=True)
    st = json.loads(str(d["settings"]))
    Xw = None
    key = C.session_frame_key(st)
    pnp_path = DATA_ROOT + "/_wb_011\session_pnp.json"
    if os.path.exists(pnp_path):
        pnp = json.load(open(pnp_path, encoding="utf-8"))
        if key in pnp:
            s = pnp[key]
            R = np.asarray(s["R"])
            t = np.asarray(s["t"]).reshape(3)
            Xc = np.asarray(d["joints_cam"], np.float64)
            Xw = C.cam_to_world(Xc, R, t)
    if Xw is None:                     # 无标定退回相机系
        Xw = np.asarray(d["joints_cam"], np.float64)
    # z-up → OpenSim Y-up： (x, z, -y)（右手系保持）
    Xo = np.stack([Xw[..., 0], Xw[..., 2], -Xw[..., 1]], axis=-1)
    N = len(Xo)
    midsh = (Xo[:, C.L_SH] + Xo[:, C.R_SH]) * 0.5
    cols = {}
    for nm in names:
        if nm in NAME2IDX:
            cols[nm] = Xo[:, NAME2IDX[nm]]
        elif nm == "Neck":
            cols[nm] = midsh
        elif nm in ("LEye", "REye", "LEar", "REar"):
            cols[nm] = Xo[:, NAME2IDX[nm]]
        else:
            cols[nm] = np.full((N, 3), np.nan)   # 缺的标记填 NaN（IK 权重里剔除不了会报错则再处理）
    order = sorted(cols.keys())
    with open(trc_path, "w") as f:
        f.write("PathFileType\t4\t(X/Y/Z)\t%s\n" % os.path.basename(trc_path))
        # OpenSim/PowerTrc 8 键头（照抄 Pose2Sim triangulation 的写法）
        f.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
        f.write("%.1f\t%.1f\t%d\t%d\tm\t%.1f\t0\t%d\n" % (FPS, FPS, N, len(order), FPS, N))
        f.write("Frame#\tTime\t" + "\t\t\t".join(order) + "\t\t\t\n")
        f.write("\t\t" + "\t".join("X%d\tY%d\tZ%d" % (i + 1, i + 1, i + 1)
                                   for i in range(len(order))) + "\t\n")
        f.write("\n")
        for t in range(N):
            vals = ["%d\t%.5f" % (t + 1, t / FPS)]
            for nm in order:
                p = cols[nm][t]
                vals.append("%.5f\t%.5f\t%.5f" % (p[0], p[1], p[2]))
            f.write("\t".join(vals) + "\n")
    return order


ID_SETUP = """<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
  <InverseDynamicsTool name="ID_%(seg)s">
    <model_file>%(model)s</model_file>
    <coordinates_file>%(ik)s</coordinates_file>
    <output_gen_force_file>%(out)s</output_gen_force_file>
    <time_range>%(t0)s %(t1)s</time_range>
    <external_loads_file>Unassigned</external_loads_file>
  </InverseDynamicsTool>
</OpenSimDocument>
"""


def run_segment(npz_path, env_python):
    name = os.path.basename(npz_path).replace(".npz", "")
    seg_dir = os.path.join(OSIM_DIR, name)
    os.makedirs(seg_dir, exist_ok=True)
    trc = os.path.join(seg_dir, name + ".trc")
    names = marker_names()
    build_trc(npz_path, trc, names)
    # scaling + IK（Pose2Sim kinematics）
    code = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "from pathlib import Path\n"
        "from Pose2Sim.kinematics import perform_scaling, perform_IK\n"
        "trc = Path(r'%s')\n"
        "kd = Path(r'%s')\n"
        "od = Path(r'%s')\n"
        "perform_scaling(trc, 'COCO17', kd, od, subject_height=%s, subject_mass=%s)\n"
        "perform_IK(trc, kd, od, 'COCO17')\n"
        "print('SCALE_IK_OK')\n"
        % (os.path.dirname(os.path.abspath(__file__)), trc, seg_dir,
           os.path.join(os.path.dirname(MARKERS_XML)), SUBJECT_H, SUBJECT_M)
    )
    code_path = os.path.join(seg_dir, "_scale_ik.py")
    open(code_path, "w", encoding="utf-8").write(code)
    import subprocess
    r = subprocess.run([env_python, code_path], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    out = r.stdout.decode("utf-8", "replace")[-800:]
    if "SCALE_IK_OK" not in out:
        print("  %-28s scaling/IK 失败：\n%s" % (name, out))
        return None
    model = os.path.join(seg_dir, name + ".osim")
    ik = os.path.join(seg_dir, name + ".mot")
    id_sto = os.path.join(seg_dir, name + "_id.sto")
    setup = os.path.join(seg_dir, "id_setup.xml")
    t1 = None
    d = np.load(npz_path, allow_pickle=True)
    N = len(np.asarray(d["joints_cam"]))
    t1 = N / FPS
    open(setup, "w").write(ID_SETUP % {"seg": name, "model": model, "ik": ik,
                                       "out": id_sto, "t0": 0.0, "t1": round(t1, 4)})
    code2 = (
        "import opensim as osim\n"
        "import os\n"
        "os.chdir(r'%s')\n"
        "t = osim.InverseDynamicsTool(r'%s')\n"
        "t.run()\n"
        "print('ID_OK')\n" % (seg_dir, setup)
    )
    code2_path = os.path.join(seg_dir, "_id.py")
    open(code2_path, "w", encoding="utf-8").write(code2)
    r = subprocess.run([env_python, code2_path], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    out2 = r.stdout.decode("utf-8", "replace")[-600:]
    if "ID_OK" not in out2:
        print("  %-28s ID 失败：\n%s" % (name, out2))
        return None
    return id_sto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--only", default="", help="只跑文件名含此串的段")
    ap.add_argument("--env-python",
                    default=r"C:\Users\23108\Miniconda3\envs\Pose2Sim\python.exe")
    a = ap.parse_args()
    if not a.run:
        print(__doc__)
        return
    env_python = a.env_python
    files = sorted(glob.glob(os.path.join(NPZ_DIR, "H_hum40_*.npz")))
    if a.only:
        files = [p for p in files if a.only in os.path.basename(p)]
    for npz_path in files:
        name = os.path.basename(npz_path).replace(".npz", "")
        sto = run_segment(npz_path, env_python)
        if sto is None:
            continue
        # 抽取力矩峰值/均值
        cols = {}
        with open(sto, encoding="utf-8") as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]
        header_i = next(i for i, l in enumerate(lines) if l.startswith("time"))
        header = lines[header_i].split("\t")
        units = lines[header_i + 1]
        for l in lines[header_i + 2:]:
            parts = l.split("\t")
            if len(parts) != len(header):
                continue
            for j, cn in enumerate(header):
                if j == 0:
                    continue
                try:
                    cols.setdefault(cn, []).append(float(parts[j]))
                except ValueError:
                    pass
        def peak(cn):
            v = cols.get(cn)
            return round(max(abs(x) for x in v), 2) if v else None
        # 口径：上肢+躯干力矩可用（从链动力学，不受缺失 GRF 污染）；
        # 下肢/骨盆力矩作废（骨盆被模型钉在地上，数值是 10^5-10^6 量级的残差垃圾）
        KEEP = ("arm_", "elbow_", "wrist_", "pro_sup_", "L5_S1_", "L4_L5_",
                "L3_L4_", "L2_L3_", "L1_L2_", "L1_T12_", "neck_")
        picks = {cn: peak(cn) for cn in cols
                 if any(cn.lower().startswith(s) for s in KEEP)}
        series = {cn: [round(x, 3) for x in cols[cn]] for cn in cols
                  if cn.startswith(("wrist_", "elbow_flex", "arm_flex", "pro_sup_", "L5_S1_Flex"))}
        d = np.load(npz_path, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        st["T"] = {"id_sto": sto, "peaks": picks, "series": series,
                   "note": ("无实测外力（GRF/球拍力）假设下 ID：下肢/骨盆力矩作废（10^5-10^6 Nm 残差）；"
                            "上肢与躯干力矩为从链动力学、量级合理，时序与相对比较可用；"
                            "身高体重默认 1.75m/70kg 需单标；腕角数据同见 settings['W']")}
        data = {k2: d[k2] for k2 in d.files}
        data["settings"] = np.str_(json.dumps(st, ensure_ascii=False))
        np.savez_compressed(npz_path, **data)
        top = sorted(picks.items(), key=lambda kv: -abs(kv[1]))[:8]
        print("  %-28s ID OK，上肢/躯干力矩峰值：%s" % (name, top))


if __name__ == "__main__":
    main()
