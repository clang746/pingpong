#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 用发力动作反推手部状态（生物力学诊断，零额外输入）。

回答用户 11-11 的问题：有没有「通过发力动作推测手部状态」的纠正方式？
有，而且全部可以用项目已有数据算出来，不需要测力台、不需要人工标注：

  1. 手性不变量 χ = sign(det(食指根-腕, 小指根-腕, 拇指尖-腕))。
     左右手镜像必反号；单目 3D 深度歧义会让 χ 在帧间翻转。
     整段做多数投票 → 少数帧判为「手性翻转」，可自动镜像纠正。
  2. 握拍手（W.dom_arm）在发力链「手」峰附近应满足 JSSM 2020 的
     「手+拍一刚体」：掌-前臂夹角波动小；非握拍手用于平衡，姿态变化更大。
     用掌法向角速度（°/s）与手峰窗口内掌角标准差量化。
  3. 前臂旋前/旋后力矩（pro_sup_*）与腕屈伸力矩（wrist_flex_*）在
     击球前应时序耦合；手性镜像会破坏左右侧的符号关系，可作二次校验。
  4. 把以上做成训练损失或损失权重，就能让下一版模型自己学会纠正，
     而不是靠人工规则硬压（这就是「生物力学 + 模型训练」的落点）。

输出：_wb_040/手性生物力学诊断.csv（每段每手一行）+ 控制台摘要。
只做诊断，不改任何产物。
"""
import csv
import glob
import json
import math
import os

import numpy as np
from paths import DATA_ROOT

BASE = DATA_ROOT + "/_wb_040"
HANDS = os.path.join(BASE, "hands")
NPZ = os.path.join(BASE, "npz")
OUT = os.path.join(BASE, "手性生物力学诊断.csv")


def unit(V):
    return V / (np.linalg.norm(V, axis=-1, keepdims=True) + 1e-12)


def chi(P):
    a, b, c = P[5] - P[0], P[17] - P[0], P[4] - P[0]
    return int(np.sign(np.linalg.det(np.stack([a, b, c]))))


def ang(a, b):
    c = np.clip(np.einsum("ij,ij->i", unit(a), unit(b)), -1, 1)
    return np.degrees(np.arccos(c))


def main():
    rows = []
    for hp in sorted(glob.glob(os.path.join(HANDS, "hand_H_hum40_*.npz"))):
        seg = os.path.basename(hp).replace("hand_H_hum40_", "").replace(".npz", "")
        npz = os.path.join(NPZ, "H_hum40_" + seg + ".npz")
        d = np.load(npz, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        W = st.get("W", {})
        TS = (st.get("T") or {}).get("series", {})
        fps = float(d["fps"]) if "fps" in d.files else 30.0
        Xc = np.asarray(d["joints_cam"], np.float64)
        H = np.asarray(np.load(hp, allow_pickle=True)["hand3d_cam"], np.float64)
        dom = W.get("dom_arm")
        hand_peak = (W.get("chain") or {}).get("手", {}).get("t")
        side = "r" if dom == "右" else "l"
        ps = np.asarray(TS.get("pro_sup_%s_moment" % side, []), np.float64)
        wf = np.asarray(TS.get("wrist_flex_%s_moment" % side, []), np.float64)
        n = min(len(ps), len(wf))
        if n > 10 and ps[:n].std() > 1e-9 and wf[:n].std() > 1e-9:
            corr = float(np.corrcoef(ps[:n], wf[:n])[0, 1])
        else:
            corr = float("nan")

        for k in (0, 1):
            rel = H[:, k] - H[:, k, 0:1, :]
            cs = np.array([chi(rel[t]) for t in range(len(rel))])
            maj = int(np.sign(cs.sum())) or 1
            flip = float(np.mean(cs != maj))
            e1 = unit(rel[:, 9])
            fore = unit(Xc[:, 9 if k == 0 else 10] - Xc[:, 7 if k == 0 else 8])
            palm = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", e1, fore), -1, 1)))
            nn = np.cross(e1, unit(rel[:, 5] - rel[:, 17]))
            rollv = ang(nn[:-1], nn[1:]) * fps
            peak_i = int(hand_peak * fps) if hand_peak is not None else len(rel) // 2
            w = slice(max(0, peak_i - 3), min(len(rel), peak_i + 4))
            stab = float(np.std(palm[w])) if w.stop > w.start else float("nan")
            is_dom = (k == 0 and dom == "左") or (k == 1 and dom == "右")
            # 疑似异常：手性不稳，或握拍手在发力峰附近姿态大幅波动
            suspect = (flip > 0.10) or (is_dom and np.isfinite(stab) and stab > 20.0)
            rows.append(dict(
                seg=seg, hand=("左" if k == 0 else "右"), dominant=int(is_dom),
                chi_majority=maj, chi_flip_ratio=round(flip, 3),
                palm_forearm_med=round(float(np.median(palm)), 1),
                roll_vel_med=round(float(np.median(rollv)), 1),
                peak_window_palm_std=round(stab, 1) if np.isfinite(stab) else "",
                prosup_wrist_corr=round(corr, 3) if np.isfinite(corr) else "",
                suspect=int(suspect)))
    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("CSV ->", OUT, "（%d 行）" % len(rows))
    print("=== 握拍手 vs 非握拍手（生物力学分工）===")
    for flag, name in ((1, "握拍手"), (0, "非握拍手")):
        sub = [r for r in rows if r["dominant"] == flag]
        print("  %s：掌法向角速度中位 %.1f°/s，手峰窗口掌角波动中位 %.1f°，手性翻转率中位 %.3f" %
              (name, np.median([r["roll_vel_med"] for r in sub]),
               np.median([r["peak_window_palm_std"] for r in sub if r["peak_window_palm_std"] != ""]),
               np.median([r["chi_flip_ratio"] for r in sub])))
    bad = [r for r in rows if r["suspect"]]
    print("=== 疑似需要纠正 %d 手 ===" % len(bad))
    for r in bad:
        print("  ", r["seg"], r["hand"], "χ翻转率", r["chi_flip_ratio"],
              "峰窗口波动", r["peak_window_palm_std"])
    print("说明：suspect 只作提示，不自动改数据；下一轮可把 χ 投票/刚体稳定性写进训练损失。")


if __name__ == "__main__":
    main()
