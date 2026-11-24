#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 关节力矩汇总表：从各段 H npz 的 settings["T"] 汇总 CSV。

口径（hum40_opensim_c.py）：无实测外力（GRF/球拍力）——下肢/骨盆力矩作废；
上肢与躯干力矩为从链动力学、量级合理；身高体重默认 1.75m/70kg 需单标。
"""
import csv
import glob
import json
import os

import numpy as np
from paths import DATA_ROOT

NPZ_DIR = DATA_ROOT + "/_wb_040\npz"
CSV_OUT = DATA_ROOT + "/_wb_040\关节力矩.csv"

# 汇总的列（上肢+躯干核心，列名按 Rajagopal 简模型）
PICK = ["arm_flex_r_moment", "arm_add_r_moment", "elbow_flex_r_moment",
        "wrist_flex_r_moment", "wrist_dev_r_moment", "pro_sup_r_moment",
        "arm_flex_l_moment", "arm_add_l_moment", "elbow_flex_l_moment",
        "wrist_flex_l_moment", "wrist_dev_l_moment", "pro_sup_l_moment",
        "L5_S1_Flex_Ext_moment"]
CN = {"arm_flex_r_moment": "肩屈伸_R", "arm_add_r_moment": "肩外内收_R",
      "elbow_flex_r_moment": "肘屈伸_R", "wrist_flex_r_moment": "腕屈伸_R",
      "wrist_dev_r_moment": "腕偏转_R", "pro_sup_r_moment": "前臂旋转_R",
      "arm_flex_l_moment": "肩屈伸_L", "arm_add_l_moment": "肩外内收_L",
      "elbow_flex_l_moment": "肘屈伸_L", "wrist_flex_l_moment": "腕屈伸_L",
      "wrist_dev_l_moment": "腕偏转_L", "pro_sup_l_moment": "前臂旋转_L",
      "L5_S1_Flex_Ext_moment": "腰屈伸"}


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(NPZ_DIR, "H_hum40_*.npz"))):
        name = os.path.basename(p).replace(".npz", "")
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        T = st.get("T")
        if not T:
            print("  %-28s 无 C 档力矩，跳过" % name)
            continue
        row = [name]
        for cn in PICK:
            row.append(T["peaks"].get(cn))
        rows.append(row)
    with open(CSV_OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["段"] + [CN.get(cn, cn) + "峰值(Nm)" for cn in PICK])
        w.writerows(rows)
    print("CSV → %s（%d 段）" % (CSV_OUT, len(rows)))


if __name__ == "__main__":
    main()
