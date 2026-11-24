# -*- coding: utf-8 -*-
"""任务-051 第 3 步：生成"按 fps 换算参数"的 cfg 副本（_wb_051，不切生产）。

规则（049/051 定的口径）：
  时长类（帧数）× k；速度类（cm/帧）÷ k；k = 输入fps / 30。
  距离类（cm/m）、置信度、m/s 类（本就是物理单位）不动。
只改副本；生产 analysis/hum40_cfg.json 一字不动。
"""
import json
import os
import sys

DUR = [  # 时长类（帧）：×k
    ("contact", "min_seg_frames"),
    ("anthro", "step_min_frames"),
    ("anthro", "step_ramp_frames"),
    ("anthro", "drop_smooth_win"),
    ("anthro", "r_min_frames"),
    ("smooth", "deadband_run"),
    ("smooth", "lift_smooth_win"),
    ("smooth", "min_run"),
    ("fit", "min_run"),
]
VEL = [  # 速度类（cm/帧）：÷k
    ("smooth", "vmax_foot_cm"),
    ("smooth", "vmax_root_cm"),
    ("smooth", "dirty_root_cm"),
    ("smooth", "dirty_joint_cm"),
]


def main():
    fps = float(sys.argv[1])
    out = sys.argv[2]
    k = fps / 30.0
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "hum40_cfg.json"),
                         encoding="utf-8"))
    scaled = []
    for sec, key in DUR:
        v = cfg.get(sec, {}).get(key)
        if isinstance(v, (int, float)):
            cfg[sec][key] = max(1, int(round(v * k)))
            scaled.append("%s.%s: %s->%s" % (sec, key, v, cfg[sec][key]))
    for sec, key in VEL:
        v = cfg.get(sec, {}).get(key)
        if isinstance(v, (int, float)):
            cfg[sec][key] = round(v / k, 3)
            scaled.append("%s.%s: %s->%s" % (sec, key, v, cfg[sec][key]))
    cfg["_fps_scaled"] = {"k": k, "输入fps": fps,
                          "口径": "时长类×k、速度类(cm/帧)÷k、距离/置信度/m/s 不动（任务-051 第3步）",
                          "scaled": scaled}
    json.dump(cfg, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("k=%.2f 写出 %s" % (k, out))
    for s in scaled:
        print("  " + s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
