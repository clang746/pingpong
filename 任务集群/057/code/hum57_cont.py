# -*- coding: utf-8 -*-
"""任务-057 验收第 5 项：推测段相邻帧拍面法向夹角 < 60°/帧（13 段 × 3 模式，track 口径）。
同时输出：v72_0_367 f117-130 对照（know_flip_extra 0 vs 1.5 在看不清帧上）——058 预研。
"""
import json
import os
import sys
from paths import DATA_ROOT

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, r"E:/乒乓球动作识别-WB-040/analysis")
import hand43_mano as HM  # noqa: E402
import hand43_track as HT  # noqa: E402
import hand43_prior as HP  # noqa: E402

DATA = DATA_ROOT
COMMON = os.path.join(DATA, "_claude_手部诊断", "常识")
H_DIR = os.path.join(DATA, "_claude_手部诊断", "out")
M2_DIR = os.path.join(DATA, "_wb_032", "npz")
MODES = ("habit", "interp", "smooth")


def m2_path(name):
    import glob
    import re
    m = re.search(r"(v\d+_\d+_\d+)", name)
    tail = m.group(1)
    fs = [f for f in glob.glob(os.path.join(M2_DIR, "*" + tail + "*.npz"))
          if "wrist" not in os.path.basename(f) and "hum32" in os.path.basename(f)]
    return fs[0] if fs else None


def main():
    fr = json.load(open(os.path.join(COMMON, "face_ref.json"), encoding="utf-8"))
    mano = HM.Mano()
    print("%-14s %-7s %10s %10s %10s %10s" % ("段", "模式", "推测段内", "推测段内", "全段", "全段"))
    print("%-14s %-7s %10s %10s %10s %10s" % ("", "", "相邻夹角max", "p95", "相邻max", "p95"))
    worst = {}
    for mode in MODES:
        cfg = dict(HT.CFG)
        cfg["infer_mode"] = mode
        for name in sorted(fr):
            c = HT.process_clip(mano, name, cfg=cfg)
            k = c["dom"]
            r = c["res"][k]
            R0 = r["R0"]
            st = r["state"]
            a_face = np.asarray(fr[name]["a_face"], float)
            n = np.einsum("tij,j->ti", R0, a_face)
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            ang = np.degrees(np.arccos(np.clip(np.sum(n[1:] * n[:-1], 1), -1, 1)))  # (T-1)
            both = (st[:-1] == 4) & (st[1:] == 4)
            inf_ang = ang[both]
            ok_inf = inf_ang.max() if len(inf_ang) else 0.0
            p95_inf = float(np.percentile(inf_ang, 95)) if len(inf_ang) else 0.0
            ok_all = ang.max() if len(ang) else 0.0
            p95_all = float(np.percentile(ang, 95)) if len(ang) else 0.0
            print("%-14s %-7s %10.1f %10.1f %10.1f %10.1f" % (name[8:], mode, ok_inf, p95_inf, ok_all, p95_all))
            if ok_inf > worst.get(name[8:], (0, ""))[0]:
                worst[name[8:]] = (ok_inf, mode)
    print("\n超 60°/帧 的段（推测段内）：", {k: v for k, v in worst.items() if v[0] > 60} or "无")


if __name__ == "__main__":
    main()
