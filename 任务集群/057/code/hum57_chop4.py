# -*- coding: utf-8 -*-
"""任务-057 验收第 4 项：055 考试里 4 拍搓球，三种 infer_mode 下的 α / γ / state（含符号约定）。
拍面用逐段 racket45 normal（页面那块拍子，主口径，同 hum55_exam）；速度=拍面中心差分。
"""
import json
import os
import sys
from paths import DATA_ROOT

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, r"E:/乒乓球动作识别-WB-040/analysis")
import hand43_prior as HP  # noqa: E402

DATA = DATA_ROOT
COMMON = os.path.join(DATA, "_claude_手部诊断", "常识")
H_DIR = os.path.join(DATA, "_claude_手部诊断", "out")
R_DIR = os.path.join(DATA, "_claude_手部诊断", "racket")
M2_DIR = os.path.join(DATA, "_wb_032", "npz")

# (段, 帧号, 技术) —— 055 考试的 4 拍搓球；握法从 face_ref
HITS = [("v66_0_274", 90, "反手搓球"), ("v72_0_367", 120, "正手快搓"),
        ("v73_1002_1093", 48, "反手搓球"), ("v73_1265_1393", 25, "反手搓球")]
BACK = {"反手弧圈", "反手弹击", "反手搓球", "反手推挡", "反手拨球"}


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
    rows = []
    import hand43_mano as HM
    import hand43_track as HT
    mano = HM.Mano()
    for mode in ("habit", "interp", "smooth"):
        cfg = dict(HT.CFG)
        cfg["infer_mode"] = mode
        for seg, f, tech in HITS:
            name = "H_hum40_" + seg
            c = HT.process_clip(mano, name, cfg=cfg)
            dom = c["dom"]
            r = c["res"][dom]
            R0 = r["R0"]
            state = r["state"]
            T = len(R0)
            mp = m2_path(name)
            m2 = np.load(mp, allow_pickle=True)
            X = np.asarray(m2["joints_cam"], float)
            fps = float(m2["fps"])
            settings = json.loads(str(m2["settings"]))
            ctx = HP.context(X, fps, dom, session_key=settings.get("session_key"))
            grip = fr[name]["grip"]
            s = -1.0 if (grip != "pen" and tech in BACK) else 1.0
            n45 = os.path.join(R_DIR, "racket45_" + name + ".npz")
            if os.path.exists(n45):
                rd = np.load(n45, allow_pickle=True)
                n_rack = np.asarray(rd["normal"], float)
                c_rack = np.asarray(rd["center"], float)
                vc = np.zeros_like(c_rack)
                vc[1:-1] = (c_rack[2:] - c_rack[:-2]) * (fps / 2.0)
                vc[0], vc[-1] = vc[1], vc[-2]
            else:
                a_face = np.asarray(fr[name]["a_face"], float)
                n_rack = np.einsum("tij,j->ti", R0, a_face)
                vc = ctx["v_wr"]
            lo, hi = max(0, f - 1), min(T, f + 2)
            nn = HP.unit(np.median(s * n_rack[lo:hi], 0))
            vv = np.median(vc[lo:hi], axis=0)
            vh = HP.unit(vv) if np.linalg.norm(vv) > 1e-9 else np.zeros(3)
            alpha = float(np.degrees(np.arcsin(np.clip(nn @ ctx["up"], -1, 1))))
            beta = float(np.degrees(np.arcsin(np.clip(vh @ ctx["up"], -1, 1))))
            # track 口径：手姿态 + face_ref 面轴（不依赖 racket45 缓存，直接反映 infer_mode 的影响）
            a_face = np.asarray(fr[name]["a_face"], float)
            n_tr = np.einsum("tij,j->ti", R0, a_face)
            nt = HP.unit(np.median(s * n_tr[lo:hi], 0))
            alpha_t = float(np.degrees(np.arcsin(np.clip(nt @ ctx["up"], -1, 1))))
            # 拍面连续性：推测段相邻帧拍面法向夹角（track 口径）
            ok = (alpha > 0 and beta - alpha < 0)
            lg = bool(r["long_gap"][f]) if r.get("long_gap") is not None else None
            rows.append((mode, seg, f, tech, alpha, beta, beta - alpha, int(state[f]), lg, ok,
                         alpha_t))
    print("%-8s %-14s %4s %-6s %8s %7s %8s %5s %6s %4s %9s" %
          ("mode", "段", "帧", "技术", "α(rack)", "β", "γ", "state", "长缺口", "判", "α(track)"))
    for r in rows:
        print("%-8s %-14s %4d %-6s %+8.1f %+7.1f %+8.1f %5d %6s %4s %+9.1f" %
              (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], ("对" if r[9] else "错"), r[10]))


if __name__ == "__main__":
    main()
