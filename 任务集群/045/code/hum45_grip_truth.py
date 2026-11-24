# -*- coding: utf-8 -*-
"""hum45 · 按配置里的握法重搭球拍（HISTORICAL：11-13 之后由 Claude 的 racket45_grip 直接从
 `_claude_手部诊断/grip_truth.json` 读握法并产出 racket45_*.npz，**本脚本已退休**，
 只在需要单独复算某段几何时用；输出到 _wb_040/racket45_truth/，不再是页面来源）。

原始说明：按用户确认的握法重搭球拍（v66/v70 = 直板，其余横板）。

用户 11-13 确认：「v66、v70 是直板」。此前 `racket45_grip.decide()` 用统计判据把 13 段全判成横板，
其 logodds_shake 只有 0.18–9.67（v66/v70_193 的 |logodds|<1，实质是横板先验在投票），
所以这不是"调参能救"的问题——直接用确认标签覆盖。

本脚本只重做「拍子怎么锁在手上」这一步：
  读 hand43 的手形（中位 theta）→ fit_grip(kind='pen'|'shake') 让手指让位 →
  把拍面/拍柄/法向按 R_rh/o_rh 存进手模板系 → 写 racket45_<段>.npz
输出目录 `_wb_040/racket45_truth/`，**不改 Claude 的原产物**。

之后：
  python analysis/hum40_racket45_prep.py --src <上目录>   # 压成页面模板
  python analysis/hum40_rebuild_page.py                   # 重建页面

用法：
  HAND43_MANO=... python analysis/hum45_grip_truth.py
  HAND43_MANO=... python analysis/hum45_grip_truth.py --segs H_hum40_v66_0_274
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")

DATA = os.environ.get("PINGPONG_DATA", DATA_ROOT)
H43 = os.path.join(DATA, "_claude_手部诊断", "out")
OUT = os.path.join(DATA, "_wb_040", "racket45_truth")

# 统一配置（Claude 11-13 建的）：_claude_手部诊断/grip_truth.json
# source=用户确认 的优先；新视频不在这里时按横板（应由程序自动判，见 racket45_grip.auto_grip_by_twist）
GRIP_CFG = os.path.join(DATA, "_claude_手部诊断", "grip_truth.json")


def load_grip_truth():
    try:
        with open(GRIP_CFG, encoding="utf-8") as f:
            d = json.load(f)
    except Exception as e:
        print("  ⚠ 读不到 %s（%s），全部按横板" % (GRIP_CFG, e))
        return {}
    return {k: v for k, v in d.items() if isinstance(v, dict) and "grip" in v}


GRIP_TRUTH = load_grip_truth()
# 用户 11-13 指出 v66 右手跟踪不稳（用于页面提示，不参与几何）
TRACK_WARN = {"v66": "此段右手跟踪抖动较大（负责人反馈），拍子跟随手的抖动"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segs", nargs="*", default=None)
    a = ap.parse_args()

    import hand43_mano as HM
    import racket45_grip as RG

    mano = HM.Mano(os.environ.get("HAND43_MANO"))
    os.makedirs(OUT, exist_ok=True)
    names = sorted(os.path.basename(p)[7:-4] for p in glob.glob(os.path.join(H43, "hand43_H_*.npz")))
    if a.segs:
        names = a.segs

    rows = []
    for n in names:
        vid = n.split("_")[2]
        grip = GRIP_TRUTH.get(vid, {}).get("grip", "shake")
        try:
            r = RG.place_clip(mano, n, 1, grip)
        except Exception as e:                                   # 单段失败不影响其它
            print("  %-24s 失败：%s" % (n[8:], e), flush=True)
            continue
        np.savez_compressed(
            os.path.join(OUT, "racket45_%s.npz" % n),
            blade=r["blade"].astype(np.float32), handle=r["handle"].astype(np.float32),
            center=r["center"].astype(np.float32), normal=r["normal"].astype(np.float32),
            hand=np.int8(r["hand"]), grip=np.str_(grip), src=r["src"],
            grip_theta=r["theta"].astype(np.float32),
            R_rh=r["R_rh"].astype(np.float32), o_rh=r["o_rh"].astype(np.float32),
            hand3d_cam=r["hand_j"].astype(np.float32),
            note=np.str_("racket45 按用户确认握法重搭（%s）；其余口径同 Claude 原版" % grip))
        rep = r["rep"]
        rows.append(dict(video=vid, seg=n[8:], grip=grip,
                         pen_frac=round(rep["穿模顶点比例"], 4),
                         deep_mm=round(rep["最深穿入_mm"], 1),
                         finger_move=round(rep["手指平均改动_度"], 1),
                         web_mm=round(rep["虎口到柄轴_mm"], 1)))
        print("  %-24s %-8s 握法=%-5s 穿模 %.1f%%/%.1fmm 手指改 %.0f° 虎口到柄轴 %.1fmm"
              % (n[8:], vid, grip, rep["穿模顶点比例"] * 100, rep["最深穿入_mm"],
                 rep["手指平均改动_度"], rep["虎口到柄轴_mm"]), flush=True)

    with open(os.path.join(OUT, "grip_truth.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "用户 11-13 确认", "truth": GRIP_TRUTH,
                   "track_warn": TRACK_WARN, "rows": rows}, f, ensure_ascii=False, indent=1)
    print("\n写出 %d 段 → %s" % (len(rows), OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
