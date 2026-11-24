# -*- coding: utf-8 -*-
"""核对"看得清的帧信检测，只有被挡住的帧才用常识猜"（用户 11-15）。
每一帧算：常识版最终朝向 和 不用常识那一遍的最终朝向 差多少度；最终朝向离"原始识别"（没经过任何改判）多远。
分档看常识在看得清的帧上改了多少：
  程序自己判的 看得清 / 过渡 / 看不清（hand43_track 的 unclear：手够大、不糊、原始识别自己稳 = 看得清）
  conf   手在画面里的大小 × 运动模糊（只由骨架算，看不见遮挡）
  noise  这一带检测自己有多跳（度）
  agree  HaMeR 原始识别投回画面和 RTMW 2D 手点的形状误差——两个独立模型对不对得上（程序没用它，纯旁证）
用法：python audit_clear.py [cfg json]   （默认线上配置）"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import glob
import json
import sys

import numpy as np

sys.path.insert(0, r"E:\乒乓球动作识别-WB-040\analysis")
import hand43_mano as HM          # noqa: E402
import hand43_track as HT         # noqa: E402
import hum46_rulers as RU         # noqa: E402

mano = HM.Mano()
E = mano.E_rest
PALM = [0, 5, 9, 13, 17]
names = sorted(os.path.basename(p)[6:-4] for p in glob.glob(os.path.join(HT.RAW_DIR, "hamer_H_*.npz")))
cfg_on = dict(HT.CFG)
if len(sys.argv) > 1:
    cfg_on.update(json.loads(sys.argv[1]))
cfg_off = dict(HT.CFG)
cfg_off["know_on"] = False
USER4 = {("v71_0_89", 11), ("v71_407_771", 94), ("v71_407_771", 223), ("v71_407_771", 266)}
NL = chr(10)
rows = []
for n in names:
    a = HT.process_clip(mano, n, cfg=cfg_off)
    b = HT.process_clip(mano, n, cfg=cfg_on)
    k = b["dom"]
    ra, rb = a["res"][k], b["res"][k]
    T = len(rb["state"])
    arm = b["X"][:, (HT.R_SH, HT.R_EL, HT.R_WR)]
    d = np.array([HT.geo_deg(ra["R0"][t], rb["R0"][t]) for t in range(T)])
    r0 = dict(ra)
    R00 = np.full((T, 3, 3), np.nan)
    for t in range(T):
        if ra["valid"][t]:
            R00[t] = ra["F"][t] @ ra["W_hyp"][t, 0] @ E.T
    r0["R0"] = R00
    e0, ok0 = RU.rtmw_series(mano, n, r0, arm, b["focal"])
    eb, okb = RU.rtmw_series(mano, n, rb, arm, b["focal"])
    ea, oka = RU.rtmw_series(mano, n, ra, arm, b["focal"])
    unc = rb["unclear"] if "unclear" in rb else np.full(T, np.nan)
    for t in range(T):
        rows.append(dict(seg=n[8:], t=t, grip=(b["know"] or {}).get("grip") or "", d=d[t], conf=rb["conf"][t], noise=ra["noise"][t],
                         agree=e0[t] if ok0[t] else np.nan, e_on=eb[t] if okb[t] else np.nan, e_off=ea[t] if oka[t] else np.nan,
                         st_on=int(rb["state"][t]), st_off=int(ra["state"][t]), w=float(rb["know_w"][t]), unclear=float(unc[t]),
                         raw_on=HT.geo_deg(rb["R0"][t], R00[t]) if ra["valid"][t] else np.nan,
                         raw_off=HT.geo_deg(ra["R0"][t], R00[t]) if ra["valid"][t] else np.nan))
KEYS = ("d", "conf", "noise", "agree", "e_on", "e_off", "st_on", "st_off", "w", "unclear", "raw_on", "raw_off")
R = {k: np.array([x[k] for x in rows], float) for k in KEYS}
seg = np.array([x["seg"] for x in rows])
grip = np.array([x["grip"] for x in rows])
N = len(rows)
print("共 %d 帧（13 段握拍手）。常识把最终朝向改了：>10° 的 %.0f%%，>30° 的 %.0f%%，>60° 的 %.0f%%" % (
    N, 100 * (R["d"] > 10).mean(), 100 * (R["d"] > 30).mean(), 100 * (R["d"] > 60).mean()))


def line(lab, m):
    mm = m & np.isfinite(R["e_on"]) & np.isfinite(R["e_off"])
    mr = m & np.isfinite(R["raw_on"])
    print("  %-22s | %4d (%2.0f%%) | %3.0f%% | %3.0f%% → %3.0f%% | %s" % (
        lab, m.sum(), 100 * m.mean(), 100 * (R["d"][m] > 30).mean(),
        100 * (R["raw_off"][mr] > 30).mean() if mr.any() else float("nan"), 100 * (R["raw_on"][mr] > 30).mean() if mr.any() else float("nan"),
        ("%.3f → %.3f（%d 帧）" % (R["e_off"][mm].mean(), R["e_on"][mm].mean(), mm.sum())) if mm.sum() >= 5 else "—"))


HDR = " | 帧数 | 被常识改 >30° | 最终结果离原始识别 >30° 的比例: 不用常识 → 用常识 | 和 2D 手点的误差: 不用常识 → 用常识"
if np.isfinite(R["unclear"]).any():
    print(NL + "★按程序自己判的「看得清 / 看不清」分" + HDR)
    line("看得清（常识权重 0）", R["unclear"] == 0)
    line("过渡", (R["unclear"] > 0) & (R["unclear"] < 1))
    line("看不清（常识全开）", R["unclear"] == 1)
print(NL + "按 conf（大小×模糊）分" + HDR)
for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.01)):
    line("%.2f ~ %.2f" % (lo, hi), (R["conf"] >= lo) & (R["conf"] < hi))
print(NL + "按 检测自己有多跳（度）分" + HDR)
for lo, hi in ((0, 3), (3, 5), (5, 8), (8, 12), (12, 1000)):
    line("%d ~ %d" % (lo, hi), (R["noise"] >= lo) & (R["noise"] < hi))
print(NL + "按 HaMeR 和 RTMW 对不对得上（形状误差，旁证）分" + HDR)
for lo, hi in ((0, 0.15), (0.15, 0.25), (0.25, 0.4), (0.4, 0.6), (0.6, 10)):
    line("%.2f ~ %.2f" % (lo, hi), (R["agree"] >= lo) & (R["agree"] < hi))
print(NL + "逐段：握法 帧数 | 置信中位 | 噪声σ中位 | 看得清的帧占比 | 被常识改 >30° 的比例")
for s in sorted(set(seg)):
    m = seg == s
    print("  %-14s %-5s %4d | %.2f | %4.1f° | %3.0f%% | %3.0f%%" % (s, grip[m][0], m.sum(), np.median(R["conf"][m]), np.median(R["noise"][m]),
          100 * np.mean(R["unclear"][m] == 0) if np.isfinite(R["unclear"][m]).any() else float("nan"), 100 * (R["d"][m] > 30).mean()))
print(NL + "用户标的 4 帧：置信 / 噪声σ / HaMeR-RTMW 误差 / 看不清程度(0 看得清,1 看不清) / 常识权重 / 被常识改了多少度 / 选中的假设 不用常识→用常识")
for x in rows:
    if (x["seg"], x["t"]) in USER4:
        print("  %-12s 第 %3d 帧 | %.2f | %4.1f° | %s | %.2f | %.2f | %4.0f° | %d → %d" % (
            x["seg"], x["t"], x["conf"], x["noise"], "%.2f" % x["agree"] if np.isfinite(x["agree"]) else "—", x["unclear"], x["w"], x["d"], x["st_off"], x["st_on"]))
