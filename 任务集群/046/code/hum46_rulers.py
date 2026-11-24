# -*- coding: utf-8 -*-
"""任务-046 第 3 步：三种输入（现在 / 居中 / 居中+共识）并排量。

四把尺子（都不需要真值）：
  1. 噪声 σ（每轴，度）：选中路径 W_hyp 的二阶差分估白噪声（同 Claude diag_noise.py）
  2. 手相对前臂角加速度 中位 / p90（°/帧²）：W_fin 相邻帧转角的差分（"晃"的直接量）
  3. 和 RTMW 2D 手点的吻合度：掌面 5 点（腕 + 4 个掌指关节）投回画面后的形状误差（同 eval_rtmw2d.py）
  4. 每秒换路次数：(state 变化次数) / 秒（Viterbi 在翻面假设之间来回换）

=====================================================================
判定口径（**看结果之前写死**，11-13）
A. "居中+共识" vs "现在"，同一批帧（三种输入都算得出该量的帧才算）：
   A1 噪声 σ 在吵的段（v71_0_89 / v71_407_771 / v72_0_367 / v73_13_201 /
      v74_0_113 / v74_1034_1103 / v74_766_923）**中位降幅 ≥ 30%**；
   A2 RTMW 2D 吻合度**不变差**（均值相对"现在"涨幅 < 0.01）；
   A1 且 A2 才算「值得换」；缺一条写「不值得换」并写清缺哪条。
B. 清楚段（v70_193_317 / v70_526_622 / v72_459_550）任何一把尺子比"现在"差 >10%，
   要单独列出来（哪怕整体通过）。
C. 握法判据：按视频合并的旋后（angles[:,0]）中位、桡尺偏（angles[:,2]）中位，
   换输入后挪动 >10° 要写明（判据阈值 pen≥25 / shake≤10）。
=====================================================================
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")
import hand43_mano as HM                      # noqa: E402
import hand43_track as HT                     # noqa: E402
from hand43_mano import log_so3               # noqa: E402

ROOT = DATA_ROOT + "/_wb_046"
INPUTS = [("现在", DATA_ROOT + "/_wb_040\_hamer_result"),
          ("居中", os.path.join(ROOT, "hamer_center")),
          ("居中+共识", os.path.join(ROOT, "hamer_tta"))]
NOISY = ["H_hum40_v71_0_89", "H_hum40_v71_407_771", "H_hum40_v72_0_367", "H_hum40_v73_13_201",
         "H_hum40_v74_0_113", "H_hum40_v74_1034_1103", "H_hum40_v74_766_923"]
CLEAN = ["H_hum40_v70_193_317", "H_hum40_v70_526_622", "H_hum40_v72_459_550"]
PALM = [0, 5, 9, 13, 17]
RULERS = ["sig", "acc_med", "acc_p90", "rtmw_med", "rtmw_mean", "nv"]


def noise_sigma(r, win=15):
    T = len(r["state"])
    Y = np.full((T, 3), np.nan)
    for t in range(T):
        s = r["state"][t]
        if s < 4 and r["valid"][t]:
            Y[t] = np.degrees(log_so3(r["W_hyp"][t, s]))
    e = np.full(T, np.nan)
    for t in range(1, T - 1):
        d = Y[t - 1] - 2 * Y[t] + Y[t + 1]
        if np.isfinite(d).all():
            e[t] = (d ** 2).sum()
    out = np.full(T, np.nan)
    for t in range(T):
        w = e[max(0, t - win):t + win + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 5:
            out[t] = np.sqrt(np.median(w) / (6 * 2.366))
    return out


def accel_series(r):
    """W_fin 相邻帧转角的一阶差分（°/帧²）。长度补齐到 T（尾部两帧无定义 → NaN）。"""
    Wf = r["W_fin"]
    w = np.array([np.degrees(log_so3(Wf[t + 1] @ Wf[t].T)) for t in range(len(Wf) - 1)])
    a = np.linalg.norm(np.diff(w, axis=0), axis=1)
    return np.concatenate([a, [np.nan, np.nan]])


def rtmw_series(mano, name, r, arm, focal):
    """掌面 5 点投回画面的形状误差；返回 (T,) 与「只有 RTMW 也可用」的掩码。"""
    rp = os.path.join(DATA_ROOT + "/_wb_040\h43", "rtmw_%s.npz" % name)
    if not os.path.exists(rp):
        return None, None
    R = np.load(rp, allow_pickle=True)
    P2 = np.asarray(R["pts"], float)[:, 1]          # 只算右手（13 段 dom 全是 1，见结果）
    C2 = np.asarray(R["conf"], float)[:, 1]
    cx, cy = float(R["W"]) / 2.0, float(R["H"]) / 2.0
    T = min(len(P2), len(r["R0"]))
    cm = C2[:T, PALM].mean(1)
    thr = np.percentile(cm, 30)                     # 掌面 5 点平均分在本段前 70%
    err = np.full(T, np.nan)
    ok = np.zeros(T, bool)
    for t in range(T):
        if cm[t] < thr or not np.isfinite(r["R0"][t]).all() or not np.isfinite(arm[t, 2]).all():
            continue
        _, j = mano.forward(mano.Rs_of(r["R0"][t], r["theta"][t]), scale=r["scale"], verts=False)
        p = j[PALM] + arm[t, 2]
        if not np.isfinite(p).all() or p[:, 2].min() <= 1e-6:
            continue
        uv = np.stack([cx + focal * p[:, 0] / p[:, 2], cy + focal * p[:, 1] / p[:, 2]], 1)
        q = P2[t, PALM]
        if not np.isfinite(q).all():
            continue
        a = uv - uv.mean(0)
        b = q - q.mean(0)
        if np.sqrt((b ** 2).sum(1).mean()) < 4:     # 掌宽 < 4px 不许当证据
            continue
        s = max(float((a * b).sum() / max((a * a).sum(), 1e-9)), 0.0)
        err[t] = np.sqrt(((s * a - b) ** 2).sum(1).mean()) / np.sqrt((b ** 2).sum(1).mean())
        ok[t] = True
    return err, ok


def track_clip(mano, name, raw_dir, prior, cfg=HT.CFG):
    HT.RAW_DIR = raw_dir
    X, raw, focal, fps, _d, st = HT.load_clip(name)
    dom = HT.dom_by_speed(X, fps, cfg["dom_ratio"])
    gt = HT.grip_truth().get("v%s" % st.get("video_id"))
    if gt and gt.get("hand") in ("left", "right"):
        dom = 0 if gt["hand"] == "left" else 1
    res = {}
    for k in (0, 1):
        idx = (HT.L_SH, HT.L_EL, HT.L_WR) if k == 0 else (HT.R_SH, HT.R_EL, HT.R_WR)
        arm, J = X[:, idx], raw[:, k]
        if k == 0:
            arm, J = HT._mirror(arm), HT._mirror(J)
        res[k] = HT.track_hand(mano, arm, J, focal, fps, is_dom=(k == dom), grip_prior=prior, cfg=cfg)
    return dict(X=X, raw=raw, focal=focal, fps=fps, dom=dom, res=res, video=str(st.get("video_id")))


def main():
    mano = HM.Mano()
    names = sorted(os.path.basename(p)[6:-4]
                   for p in glob.glob(os.path.join(INPUTS[0][1], "hamer_H_*.npz")))
    print("段数 %d" % len(names), flush=True)
    D = {}
    for lab, rd in INPUTS:
        pj = os.path.join(rd, "_grip_prior.json")
        if not os.path.exists(pj):
            pj = os.path.join(os.path.dirname(rd), os.path.basename(rd).replace("hamer_", "h43_"),
                              "_grip_prior.json")
        if not os.path.exists(pj) and lab == "现在":       # 生产那套的先验存在 Claude 的 out 里
            pj = os.path.join(DATA_ROOT + "/_claude_手部诊断", "out", "_grip_prior.json")
        prior = np.asarray(json.load(open(pj, encoding="utf-8"))["theta"], float) if os.path.exists(pj) else None
        print("== 输入：%s（握姿先验 %s）" % (lab, "有" if prior is not None else "无"), flush=True)
        for nm in names:
            c = track_clip(mano, nm, rd, prior)
            k = c["dom"] if c["dom"] is not None else 1
            r = c["res"][k]
            sig = noise_sigma(r)
            acc = accel_series(r)
            nv = float((np.diff(r["state"]) != 0).sum() / (len(r["state"]) / c["fps"]))
            arm = c["X"][:, (HT.R_SH, HT.R_EL, HT.R_WR) if k == 1 else (HT.L_SH, HT.L_EL, HT.L_WR)]
            err, rt_ok = rtmw_series(mano, nm, r, arm, c["focal"]) if k == 1 else (None, None)
            D[(lab, nm)] = dict(k=k, sig=sig, acc=acc, nv=nv, rt=err, rt_ok=rt_ok,
                                raw_ok=np.isfinite(c["raw"][:, k]).all(axis=(1, 2)),
                                valid=r["valid"], angles=r["angles"], src=r["src"],
                                state=r["state"], video=c["video"], fps=c["fps"])
            print("   %-24s k=%d σ %.1f | acc %.2f/%.2f | RTMW %.3f/%0.3f | 换路 %.1f/s" % (
                nm[8:], k, np.nanmedian(sig), np.nanmedian(acc), np.nanpercentile(acc, 90),
                np.nanmedian(err) if err is not None else float("nan"),
                np.nanmean(err) if err is not None else float("nan"), nv), flush=True)

    # ---- 同一批帧合并 ----
    print("\n== 表 1 · 逐段（三种输入，同一批帧）==", flush=True)
    hdr = "%-16s " % "段" + " ".join("%-26s" % l for l, _ in INPUTS)
    print(hdr)
    print("%-16s " % "" + " ".join("%-26s" % "σ/acc中/acc90/rtmw中/rtmw均/换路" for _ in INPUTS))
    rows = {}
    for nm in names:
        base = D[("现在", nm)]
        T = len(base["valid"])
        m = np.ones(T, bool)
        for lab, _ in INPUTS:
            d = D[(lab, nm)]
            m &= d["raw_ok"] & d["valid"]
        m_rt = m.copy()
        for lab, _ in INPUTS:
            if D[(lab, nm)]["rt_ok"] is not None:
                m_rt &= D[(lab, nm)]["rt_ok"]
        cells = []
        vals = {}
        for lab, _ in INPUTS:
            d = D[(lab, nm)]
            v = dict(
                sig=float(np.nanmedian(d["sig"][m])) if m.any() else float("nan"),
                acc_med=float(np.nanmedian(d["acc"][m])) if m.any() else float("nan"),
                acc_p90=float(np.nanpercentile(d["acc"][m], 90)) if m.any() else float("nan"),
                rtmw_med=float(np.nanmedian(d["rt"][m_rt])) if (d["rt"] is not None and m_rt.any()) else float("nan"),
                rtmw_mean=float(np.nanmean(d["rt"][m_rt])) if (d["rt"] is not None and m_rt.any()) else float("nan"),
                nv=d["nv"],
            )
            vals[lab] = v
            cells.append("%5.2f %5.2f %5.2f %6.3f %6.3f %4.1f" % (
                v["sig"], v["acc_med"], v["acc_p90"], v["rtmw_med"], v["rtmw_mean"], v["nv"]))
        rows[nm] = dict(vals=vals, n=int(m.sum()), n_rt=int(m_rt.sum()), video=base["video"],
                        cov={lab: int((D[(lab, nm)]["raw_ok"]).sum()) for lab, _ in INPUTS})
        print("%-16s " % nm[8:] + " ".join("%-26s" % c for c in cells), flush=True)

    # ---- 覆盖率（HaMeR 有没有多拒收）----
    print("\n== 表 1b · 有手的 (帧,手) 数（同一段三种输入）==", flush=True)
    print("%-16s %-10s %-10s %-10s %s" % ("段", "现在", "居中", "居中+共识", "相对现在"))
    for nm in names:
        c = rows[nm]["cov"]
        print("%-16s %-10d %-10d %-10d %+d / %+d" % (
            nm[8:], c["现在"], c["居中"], c["居中+共识"], c["居中"] - c["现在"], c["居中+共识"] - c["现在"]))

    # ---- 表 2 · 差值 ----
    print("\n== 表 2 · 相对「现在」的变化（%）==", flush=True)
    print("%-16s %-22s %-22s" % ("段", "居中", "居中+共识"))
    for nm in names:
        vs = rows[nm]["vals"]
        b = vs["现在"]
        def fmt(k):
            out = []
            for lab in ("居中", "居中+共识"):
                v = vs[lab][k]
                if not np.isfinite(b[k]) or abs(b[k]) < 1e-9 or not np.isfinite(v):
                    out.append("  —  ")
                else:
                    out.append("%+5.1f%%" % (100 * (v - b[k]) / abs(b[k])))
            return out
        c1, c2 = fmt("sig"), fmt("acc_med")
        r1, r2 = fmt("acc_p90"), fmt("rtmw_mean")
        print("%-16s σ %s/%s  acc中 %s/%s  acc90 %s/%s  rtmw均 %s/%s" % (
            nm[8:], c1[0], c1[1], c2[0], c2[1], r1[0], r1[1], r2[0], r2[1]), flush=True)

    # ---- 判定 ----
    def med(vals):
        v = [x for x in vals if np.isfinite(x)]
        return float(np.median(v)) if v else float("nan")
    sig_now = med([rows[n]["vals"]["现在"]["sig"] for n in NOISY if n in rows])
    sig_tta = med([rows[n]["vals"]["居中+共识"]["sig"] for n in NOISY if n in rows])
    rt_now = np.nanmean([rows[n]["vals"]["现在"]["rtmw_mean"] for n in NOISY if n in rows])
    rt_tta = np.nanmean([rows[n]["vals"]["居中+共识"]["rtmw_mean"] for n in NOISY if n in rows])
    A1 = (sig_tta - sig_now) / sig_now if sig_now else float("nan")
    A2 = rt_tta - rt_now
    print("\n== 判定（口径 A）==")
    print("A1 吵段噪声σ 中位：现在 %.2f → 共识 %.2f（%+.1f%%，要求 ≤ −30%%）" % (sig_now, sig_tta, 100 * A1))
    print("A2 吵段 RTMW 均值：现在 %.4f → 共识 %.4f（%+.4f，要求 < +0.01）" % (rt_now, rt_tta, A2))
    print("结论：%s" % ("值得换" if (A1 <= -0.30 and A2 < 0.01) else "不值得换"))
    print("\n== 判定（口径 B：清楚段变差 >10%）==")
    bad = []
    for nm in CLEAN:
        if nm not in rows:
            continue
        vs = rows[nm]["vals"]
        for k in RULERS:
            b = vs["现在"][k]
            for lab in ("居中", "居中+共识"):
                v = vs[lab][k]
                if np.isfinite(b) and abs(b) > 1e-9 and np.isfinite(v) and (v - b) / abs(b) > 0.10:
                    bad.append((nm[8:], lab, k, b, v))
    if bad:
        for x in bad:
            print("  变差：%s %s %s %.3f → %.3f（%+.0f%%）" % (x[0], x[1], x[2], x[3], x[4], 100 * (x[4] - x[3]) / abs(x[3])))
    else:
        print("  无（清楚段三种输入都在 10% 以内）")

    # ---- 握法判据 ----
    print("\n== 表 3 · 握法判据（按视频合并，观测帧中位）==")
    print("%-6s %-24s %-24s" % ("视频", "旋后 现在→居中→共识", "桡尺偏 现在→居中→共识"))
    agg = {lab: defaultdict(list) for lab, _ in INPUTS}
    for nm in names:
        for lab, _ in INPUTS:
            d = D[(lab, nm)]
            m = d["raw_ok"] & d["valid"] & (d["src"] == 0)
            if m.any():
                agg[lab][D[(lab, nm)]["video"]].append(d["angles"][m])
    for vid in sorted(agg["现在"]):
        A = np.concatenate(agg["现在"][vid])
        line = "%-6s " % ("v" + str(vid))
        for i in (0, 2):
            vals = []
            for lab, _ in INPUTS:
                B = np.concatenate(agg[lab][vid]) if agg[lab][vid] else np.zeros((0, 3))
                vals.append(float(np.median(B[:, i])) if len(B) else float("nan"))
            line += "%+6.1f → %+6.1f → %+6.1f   " % tuple(vals)
        print(line, flush=True)

    json.dump({nm: {lab: rows[nm]["vals"][lab] for lab, _ in INPUTS} for nm in rows},
              open(os.path.join(ROOT, "rulers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nRULERS_OK")


if __name__ == "__main__":
    main()
