# -*- coding: utf-8 -*-
"""常识 · 修改前后对照考卷。

**尺子尽量用已有的，不重写**：
  噪声 σ、手相对前臂角加速度、和 RTMW 2D 手点的吻合度、每秒换路次数 —— analysis/hum46_rulers.py（任务-046）的函数直接 import；
  转折点保留、挥拍时转速 —— _claude_手部诊断/sweep4.py 的同一套算法（那个脚本一 import 就跑，没法 import，算法照抄在 turning()）。
这里只补两样别处没有的：
  A. 用户 11-13 亲手指出的 4 帧（红色面朝前、手背不朝对手）
  B. 拍面朝向的常识检验（不依赖击球时刻标注）：前挥帧里"击球面迎着运动方向"的比例、击球面朝前半球的比例
  C. 击球朝向检验（组员标的时刻 ±15 帧里前向腕速最大的那一帧——标注多为整秒，标注帧本身常常不在击球上）
     口径：直板一律用红色正手面；横板正手用正手面、反手用反手面；发球用正手面。

用法：
  python exam.py --tag 现版 --cfg "{\\"know_on\\": false}"
  python exam.py --tag 常识 --cfg "{}"
  python exam.py --show 现版 常识          # 并排打印
  选项：--segs v71,v70   只跑部分段
结果存 <DATA_ROOT>/_claude_手部诊断\\常识\\exam_<tag>.json
"""
import os
from paths import DATA_ROOT
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import glob
import json
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AN = r"E:\乒乓球动作识别-WB-040\analysis"
sys.path.insert(0, AN)
import hand43_mano as HM                      # noqa: E402
import hand43_track as HT                     # noqa: E402
import hand43_prior as HP                     # noqa: E402
import hum46_rulers as RU                     # noqa: E402  任务-046 的尺子
if os.environ.get("EXAM_H_DIR"):
    HT.H_DIR = os.environ["EXAM_H_DIR"]          # 换一版身体骨架来考（比如任务-047 的保极值骨架）
    print("注意：身体骨架换成了", HT.H_DIR, flush=True)
from hand43_mano import log_so3               # noqa: E402

RACK = DATA_ROOT + "/_claude_手部诊断\racket"
USER4 = [("H_hum40_v71_0_89", 11), ("H_hum40_v71_407_771", 94), ("H_hum40_v71_407_771", 223), ("H_hum40_v71_407_771", 266)]
BACK = {"反手弧圈", "反手弹击", "反手搓球", "反手推挡", "反手拨球"}
PEN_VIDS = {"66", "70", "71"}                 # 用户确认的直板（grip_truth.json）


def med5(a):
    out = a.copy()
    for t in range(len(a)):
        w = a[max(0, t - 2):t + 3]
        w = w[np.isfinite(w).all(1)]
        out[t] = np.median(w, 0) if len(w) else np.nan
    return out


def turning(ref, fin, prom_min=15.0, win=8):
    """sweep4.py 的转折点保留：参考曲线（选中假设的 5 帧中位）上显著度 ≥15° 的转折点，最终曲线在那里保住了多少。"""
    rs = []
    T = len(ref)
    for d in range(3):
        for sgn in (1, -1):
            v = sgn * ref[:, d]
            f = sgn * fin[:, d]
            for t in range(1, T - 1):
                if not (np.isfinite(v[t - 1:t + 2]).all() and v[t] >= v[t - 1] and v[t] > v[t + 1]):
                    continue
                lo, hi = max(0, t - win), min(T, t + win + 1)
                L, R = v[lo:t], v[t + 1:hi]
                if not (np.isfinite(L).any() and np.isfinite(R).any()):
                    continue
                pr = min(v[t] - np.nanmin(L), v[t] - np.nanmin(R))
                if pr < prom_min:
                    continue
                base = max(np.nanmin(L), np.nanmin(R))
                rs.append((np.nanmax(f[max(0, t - 1):t + 2]) - base) / pr)
    return rs


def face_ref():
    """每段的握法、红色面法向在手模板系里的方向（取现有 racket45 结果，固定下来，免得考卷跟着被考的东西变）。"""
    p = os.path.join(HERE, "face_ref.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    out = {}
    for f in sorted(glob.glob(os.path.join(RACK, "racket45_H_*.npz"))):
        r = np.load(f, allow_pickle=True)
        out[os.path.basename(f)[9:-4]] = dict(grip=str(r["grip"]), hand=int(r["hand"]),
                                              a_face=[float(x) for x in np.asarray(r["R_rh"], float)[:, 2]],
                                              y_axis=[float(x) for x in np.asarray(r["R_rh"], float)[:, 1]])
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def run(tag, cfg_upd, segs):
    mano = HM.Mano()
    cfg = dict(HT.CFG)
    cfg.update(cfg_upd)
    fr = face_ref()
    labels = json.load(open(os.path.join(HERE, "labels_snapshot.json"), encoding="utf-8"))
    names = sorted(fr)
    if segs:
        names = [n for n in names if any(s in n for s in segs)]
    E = mano.E_rest
    out = dict(tag=tag, cfg=cfg_upd, segs={}, user4=[], hits=[])
    for n in names:
        c = HT.process_clip(mano, n, cfg=cfg)
        k = c["dom"] if c["dom"] is not None else 1
        r = c["res"][k]
        T = len(r["state"])
        fps = c["fps"]
        X = c["X"]
        vid = n.split("_")[2][1:]
        grip = fr[n]["grip"]
        a_face = np.asarray(fr[n]["a_face"], float)
        if grip == "pen" and cfg.get("know_pen_roll_deg"):
            a_face = HM.exp_so3(np.asarray(fr[n]["y_axis"], float) * np.radians(cfg["know_pen_roll_deg"])) @ a_face
        _X, _fps, _f0, st = None, None, None, None
        import hand43_track as _HT
        st = json.loads(str(np.load(os.path.join(_HT.H_DIR, n + ".npz"), allow_pickle=True)["settings"]))
        ctx = HP.context(X, fps, k, session_key=st.get("session_key"))
        nrm = np.einsum("tij,j->ti", r["R0"], a_face)                 # 红色面法向（右手约定；13 段都是右手）
        palm = np.einsum("tij,j->ti", r["R0"], mano.n_rest)
        nf, nu = nrm @ ctx["fwd"], nrm @ ctx["up"]
        vhat = HP.unit(ctx["v_wr"])
        nv = np.einsum("ti,ti->t", nrm, vhat)
        fw = ctx["v_fwd"] > 1.0
        # 已有的尺子
        sig = RU.noise_sigma(r)
        acc = RU.accel_series(r)
        arm = X[:, (HT.R_SH, HT.R_EL, HT.R_WR)]
        rt, rt_ok = RU.rtmw_series(mano, n, r, arm, c["focal"]) if k == 1 else (None, None)
        sel = np.full((T, 3), np.nan)
        for t in range(T):
            if r["valid"][t] and r["state"][t] < 4:
                sel[t] = HT.wrist_angles(r["W_hyp"][t, r["state"][t]])
        tps = turning(med5(sel), r["angles"])
        W = r["W_fin"]
        w = np.array([np.degrees(log_so3(W[t + 1] @ W[t].T)) for t in range(T - 1)])
        vrot = np.linalg.norm(w, axis=1)
        pk = np.argsort(-r["om"])[:20]
        swing = float(np.median([vrot[max(0, i - 2):i + 2].max() for i in pk]))
        ex = np.array([np.linalg.norm(HT.limit_excess(r["angles"][t], r["rel"][t], cfg)) for t in range(T)])
        stt = r["state"]
        obs = r["src"] == 0
        # 和"哪一面朝镜头"证据（任务-048 的球拍颜色 + 用户确认的胶皮颜色）一致的帧
        cev = os.path.join(DATA_ROOT + "/_claude_手部诊断/常识", "color_ev", n + ".npy")
        col_n = col_ok = 0
        if os.path.exists(cev):
            cf = np.load(cev).astype(float)
            m = cf != 0
            see = np.einsum("ti,ti->t", nrm, -HP.unit(X[:, HT.R_WR]))
            col_n, col_ok = int(m.sum()), int(((see * cf) > 0)[m].sum())
        out["segs"][n] = dict(
            grip=grip, T=T, vid=vid,
            sig=float(np.nanmedian(sig)), acc_med=float(np.nanmedian(acc)), acc_p90=float(np.nanpercentile(acc, 90)),
            rtmw_med=float(np.nanmedian(rt[rt_ok])) if rt is not None and rt_ok.any() else None,
            rtmw_mean=float(np.nanmean(rt[rt_ok])) if rt is not None and rt_ok.any() else None,
            rtmw_frames=[int(t) for t in np.where(rt_ok)[0]] if rt is not None else [],
            rtmw_vals=[float(x) for x in rt[rt_ok]] if rt is not None else [],
            nv=float((np.diff(stt) != 0).sum() / (T / fps)), tps=[float(x) for x in tps], swing=swing,
            over_pct=float((ex > 15).mean() * 100),
            st=[int((stt == i).sum()) for i in range(5)], src=[int((r["src"] == i).sum()) for i in range(3)],
            fwd_pct=float((nf > 0).mean() * 100), back_pct=float((nf < -0.3).mean() * 100),
            up_pct=float((nu > 0).mean() * 100),
            n_fw=int(fw.sum()), lead_pct=float((nv[fw] > 0).mean() * 100) if fw.any() else None,
            lead_abs_pct=float((np.abs(nv[fw]) > 0.2).mean() * 100) if fw.any() else None,
            twist_med=float(np.median(r["angles"][obs, 0])) if obs.sum() >= 5 else None,
            dev_med=float(np.median(r["angles"][obs, 2])) if obs.sum() >= 5 else None,
            obs_angles=[[float(x) for x in a] for a in r["angles"][obs]],
            habit=[float(x) for x in r["habit"]] if r.get("habit") is not None else None, habit_src=r.get("habit_src", ""),
            know_cost_mean=float(np.mean(r["know_cost"])), inferred=int(np.sum(r["inferred"])),
            col_n=col_n, col_ok=col_ok)
        for nm, f in USER4:
            if nm == n:
                out["user4"].append(dict(seg=n[8:], frame=f, red_fwd=float(nf[f]), red_up=float(nu[f]),
                                         palm_fwd=float(palm[f] @ ctx["fwd"]), palm_up=float(palm[f] @ ctx["up"]),
                                         state=int(stt[f]), src=int(r["src"][f]), conf=float(r["conf"][f]),
                                         # 修对 = 红面朝前，且手背没有朝向对手（手背 = −手心；手心朝上/朝侧都不算手背朝对手）
                                         ok=bool(nf[f] > 0.3 and palm[f] @ ctx["fwd"] > -0.3)))
        for h in labels.get(n, []):
            fi = h["frame"]
            lo, hi = max(0, fi - 15), min(T, fi + 16)
            pkf = lo + int(np.argmax(ctx["v_fwd"][lo:hi]))
            s = -1.0 if (grip != "pen" and h["tech"] in BACK) else 1.0
            s_old = -1.0 if h["tech"] in BACK else 1.0
            lo2, hi2 = max(0, pkf - 1), min(T, pkf + 2)
            hf = HP.unit(np.median(nrm[lo2:hi2], 0))
            hl = HP.unit(np.median(nrm[max(0, fi - 2):fi + 3], 0))
            rng = np.random.default_rng(1000 + fi)
            rv = HP.unit(rng.normal(size=(200, 3)))
            fixn = HP.unit(np.median(nrm, 0))
            out["hits"].append(dict(seg=n[8:], grip=grip, tech=h["tech"], frame=fi, peak=pkf, v_peak=float(ctx["v_fwd"][pkf]),
                                    face_fwd=float(s * hf @ ctx["fwd"]), face_lead=float(s * hf @ vhat[pkf]),
                                    face_up=float(s * hf @ ctx["up"]),
                                    lab_fwd=float(s * hl @ ctx["fwd"]), lab_fwd_oldrule=float(s_old * hl @ ctx["fwd"]),
                                    fix_fwd=float(s * fixn @ ctx["fwd"]), rand_fwd=float((rv @ ctx["fwd"] > 0).mean())))
        print("  %s 完成" % n[8:], flush=True)
    json.dump(out, open(os.path.join(HERE, "exam_%s.json" % tag), "w", encoding="utf-8"), ensure_ascii=False)
    return out


def show(tags):
    D = [json.load(open(os.path.join(HERE, "exam_%s.json" % t), encoding="utf-8")) for t in tags]
    names = [n for n in D[0]["segs"] if all(n in d["segs"] for d in D)]
    arrow = lambda vals, fmt: " → ".join((fmt % v) if v is not None else "—" for v in vals)
    print("== A. 用户指出的 4 帧（红面·正前方 > 0.3 且 手背没朝对手[手心·正前方 > −0.3] 算修对）==")
    for i in range(len(D[0]["user4"])):
        u0 = D[0]["user4"][i]
        print("  %-12s 第 %3d 帧 | 红面·前 %s | 红面·上 %s | 手心·前 %s | %s" % (
            u0["seg"], u0["frame"], arrow([d["user4"][i]["red_fwd"] for d in D if i < len(d["user4"])], "%+.2f"),
            arrow([d["user4"][i]["red_up"] for d in D if i < len(d["user4"])], "%+.2f"),
            arrow([d["user4"][i]["palm_fwd"] for d in D if i < len(d["user4"])], "%+.2f"),
            " → ".join("对" if d["user4"][i]["ok"] else "错" for d in D if i < len(d["user4"]))))
    print("\n== B. 逐段（%s）==" % " → ".join(tags))
    print("%-14s %-5s | 红面朝前%% | 红面朝后%%(<-0.3) | 前挥帧 n: 迎球面%% | 旋后中位 | 2D吻合(均) | 晃动(中位) | 换路/秒 | 超限%% | 推测帧" % ("段", "握法"))
    for n in names:
        S = [d["segs"][n] for d in D]
        print("%-14s %-5s | %s | %s | %3d: %s | %s | %s | %s | %s | %s | %s" % (
            n[8:], S[0]["grip"], arrow([s["fwd_pct"] for s in S], "%3.0f"), arrow([s["back_pct"] for s in S], "%3.0f"),
            S[0]["n_fw"], arrow([s["lead_pct"] for s in S], "%3.0f"), arrow([s["twist_med"] for s in S], "%+4.0f"),
            arrow([s["rtmw_mean"] for s in S], "%.3f"), arrow([s["acc_med"] for s in S], "%.1f"),
            arrow([s["nv"] for s in S], "%.1f"), arrow([s["over_pct"] for s in S], "%2.0f"),
            arrow([s["st"][4] for s in S], "%3d")))
    print("\n== C. 汇总 ==")
    for label, sel in (("全部 13 段", lambda s: True), ("直板 5 段", lambda s: s["grip"] == "pen"), ("横板 8 段", lambda s: s["grip"] != "pen")):
        ns = [n for n in names if sel(D[0]["segs"][n])]
        if not ns:
            continue
        line = "  %-9s" % label
        # RTMW：各版本都有值的同一批帧
        common = {}
        for n in ns:
            fs = None
            for d in D:
                s = set(d["segs"][n]["rtmw_frames"])
                fs = s if fs is None else fs & s
            common[n] = fs
        for nm, fn in (
            ("2D吻合均值(同帧)", lambda d: np.mean([v for n in ns for f, v in zip(d["segs"][n]["rtmw_frames"], d["segs"][n]["rtmw_vals"]) if f in common[n]])),
            ("晃动(段中位的中位)", lambda d: np.median([d["segs"][n]["acc_med"] for n in ns])),
            ("转折点保留%", lambda d: 100 * np.median([x for n in ns for x in d["segs"][n]["tps"]])),
            ("转折点个数", lambda d: sum(len(d["segs"][n]["tps"]) for n in ns)),
            ("挥拍转速°/帧", lambda d: np.median([d["segs"][n]["swing"] for n in ns])),
            ("换路/秒", lambda d: np.median([d["segs"][n]["nv"] for n in ns])),
            ("超限帧%", lambda d: np.mean([d["segs"][n]["over_pct"] for n in ns])),
            ("颜色证据一致%(只算胶皮颜色确认过的段)", lambda d: 100 * sum(d["segs"][n].get("col_ok", 0) for n in ns) / max(1, sum(d["segs"][n].get("col_n", 0) for n in ns))),
            ("前挥迎球面%", lambda d: 100 * np.sum([d["segs"][n]["lead_pct"] / 100 * d["segs"][n]["n_fw"] for n in ns if d["segs"][n]["n_fw"]]) / max(1, np.sum([d["segs"][n]["n_fw"] for n in ns]))),
        ):
            line += " | %s %s" % (nm, " → ".join("%.3f" % fn(d) if "吻合" in nm else "%.1f" % fn(d) for d in D))
        print(line)
    print("\n== D. 击球朝向（标注 ±15 帧内前向腕速最大的那一帧；直板一律红面，横板反手用反手面）==")
    for label, sel in (("全部", lambda h: True), ("直板", lambda h: h["grip"] == "pen"), ("横板", lambda h: h["grip"] != "pen")):
        line = "  %-4s" % label
        for nm, key, thr in (("击球面朝前半球", "face_fwd", 0.0), ("击球面迎着运动", "face_lead", 0.0), ("在标注帧上朝前(新口径)", "lab_fwd", 0.0),
                             ("在标注帧上朝前(旧口径)", "lab_fwd_oldrule", 0.0), ("对照:整段固定朝向", "fix_fwd", 0.0)):
            vals = []
            for d in D:
                hs = [h for h in d["hits"] if sel(h)]
                vals.append("%d/%d" % (sum(h[key] > thr for h in hs), len(hs)))
            line += " | %s %s" % (nm, " → ".join(vals))
        hs = [h for h in D[0]["hits"] if sel(h)]
        line += " | 对照:随机 %.0f%%" % (100 * np.mean([h["rand_fwd"] for h in hs]) if hs else float("nan"))
        print(line)
    print("\n== E. 握法判据（按视频合并，观测帧的旋后中位 / 桡尺偏中位；阈值：旋后≥25 或 桡尺偏≥−1 判直板，旋后≤10 且 桡尺偏≤−10 判横板）==")
    vids = sorted({D[0]["segs"][n]["vid"] for n in names})
    for v in vids:
        line = "  v%s（用户确认：%s）" % (v, "直板" if v in PEN_VIDS else "横板")
        for d in D:
            A = np.array([a for n in names if d["segs"][n]["vid"] == v for a in d["segs"][n]["obs_angles"]]).reshape(-1, 3)
            if len(A) < 30:
                line += " | 帧太少"
                continue
            tw, dv = float(np.median(A[:, 0])), float(np.median(A[:, 2]))
            g = "直板" if (tw >= 25 or dv >= -1) else ("横板" if (tw <= 10 and dv <= -10) else "不确定")
            line += " | %+4.0f / %+4.0f → %s" % (tw, dv, g)
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--segs", default="")
    ap.add_argument("--show", nargs="*")
    a = ap.parse_args()
    if a.show:
        show(a.show)
    else:
        run(a.tag, json.loads(a.cfg), [s for s in a.segs.split(",") if s])
        show([a.tag])
