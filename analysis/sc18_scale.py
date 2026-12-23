"""任务-018 第 1–3 步：用真脚、腿的延长线定每个场次的尺度 k，再用身高粗核。

第 1 步 真脚：脚踝/脚跟/大脚趾置信度 ≥0.3 且离画面边缘 >10 px 才算「看得见」；
             每帧取画面里更低的那只脚的脚跟，再要求它 ±2 帧内像素移动 <3 px（脚没抬）；
             每帧一个 k，整个场次取中位数，报四分位距。
第 2 步 延长线：膝看得见 → 踝 ≈ 膝 + (膝−髋)×1.0；膝看不见 → 踝 ≈ 髋中 + (髋中−颈)×1.55；
             推出来的像素照样打地面，P_模 用 HMR 对应那只脚的踝。
             必须先在「脚真看得见」的帧上假装看不见、和真脚 k 比；再试用露脚帧实测的比例。
第 3 步 身高：鼻子到脚跟 ×1.07；按 1.55–1.80 m 粗核（看不出性别）。

产物都在 E:\\pingpong_data\\_wb_018\\：
  真脚逐帧.csv、真脚定尺度.csv、延长线逐帧.csv、延长线验证.csv、比例实测.csv、
  尺度总表.csv、sc18_scale.json、可疑\\*.jpg

用法：python analysis/sc18_scale.py            # 1–3 步全做
      python analysis/sc18_scale.py --no-shot  # 不截可疑\\ 的图
"""
import argparse
import csv
import json
import os

import numpy as np

import sc18_common as C

OUT = C.ROOT
THRS = (3.0, 5.0, 8.0, 12.0, 1e9)
R_KNEE = 1.0        # 小腿 ≈ 大腿
R_UP = 1.55         # 髋到踝 ≈ 脖子到髋 ×1.55
H_RANGE = (1.55, 1.80)
TOL = 0.05          # 偏出 5% 以内算「可疑」


# ------------------------------------------------------------------ 杂项
def _write(path, rows, keys=None):
    if not rows:
        open(path, "w", encoding="utf-8-sig").write("")
        return
    keys = keys or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("→", path)


def _pct(a, q):
    return C.pct(a, q)


# ------------------------------------------------------------------ 采数
def collect(pnp):
    """每个场次逐帧把三样都算出来，后面三步共用。"""
    per = {}
    for sk, p in pnp.items():
        vid = p["video"]
        cl = C.load_clip(vid)
        W, H = p["size"]
        kpts, scores, J, n, okf = cl["kpts"], cl["scores"], cl["J"], cl["n"], cl["okf"]

        # 每帧每只脚的脚跟像素（看不见就是 nan）
        heel = {s: np.full((n, 2), np.nan) for s in ("L", "R")}
        for i in range(n):
            for s in ("L", "R"):
                if C.foot_visible(kpts[i], scores[i], W, H, s):
                    heel[s][i] = kpts[i][C.HALPE[s]["heel"]]

        recs = []
        for i in range(n):
            if not okf[i]:
                continue
            rec = dict(sk=sk, vid=vid, i=i, side=None, u=np.nan, v=np.nan, dmax=np.nan,
                       both=False, k_true=np.nan, k_true_ank=np.nan, dist_g=np.nan, dist_m=np.nan,
                       k_knee=np.nan, knee_side="", k_up=np.nan, r_knee=np.nan, r_up=np.nan)

            # ---- 真脚：更低的那只脚跟
            cand = [(s, heel[s][i]) for s in ("L", "R") if np.all(np.isfinite(heel[s][i]))]
            rec["both"] = len(cand) == 2
            if cand:
                s, uv = max(cand, key=lambda x: x[1][1])
                rec["side"], rec["u"], rec["v"] = s, float(uv[0]), float(uv[1])
                r = C.k_from_pixel(uv, J[i][C.BODY[s]["heel"]], p)
                if r:
                    rec["k_true"], rec["dist_g"] = r[0], r[1]
                    rec["dist_m"] = float(np.linalg.norm(J[i][C.BODY[s]["heel"]]))
                r2 = C.k_from_pixel(uv, J[i][C.BODY[s]["ank"]], p)
                if r2:
                    rec["k_true_ank"] = r2[0]
                # ±2 帧内脚跟最大位移（同侧、同一点；有一帧看不见就算不稳定）
                dm, okwin = 0.0, True
                for j in (i - 2, i - 1, i + 1, i + 2):
                    if j < 0 or j >= n or not np.all(np.isfinite(heel[s][j])):
                        okwin = False
                        break
                    dm = max(dm, float(np.linalg.norm(heel[s][j] - uv)))
                rec["dmax"] = dm if okwin else np.inf

            # ---- 膝档：踝 ≈ 膝 + (膝−髋)×1.0
            kc = []
            for s in ("L", "R"):
                d = C.HALPE[s]
                if (scores[i][d["knee"]] >= 0.3 and scores[i][d["hip"]] >= 0.3
                        and np.isfinite(kpts[i][d["knee"]]).all() and np.isfinite(kpts[i][d["hip"]]).all()):
                    kn, hp = kpts[i][d["knee"]], kpts[i][d["hip"]]
                    pred = kn + (kn - hp) * R_KNEE
                    r = C.k_from_pixel(pred, J[i][C.BODY[s]["ank"]], p)
                    if r:
                        kc.append((s, pred[1], r[0]))
            if kc:
                s, _, kk = max(kc, key=lambda x: x[1])
                rec["k_knee"], rec["knee_side"] = kk, s

            # ---- 上身档：踝 ≈ 髋中 + (髋中−颈)×1.55
            if all(scores[i][x] >= 0.3 for x in (C.H_L_HIP, C.H_R_HIP, C.H_NECK)):
                hm = 0.5 * (kpts[i][C.H_L_HIP] + kpts[i][C.H_R_HIP])
                pred = hm + (hm - kpts[i][C.H_NECK]) * R_UP
                P_mid = 0.5 * (J[i][C.BODY["L"]["ank"]] + J[i][C.BODY["R"]["ank"]])
                r = C.k_from_pixel(pred, P_mid, p)
                if r:
                    rec["k_up"] = r[0]

            # ---- 2D 实测比例（这一帧髋膝踝都看得见才量）
            for s in ("L", "R"):
                d = C.HALPE[s]
                if all(scores[i][x] >= 0.3 for x in (d["ank"], d["knee"], d["hip"])):
                    shin = np.linalg.norm(kpts[i][d["ank"]] - kpts[i][d["knee"]])
                    thigh = np.linalg.norm(kpts[i][d["knee"]] - kpts[i][d["hip"]])
                    if thigh > 1:
                        rec["r_knee"] = float(shin / thigh)
                        break
            if all(scores[i][x] >= 0.3 for x in (C.H_L_HIP, C.H_R_HIP, C.H_NECK,
                                                 C.H_L_ANK, C.H_R_ANK)):
                hm = 0.5 * (kpts[i][C.H_L_HIP] + kpts[i][C.H_R_HIP])
                am = 0.5 * (kpts[i][C.H_L_ANK] + kpts[i][C.H_R_ANK])
                neck = kpts[i][C.H_NECK]
                if np.linalg.norm(hm - neck) > 1:
                    rec["r_up"] = float(np.linalg.norm(am - hm) / np.linalg.norm(hm - neck))
            recs.append(rec)
        per[sk] = recs
        print("  %-28s 帧 %4d（有效 %4d）" % (sk, n, len(recs)))
    return per


# ------------------------------------------------------------------ 第 1 步
def step1(per, pnp):
    rowsp, rows = [], []
    for sk, recs in per.items():
        p = pnp[sk]
        kt = np.array([r["k_true"] for r in recs], float)
        dm = np.array([r["dmax"] for r in recs], float)
        sides = [r["side"] for r in recs if r["side"]]
        has = np.isfinite(kt)
        row = dict(场次=sk, 视频=p["video"], 有效帧=len(recs), 有露脚帧=int(has.sum()),
                   左脚帧=sides.count("L"), 右脚帧=sides.count("R"),
                   k_踝口径=round(C.med(np.array([r["k_true_ank"] for r in recs], float)[has]), 4)
                   if has.any() else "")
        for thr in THRS:
            sel = has & np.isfinite(dm) & (dm < thr)
            tag = "全" if thr > 1e8 else "%.0fpx" % thr
            v = kt[sel]
            row["帧_%s" % tag] = int(sel.sum())
            row["k_%s" % tag] = round(C.med(v), 4) if sel.sum() else ""
            if sel.sum() >= 2:
                iqr = C.pct(v, 75) - C.pct(v, 25)
                row["IQR_%s" % tag] = round(iqr, 4)
                row["IQR比_%s" % tag] = round(iqr / C.med(v), 4) if C.med(v) else ""
            else:
                row["IQR_%s" % tag] = ""
                row["IQR比_%s" % tag] = ""
        row["第1步可用"] = "是" if row["帧_3px"] >= 10 else "否（<10 帧）"
        rows.append(row)

        for r in recs:
            if not (np.isfinite(r["k_true"]) or np.isfinite(r["k_knee"]) or np.isfinite(r["k_up"])):
                continue
            rowsp.append({
                "场次": sk, "视频": r["vid"], "帧": r["i"], "更低那只脚": r["side"] or "",
                "双脚都可见": "是" if r["both"] else "",
                "脚跟_u": "" if not np.isfinite(r["u"]) else round(r["u"], 1),
                "脚跟_v": "" if not np.isfinite(r["v"]) else round(r["v"], 1),
                "±2帧位移_px": "" if not np.isfinite(r["dmax"]) else round(r["dmax"], 2),
                "k": "" if not np.isfinite(r["k_true"]) else round(r["k_true"], 4),
                "k_脚踝口径": "" if not np.isfinite(r["k_true_ank"]) else round(r["k_true_ank"], 4),
                "地面距离_m": "" if not np.isfinite(r["dist_g"]) else round(r["dist_g"], 3),
                "模型距离_m": "" if not np.isfinite(r["dist_m"]) else round(r["dist_m"], 3),
                "k_膝档": "" if not np.isfinite(r["k_knee"]) else round(r["k_knee"], 4),
                "k_上身档": "" if not np.isfinite(r["k_up"]) else round(r["k_up"], 4),
            })
    _write(os.path.join(OUT, "真脚逐帧.csv"), rowsp)
    keys = ["场次", "视频", "有效帧", "有露脚帧", "左脚帧", "右脚帧",
            "帧_3px", "k_3px", "IQR_3px", "IQR比_3px",
            "帧_5px", "k_5px", "IQR_5px", "IQR比_5px",
            "帧_8px", "k_8px", "IQR_8px", "IQR比_8px",
            "帧_12px", "k_12px", "IQR_12px", "IQR比_12px",
            "帧_全", "k_全", "IQR_全", "IQR比_全", "k_踝口径", "第1步可用"]
    _write(os.path.join(OUT, "真脚定尺度.csv"), rows, keys)
    print("\n=== 第 1 步 真脚定尺度 ===")
    print("%-28s %5s %7s %7s %7s %8s %8s %s" %
          ("场次", "露脚", "稳定3px", "k(3px)", "IQR", "IQR/中位", "k(不限)", "第1步"))
    for r in rows:
        print("%-28s %5d %7d %7s %7s %8s %8s %s" % (
            r["场次"], r["有露脚帧"], r["帧_3px"], r["k_3px"], r["IQR_3px"],
            r["IQR比_3px"], r["k_全"], r["第1步可用"]))
    return rows, rowsp


# ------------------------------------------------------------------ 第 2 步
def predict(p, r_knee, r_up):
    """给定两个比例，逐帧算延长线的 k（帧号对齐原 clip）。→ (k_knee[n], k_up[n])"""
    cl = C.load_clip(p["video"])
    n = cl["n"]
    kk = np.full(n, np.nan)
    ku = np.full(n, np.nan)
    for i in range(n):
        if not cl["okf"][i]:
            continue
        kpts, scores, J = cl["kpts"][i], cl["scores"][i], cl["J"][i]
        kc = []
        for s in ("L", "R"):
            d = C.HALPE[s]
            if (scores[d["knee"]] >= 0.3 and scores[d["hip"]] >= 0.3
                    and np.isfinite(kpts[d["knee"]]).all() and np.isfinite(kpts[d["hip"]]).all()):
                kn, hp = kpts[d["knee"]], kpts[d["hip"]]
                pred = kn + (kn - hp) * r_knee
                r = C.k_from_pixel(pred, J[C.BODY[s]["ank"]], p)
                if r:
                    kc.append((s, pred[1], r[0]))
        if kc:
            kk[i] = max(kc, key=lambda x: x[1])[2]
        if all(scores[x] >= 0.3 for x in (C.H_L_HIP, C.H_R_HIP, C.H_NECK)):
            hm = 0.5 * (kpts[C.H_L_HIP] + kpts[C.H_R_HIP])
            pred = hm + (hm - kpts[C.H_NECK]) * r_up
            Pm = 0.5 * (J[C.BODY["L"]["ank"]] + J[C.BODY["R"]["ank"]])
            r = C.k_from_pixel(pred, Pm, p)
            if r:
                ku[i] = r[0]
    return kk, ku


def _ver(kt, kp):
    sel = np.isfinite(kt) & np.isfinite(kp)
    if sel.sum() == 0:
        return dict(n=0, 中位差="", 中位绝对差="", P90绝对差="", 最大绝对差="")
    d = 100 * (kp[sel] - kt[sel]) / kt[sel]
    return dict(n=int(sel.sum()), 中位差=round(float(np.median(d)), 1),
                中位绝对差=round(float(np.median(np.abs(d))), 1),
                P90绝对差=round(float(np.percentile(np.abs(d), 90)), 1),
                最大绝对差=round(float(np.max(np.abs(d))), 1))


def step2(per, pnp):
    """先在露脚帧上验证（两档 × 两种比例），再给每个场次出延长线版的 k。"""
    # ---- 一、从露脚帧实测比例
    ratio_rows = []
    for sk, recs in per.items():
        rk = np.array([r["r_knee"] for r in recs], float)
        ru = np.array([r["r_up"] for r in recs], float)
        ratio_rows.append(dict(
            场次=sk, 视频=pnp[sk]["video"],
            膝比_帧=int(np.isfinite(rk).sum()),
            膝比_中位=round(C.med(rk), 3) if np.isfinite(rk).any() else "",
            膝比_IQR=round(C.pct(rk, 75) - C.pct(rk, 25), 3) if np.isfinite(rk).any() else "",
            上身比_帧=int(np.isfinite(ru).sum()),
            上身比_中位=round(C.med(ru), 3) if np.isfinite(ru).any() else "",
            上身比_IQR=round(C.pct(ru, 75) - C.pct(ru, 25), 3) if np.isfinite(ru).any() else ""))
    grk = C.med([r["r_knee"] for recs in per.values() for r in recs])
    gru = C.med([r["r_up"] for recs in per.values() for r in recs])
    ratio_rows.append(dict(场次="全体中位", 视频="",
                           膝比_帧=sum(int(np.isfinite([r["r_knee"] for r in recs]).sum())
                                     for recs in per.values()),
                           膝比_中位=round(grk, 3), 膝比_IQR="",
                           上身比_帧=sum(int(np.isfinite([r["r_up"] for r in recs]).sum())
                                      for recs in per.values()),
                           上身比_中位=round(gru, 3), 上身比_IQR=""))
    _write(os.path.join(OUT, "比例实测.csv"), ratio_rows,
           ["场次", "视频", "膝比_帧", "膝比_中位", "膝比_IQR", "上身比_帧", "上身比_中位", "上身比_IQR"])

    # ---- 二、验证：只在「脚真看得见」的帧上，假装看不见
    ver_rows, frame_rows = [], []
    all_kt, all_kd, all_ku, all_kdm, all_kum = [], [], [], [], []
    meas = {}
    for sk, recs in per.items():
        p = pnp[sk]
        rk = np.array([r["r_knee"] for r in recs], float)
        ru = np.array([r["r_up"] for r in recs], float)
        rk_s = C.med(rk) if np.isfinite(rk).sum() >= 10 else grk
        ru_s = C.med(ru) if np.isfinite(ru).sum() >= 10 else gru
        kk_m, ku_m = predict(p, rk_s, ru_s)
        meas[sk] = dict(rk=rk_s, ru=ru_s)

        kt = np.array([r["k_true"] for r in recs], float)
        kd = np.array([r["k_knee"] for r in recs], float)
        ku = np.array([r["k_up"] for r in recs], float)
        idx = np.array([r["i"] for r in recs], int)
        kdm = kk_m[idx] if len(idx) else np.zeros(0)
        kum = ku_m[idx] if len(idx) else np.zeros(0)
        for name, a in (("膝档 1.0", kd), ("上身档 1.55", ku),
                        ("膝档 实测比例", kdm), ("上身档 实测比例", kum)):
            ver_rows.append(dict(场次=sk, 档=name, **_ver(kt, a)))
        all_kt.append(kt); all_kd.append(kd); all_ku.append(ku)
        all_kdm.append(kdm); all_kum.append(kum)
        for j, r in enumerate(recs):
            if not np.isfinite(r["k_true"]):
                continue
            frame_rows.append({
                "场次": sk, "视频": r["vid"], "帧": r["i"], "脚": r["side"] or "",
                "±2帧位移_px": "" if not np.isfinite(r["dmax"]) else round(r["dmax"], 2),
                "k_真脚": round(r["k_true"], 4),
                "k_膝档_1.0": "" if not np.isfinite(r["k_knee"]) else round(r["k_knee"], 4),
                "k_上身档_1.55": "" if not np.isfinite(r["k_up"]) else round(r["k_up"], 4),
                "k_膝档_实测": "" if not np.isfinite(kdm[j]) else round(kdm[j], 4),
                "k_上身档_实测": "" if not np.isfinite(kum[j]) else round(kum[j], 4),
                "差_膝_1.0_%": "" if not np.isfinite(r["k_knee"]) else
                round(100 * (r["k_knee"] - r["k_true"]) / r["k_true"], 1),
                "差_上身_1.55_%": "" if not np.isfinite(r["k_up"]) else
                round(100 * (r["k_up"] - r["k_true"]) / r["k_true"], 1),
                "差_膝_实测_%": "" if not np.isfinite(kdm[j]) else
                round(100 * (kdm[j] - r["k_true"]) / r["k_true"], 1),
                "差_上身_实测_%": "" if not np.isfinite(kum[j]) else
                round(100 * (kum[j] - r["k_true"]) / r["k_true"], 1),
            })
    _write(os.path.join(OUT, "延长线逐帧.csv"), frame_rows)
    for name, a in (("膝档 1.0", all_kd), ("上身档 1.55", all_ku),
                    ("膝档 实测比例", all_kdm), ("上身档 实测比例", all_kum)):
        ver_rows.append(dict(场次="全体", 档=name, **_ver(np.concatenate(all_kt), np.concatenate(a))))
    _write(os.path.join(OUT, "延长线验证.csv"), ver_rows,
           ["场次", "档", "n", "中位差", "中位绝对差", "P90绝对差", "最大绝对差"])

    # ---- 三、场次级：延长线给出的 k（不要求脚可见，全帧中位）
    kk = {}
    for sk, recs in per.items():
        a = np.array([r["k_knee"] for r in recs], float)
        b = np.array([r["k_up"] for r in recs], float)
        kk[sk] = dict(knee_n=int(np.isfinite(a).sum()),
                      knee_med=C.med(a) if np.isfinite(a).any() else None,
                      knee_iqr=(C.pct(a, 75) - C.pct(a, 25)) if np.isfinite(a).any() else None,
                      up_n=int(np.isfinite(b).sum()),
                      up_med=C.med(b) if np.isfinite(b).any() else None,
                      up_iqr=(C.pct(b, 75) - C.pct(b, 25)) if np.isfinite(b).any() else None,
                      rknee=meas[sk]["rk"], rup=meas[sk]["ru"])
    print("\n=== 第 2 步 延长线验证（只在露脚帧上比）===")
    print("%-28s %-16s %5s %8s %8s %8s %8s" %
          ("场次", "档", "n", "中位差%", "中位|差|%", "P90|差|%", "最大|差|%"))
    for r in ver_rows:
        print("%-28s %-16s %5s %8s %8s %8s %8s" % (
            r["场次"], r["档"], r["n"], r["中位差"], r["中位绝对差"], r["P90绝对差"], r["最大绝对差"]))
    print("\n实测比例（2D）：膝到踝÷髋到膝 全体中位 %.3f；髋到踝÷脖子到髋 全体中位 %.3f" % (grk, gru))
    for sk in per:
        print("  %-28s 膝比 %.3f  上身比 %.3f" % (sk, meas[sk]["rk"], meas[sk]["ru"]))
    return ver_rows, kk, ratio_rows, grk, gru


# ------------------------------------------------------------------ 第 3 步
def step3(per, pnp, s1_rows, kk):
    s1 = {r["场次"]: r for r in s1_rows}
    rows, shots = [], []
    for sk, p in pnp.items():
        recs = per[sk]
        cl = C.load_clip(p["video"])
        J = cl["J"][cl["okf"]]

        # 双脚都看得见的那批帧（任务-012 的口径）：只用它、且 IQR/中位 ≤10% 才采信
        rb = [r for r in recs if r["both"] and np.isfinite(r["k_true"])]
        kb = C.med([r["k_true"] for r in rb]) if rb else None
        ib = (C.pct([r["k_true"] for r in rb], 75) - C.pct([r["k_true"] for r in rb], 25)) if len(rb) >= 2 else None

        if s1[sk]["帧_3px"] >= 10:
            k, src, nk, iqr = float(s1[sk]["k_3px"]), "真脚", int(s1[sk]["帧_3px"]), float(s1[sk]["IQR_3px"])
        elif len(rb) >= 10 and ib is not None and ib / kb <= 0.10:
            k, src, nk, iqr = kb, "真脚*", len(rb), ib
        elif kk[sk]["knee_n"] >= 10:
            k, src, nk, iqr = kk[sk]["knee_med"], "靠膝推", kk[sk]["knee_n"], kk[sk]["knee_iqr"]
        elif kk[sk]["up_n"] >= 10:
            k, src, nk, iqr = kk[sk]["up_med"], "只靠上身推", kk[sk]["up_n"], kk[sk]["up_iqr"]
        else:
            k = None

        hh = np.linalg.norm(J[:, C.B_NOSE] - 0.5 * (J[:, C.BODY["L"]["heel"]] + J[:, C.BODY["R"]["heel"]]), axis=1)
        ha = np.linalg.norm(J[:, C.B_NOSE] - 0.5 * (J[:, C.BODY["L"]["ank"]] + J[:, C.BODY["R"]["ank"]]), axis=1)
        hp = np.linalg.norm(J[:, C.B_NOSE] - J[:, C.B_MIDHIP], axis=1)
        # 骨骼链（鼻→颈→髋中→膝中→踝中→跟中，逐段相加）：站着时≈直线，屈膝前倾时明显更长
        knm = 0.5 * (J[:, C.BODY["L"]["knee"]] + J[:, C.BODY["R"]["knee"]])
        anm = 0.5 * (J[:, C.BODY["L"]["ank"]] + J[:, C.BODY["R"]["ank"]])
        hem = 0.5 * (J[:, C.BODY["L"]["heel"]] + J[:, C.BODY["R"]["heel"]])
        chain = (np.linalg.norm(J[:, C.B_NOSE] - J[:, C.B_NECK], axis=1)
                 + np.linalg.norm(J[:, C.B_NECK] - J[:, C.B_MIDHIP], axis=1)
                 + np.linalg.norm(J[:, C.B_MIDHIP] - knm, axis=1)
                 + np.linalg.norm(knm - anm, axis=1) + np.linalg.norm(anm - hem, axis=1))

        extra = ""
        if sk.startswith("matches__008"):
            ra = [r for r in recs if np.isfinite(r["k_true"])]
            extra = ("并排：第1步 双脚都可见 %d 帧 k=%.3f（IQR %.3f）→ 身高 %.2f m；"
                     "只算更低的那只脚 %d 帧 k=%.3f；第2步 %s k=%s") % (
                len(rb), kb if kb else float("nan"), ib if ib else float("nan"),
                C.med(hh) * kb * 1.07 if kb else float("nan"),
                len(ra), C.med([r["k_true"] for r in ra]) if ra else float("nan"),
                src, ("%.3f" % k) if k else "—")
        if k is None:
            rows.append(dict(场次=sk, 视频=p["video"], k="", k来源="没有", 帧数=0, IQR="",
                             IQR比="", 身高_m="", 身高_鼻踝_m="", 身高_鼻髋_m="", 粗核="没算", 备注=extra))
            continue
        hheel, hank, hhip = C.med(hh) * k * 1.07, C.med(ha) * k * 1.16, C.med(hp) * k * 1.9
        hchain = C.med(chain) * k * 1.07

        def verdict_of(v):
            lo, hi = H_RANGE
            if lo <= v <= hi:
                return "合理"
            ref = lo if v < lo else hi
            return "可疑" if abs(v - ref) / ref <= TOL else "不可信"

        verdict = verdict_of(hheel)
        rows.append(dict(场次=sk, 视频=p["video"], k=round(k, 3), k来源=src, 帧数=nk,
                         IQR=round(iqr, 4) if iqr is not None else "",
                         IQR比=round(iqr / k, 3) if iqr is not None and k else "",
                         双脚帧=len(rb), k_双脚=round(kb, 3) if kb else "",
                         IQR_双脚=round(ib, 3) if ib is not None else "",
                         身高_m=round(hheel, 2), 身高_骨链_m=round(hchain, 2),
                         身高_鼻踝_m=round(hank, 2), 身高_鼻髋_m=round(hhip, 2),
                         链比直=round(C.med(chain) / C.med(hh), 2),
                         粗核=verdict, 粗核_骨链=verdict_of(hchain), 备注=extra))
        if verdict == "不可信":
            shots.append(sk)
    _write(os.path.join(OUT, "尺度总表.csv"), rows,
           ["场次", "视频", "k", "k来源", "帧数", "IQR", "IQR比", "双脚帧", "k_双脚", "IQR_双脚",
            "身高_m", "身高_骨链_m", "身高_鼻踝_m", "身高_鼻髋_m", "链比直", "粗核", "粗核_骨链", "备注"])
    print("\n=== 第 3 步 身高粗核（1.55–1.80 m，看不出性别）===")
    print("%-28s %6s %-12s %5s %7s %8s %7s %7s %s" %
          ("场次", "k", "来源", "帧", "身高m", "骨链m", "链/直", "鼻踝m", "粗核/骨链"))
    for r in rows:
        print("%-28s %6s %-12s %5s %7s %8s %7s %7s %s/%s %s" % (
            r["场次"], r["k"], r["k来源"], r["帧数"], r["身高_m"], r["身高_骨链_m"], r["链比直"],
            r["身高_鼻踝_m"], r["粗核"], r["粗核_骨链"], r["备注"]))
    return rows, shots


# ------------------------------------------------------------------ 可疑截图
def draw_shots(pnp, table_rows, sk_list):
    import cv2
    os.makedirs(os.path.join(OUT, "可疑"), exist_ok=True)
    for sk in sk_list:
        p = pnp[sk]
        vid = p["video"]
        cl = C.load_clip(vid)
        H = p["size"][1]
        row = [r for r in table_rows if r["场次"] == sk][0]
        cap = cv2.VideoCapture(os.path.join(C.CLIPS, "%d.mp4" % vid))
        step = max(1, cl["n"] // 3)
        idxs = [min(cl["n"] - 1, k * step) for k in range(3)]
        for j, i in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            got, img = cap.read()
            if not got:
                continue
            kp = cl["kpts"][i]
            for s in ("L", "R"):
                for key, col in (("hip", (255, 200, 0)), ("knee", (0, 200, 255)),
                                 ("ank", (0, 0, 255)), ("heel", (255, 0, 255)), ("toe", (0, 255, 0))):
                    x, y = kp[C.HALPE[s][key]]
                    if np.isfinite(x) and np.isfinite(y):
                        cv2.circle(img, (int(x), int(y)), 5, col, -1)
            cv2.putText(img, "%s  video#%d  frame %d" % (sk, vid, i),
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            src_en = {"真脚": "foot", "靠膝推": "knee-ext", "只靠上身推": "torso-ext"}.get(
                row["k来源"], row["k来源"])
            ok_en = {"不可信": "NOT-CREDIBLE", "可疑": "SUSPECT", "合理": "OK"}.get(row["粗核"], row["粗核"])
            cv2.putText(img, "k=%.3f (%s)  height=%.2f m -> %s" % (
                float(row["k"]), src_en, float(row["身高_m"]), ok_en),
                (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(img, "hip=cyan knee=yellow ankle=red heel=magenta toe=green",
                        (12, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            out = os.path.join(OUT, "可疑", "%s_%02d_f%03d.jpg" % (sk.replace("__", "_")[:24], j + 1, i))
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if ok:
                buf.tofile(out)      # cv2.imwrite 存不了中文路径，用 imencode + tofile
        cap.release()
    print("→ 可疑\\ 截图：%d 个场次 × 3 帧" % len(sk_list))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-shot", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    pnp = C.load_pnp2()
    print("场次 %d 个，逐帧采数……" % len(pnp))
    per = collect(pnp)
    s1_rows, _ = step1(per, pnp)
    ver_rows, kk, ratio_rows, grk, gru = step2(per, pnp)
    t_rows, shots = step3(per, pnp, s1_rows, kk)
    json.dump(dict(feet=s1_rows, verify=ver_rows, chosen=t_rows, ratios=ratio_rows,
                   global_ratio=dict(knee=grk, up=gru), per_session_k=kk),
              open(os.path.join(OUT, "sc18_scale.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("→", os.path.join(OUT, "sc18_scale.json"))
    if not a.no_shot and shots:
        draw_shots(pnp, t_rows, shots)


if __name__ == "__main__":
    main()
