# -*- coding: utf-8 -*-
"""任务-056 第二步 · 阶段二：定门槛。

输入 tbl56_sigma.py 产出的 sigma_frames.json，输出：
  ① σ(f) × σ(c) 交叉阈值表（决定 good / ok / low 三档）
  ② 逐视频统计（同视频多帧的 f、高度、σ，用来判「动机位 vs 定不住」）
  ③ v10 两帧专项：各自的 σ + 背景特征对齐（ORB，纯算法，不看画面内容）
  ④ 超广角（f/W < 0.6）分布
  ⑤ 112 帧（两法都有）vs 55 帧（只有 050）的差异

用法（CPU，服务器）：
  /gemini/code/envs/zs10/bin/python tbl56_sigma2.py
"""
import json
import os
import sys

import cv2
import numpy as np

VID = "/gemini/data-1/videos"
SIG = "/gemini/data-1/tbl56/sigma_frames.json"
LBL = "/gemini/data-1/tbl50_human_all/labels.json"
OUT = "/gemini/data-1/tbl56/threshold.json"


def bg_shift(vid, fa, fb):
    """两帧背景是否移动：ORB 特征 + 单应，返回背景点的平均位移(px)与内点数。"""
    cap = cv2.VideoCapture(os.path.join(VID, "v%d.mp4" % vid))
    imgs = {}
    for t in (fa, fb):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, im = cap.read()
        if ok:
            imgs[t] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    cap.release()
    if len(imgs) < 2:
        return None
    g0, g1 = imgs[fa], imgs[fb]
    s = 960.0 / g0.shape[1]
    g0 = cv2.resize(g0, None, fx=s, fy=s)
    g1 = cv2.resize(g1, None, fx=s, fy=s)
    orb = cv2.ORB_create(1200)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
        return None
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(ms) < 15:
        return None
    ms = sorted(ms, key=lambda m: m.distance)[:400]
    p0 = np.float32([k0[m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
    p1 = np.float32([k1[m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if H is None:
        return None
    inl = int(mask.sum()) if mask is not None else 0
    h, w = g0.shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]]).reshape(-1, 1, 2)
    pr = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    d = np.linalg.norm(pr - c.reshape(-1, 2), axis=1)
    return dict(bg_shift_mean_px=float(d.mean()), bg_shift_max_px=float(d.max()),
                inliers=inl, matches=len(ms))


def main():
    S = json.load(open(SIG, encoding="utf-8"))
    rows = [r for r in S["rows"] if r.get("ok")]
    lbl = {r["frame_id"]: r for r in json.load(open(LBL, encoding="utf-8"))}

    print("=" * 78)
    print("① σ(f)/f × σ(c) 交叉阈值表（B=050 ident v2 的原始位姿；单位 % 和 m）")
    print("=" * 78)
    print("  %-14s %6s %6s %6s %6s %6s" % ("σ(f)/f ＼ σ(c)", "≤0.15", "≤0.2", "≤0.3", "≤0.5", "≤1.0"))
    for sf in (5, 10, 15, 20, 30):
        cells = []
        for sc in (0.15, 0.2, 0.3, 0.5, 1.0):
            n = sum(1 for r in rows if r.get("sigma_f_pct_B") is not None
                    and r["sigma_f_pct_B"] <= sf and r["sigma_c_m_B"] <= sc)
            cells.append("%6d" % n)
        print("  σ(f)/f ≤ %-3d%%  %s" % (sf, " ".join(cells)))
    print("  （总帧数 %d）" % len(rows))

    print("\n" + "=" * 78)
    print("② 逐视频统计（只列有 ≥2 帧或两法不一致的）")
    print("=" * 78)
    byv = {}
    for r in rows:
        byv.setdefault(r["video_id"], []).append(r)
    print("  %-5s %4s %6s %7s %7s %7s %7s %7s  %s"
          % ("vid", "n", "ratio", "f/W_spr", "h_spr", "sigmac", "sigf%", "agree", "判读"))
    vs = []
    for v, rs in sorted(byv.items(), key=lambda x: int(x[0])):
        fb = [r["f_B"] for r in rs if r.get("f_B")]
        hb = [r["h_B"] for r in rs if r.get("h_B")]
        if not fb:
            continue
        fr = max(fb) / max(min(fb), 1e-6) if len(fb) > 1 else 1.0
        hr = (max(hb) - min(hb)) if len(hb) > 1 else 0.0
        sf = float(np.median([r["sigma_f_pct_B"] for r in rs if r.get("sigma_f_pct_B") is not None]))
        sc = float(np.median([r["sigma_c_m_B"] for r in rs if r.get("sigma_c_m_B") is not None]))
        n_both = sum(1 for r in rs if r.get("f_A") is not None and r.get("f_B") is not None)
        n_agr = sum(1 for r in rs if r.get("f_A") is not None and r.get("f_B") is not None
                    and abs(r["f_B"] / r["f_A"] - 1) <= 0.10 and abs(r["h_B"] - r["h_A"]) <= 0.15)
        # 判读：位姿差得大，看 σ 是否也大 → 定不住；σ 小还差 → 动机位
        if len(rs) > 1 and (fr > 1.10 or hr > 0.20):
            verdict = "定不住（σ 大）" if (sf > 10 or sc > 0.3) else "疑动机位"
        elif len(rs) > 1:
            verdict = "固定机位自洽"
        else:
            verdict = "单帧"
        vs.append(dict(video_id=v, n=len(rs), f_ratio=round(fr, 3), h_spread=round(hr, 3),
                       sigma_f_med=round(sf, 2), sigma_c_med=round(sc, 3),
                       n_both=n_both, n_agree=n_agr, verdict=verdict))
        if len(rs) > 1 or n_both != len(rs):
            print("  v%-4s %4d %6.3f %7.3f %7.2f %7.3f %7.1f %5s  %s"
                  % (v, len(rs), fr, fr, hr, sc, sf, "%d/%d" % (n_agr, n_both), verdict))

    print("\n" + "=" * 78)
    print("③ v10 两帧专项（负责人点名）")
    print("=" * 78)
    v10 = [r for r in rows if r["video_id"] == "10"]
    for r in v10:
        print("  %s  f_B=%.1f  f/W=%.3f  h=%.3f m  σ(f)/f=%.2f%%  σ(c)=%.3f m  线残差 %.2f px"
              % (r["frame_id"], r["f_B"], r["f_B"] / r["W"], r["h_B"],
                 r["sigma_f_pct_B"], r["sigma_c_m_B"], r["line_med_B"]))
    if len(v10) >= 2:
        a, b = v10[0], v10[1]
        print("  两帧差：f 比 %.3f、高度差 %.3f m" % (b["f_B"] / a["f_B"], b["h_B"] - a["h_B"]))
        fa, fb = lbl[a["frame_id"]]["frame_no"], lbl[b["frame_id"]]["frame_no"]
        bs = bg_shift(10, fa, fb)
        print("  背景特征对齐（ORB）：%s" % (bs,))
        if bs:
            print("  判读：背景平均位移 %.1f px（内点 %d）" % (bs["bg_shift_mean_px"], bs["inliers"]))

    print("\n" + "=" * 78)
    print("④ 超广角 f/W < 0.6（水平视角 > 80°，可能有镜头畸变）")
    print("=" * 78)
    for key in ("B", "A"):
        ws = [(r["f_" + key] / r["W"], r["frame_id"]) for r in rows
              if r.get("f_" + key) and r.get("W")]
        n = sum(1 for x, _ in ws if x < 0.6)
        print("  [%s] f/W 中位 %.3f  p10 %.3f  min %.3f；<0.6 的 %d/%d 帧"
              % (key, np.median([x for x, _ in ws]), np.percentile([x for x, _ in ws], 10),
                 min(x for x, _ in ws), n, len(ws)))
        if n:
            wide = [x for x, _ in ws if x < 0.6]
            resid_wide = [r["line_med_B"] for r in rows
                          if r.get("f_B") and r["f_B"] / r["W"] < 0.6 and r.get("line_med_B")]
            resid_norm = [r["line_med_B"] for r in rows
                          if r.get("f_B") and r["f_B"] / r["W"] >= 0.6 and r.get("line_med_B")]
            print("     这一档线残差中位 %.2f px（其余 %.2f px）"
                  % (np.median(resid_wide), np.median(resid_norm)))

    print("\n" + "=" * 78)
    print("⑤ 112 帧（两法都有）vs 55 帧（只有 050）")
    print("=" * 78)
    for tag, sub in (("两法都有", [r for r in rows if r.get("f_A") is not None]),
                     ("只有 050", [r for r in rows if r.get("f_A") is None])):
        sf = [r["sigma_f_pct_B"] for r in sub if r.get("sigma_f_pct_B") is not None]
        sc = [r["sigma_c_m_B"] for r in sub if r.get("sigma_c_m_B") is not None]
        lm = [r["line_med_B"] for r in sub if r.get("line_med_B") is not None]
        print("  %-8s n=%3d  σ(f)/f 中位 %5.2f%% p90 %5.2f%%   σ(c) 中位 %.3f p90 %.3f m   线残差中位 %.2f px"
              % (tag, len(sub), np.median(sf), np.percentile(sf, 90),
                 np.median(sc), np.percentile(sc, 90), np.median(lm)))
        n10 = sum(1 for x, y in zip(sf, sc) if x <= 10 and y <= 0.2)
        n20 = sum(1 for x, y in zip(sf, sc) if x <= 20 and y <= 0.3)
        print("           合格(σf≤10%% 且 σc≤0.2m) %d/%d；放宽(σf≤20%% 且 σc≤0.3m) %d/%d"
              % (n10, len(sf), n20, len(sf)))

    json.dump(dict(videos=vs,
                   v10=v10,
                   thresholds={str(k): k for k in ()}),
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nTHR_OK -> %s" % OUT)


if __name__ == "__main__":
    main()
