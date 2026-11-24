#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-044 实验 1：在真实帧上跑「已知粗四角 → 精配准」，看它把四角挪多少、稳不稳。

这一步不看"自动检测"，只看**精配准本身**是否可信：
如果它把人标四角挪了 2-5 px，而挪完之后四条边都落在白带上（残差 < 1 px、
重投影自洽），那就是人标有系统偏差、算法在纠正；如果它乱跑，说明目标特征选错了。

    python analysis/tbl44_exp1.py --session ball_trajectory__back
    python analysis/tbl44_exp1.py --all --out diag/exp1

产物：每场一行数字 + 一张叠加图（红=人标，绿=精配准）。
"""
import argparse
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G   # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
DB = DATA_ROOT + "/platform/pingpong.db"


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def run_one(gray, q_hint, f=None, verbose=False, use="ridge"):
    """粗四角 → (精配准四角, 诊断)。"""
    H, W = gray.shape[:2]
    f0 = f or G.focal_from_quad(q_hint, W, H)
    if f0 is None:
        # 退化视角：用典型手机值兜底（这在后面要由多帧联合标定替换）
        f0 = 0.85 * max(W, H)
        fsrc = "fallback"
    else:
        fsrc = "rect"
    cands = G.pose_candidates(q_hint, f0, W, H, G.L_TABLE, G.W_TABLE, top_n=3)
    if not cands:
        return None, dict(ok=False, reason="PnP 无解", f=f0)
    F = G.EdgeField(gray)
    best = None
    for c in cands:
        pose, info = G.refine_pose_ms(gray, f0, c, W, H, field=F, use=use)
        q = G.quad_from_pose(pose, f0, W, H)
        # 打分：白线亮度证据 + 精修残差 + 内部均匀性
        ws = G.white_score(gray, q, search=3.0)
        area = abs(cv2.contourArea(q.astype(np.float32))) / (W * H)
        score = ws * 2.0 + (1.0 if info["ok"] else 0.0) - min(info["res_med"], 5) / 5.0
        if area < 0.01 or area > 0.95:
            score -= 2.0
        if best is None or score > best["score"]:
            best = dict(score=score, pose=pose, q=q, info=info, ws=ws, area=area, cand=c)
    best.update(f=f0, fsrc=fsrc)
    if verbose:
        print("   f=%.0f(%s) 白线=%.2f 残差=%.2f ok=%.2f 面积=%.3f 分=%.2f"
              % (f0, fsrc, best["ws"], best["info"]["res_med"], best["info"]["ok_ratio"],
                 best["area"], best["score"]))
    return best["q"], best


def pnp_selfcheck(q, W, H, f=None):
    """四角 → PnP 自洽性（重投影残差）。"""
    f0 = f or G.focal_from_quad(q, W, H)
    if f0 is None:
        return None
    c = G.pose_candidates(q, f0, W, H, G.L_TABLE, G.W_TABLE, top_n=1)
    if not c:
        return None
    return dict(f=f0, rms=c[0]["rms"], C=c[0]["C"].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="diag/exp1")
    ap.add_argument("--groups", default="train,val")
    a = ap.parse_args()

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    groups = set(a.groups.split(","))
    todo = [k for k, v in idx.items()
            if v.get("corners") and (a.session == k or
                                     (a.all and (v.get("group") in groups or a.session)))]
    if a.session:
        todo = [a.session]
    os.makedirs(os.path.join(OUT, a.out), exist_ok=True)

    rows = []
    for sk in sorted(todo):
        v = idx[sk]
        bg = v.get("bg")
        if not bg:
            print("%-30s 无背景帧，跳过" % sk)
            continue
        img, gray = read_gray(bg)
        if gray is None:
            continue
        H, W = gray.shape[:2]
        qh = np.asarray(v["corners"], float)
        if (W, H) != (v["W"], v["H"]):
            qh = qh * np.array([W / v["W"], H / v["H"]])
        q_ref, info = run_one(gray, qh)
        if q_ref is None:
            print("%-30s 失败: %s" % (sk, info.get("reason")))
            continue
        em, ex, ds = G.corner_err_px(qh, q_ref)
        pc_h = pnp_selfcheck(qh, W, H)
        pc_r = pnp_selfcheck(q_ref, W, H)
        L = v["quad"]["len"]
        rel = em / max(W, H) * 1920 / L * 100      # 位移占台长百分比
        rows.append(dict(sk=sk, group=v["group"], kind=v["kind"], W=W, H=H, L=L,
                         dx_mean=em, dx_max=ex, rel_pct=rel,
                         res=info["info"]["res_med"], ok=info["info"]["ok_ratio"],
                         ws=info["ws"], f=info["f"], fsrc=info["fsrc"],
                         rms_h=pc_h["rms"] if pc_h else None,
                         rms_r=pc_r["rms"] if pc_r else None))
        print("%-30s %-5s 台长%4.0fpx 人标→精修 均%5.2f 最大%5.2f px (%5.2f%%台长) "
              "边缘残差%4.2f 覆盖%.2f 白线%.2f PnP残差 %s→%s"
              % (sk, v["group"], L, em, ex, rel, info["info"]["res_med"],
                 info["info"]["ok_ratio"], info["ws"],
                 "%.2f" % pc_h["rms"] if pc_h else "-",
                 "%.2f" % pc_r["rms"] if pc_r else "-"))

        # 叠加图
        vis = img.copy()
        cv2.polylines(vis, [qh.astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.polylines(vis, [q_ref.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        for p in qh:
            cv2.circle(vis, tuple(np.int32(p)), 3, (0, 0, 255), -1, cv2.LINE_AA)
        for p in q_ref:
            cv2.circle(vis, tuple(np.int32(p)), 3, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(vis, "%s  d=%.2fpx  res=%.2f  ws=%.2f" % (sk, em, info["info"]["res_med"], info["ws"]),
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUT, a.out, "%s.jpg" % sk.replace("/", "_")), vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

    if rows:
        import statistics as st
        print("\n汇总：%d 场　位移中位 %.2f px　边缘残差中位 %.2f px　覆盖中位 %.2f"
              % (len(rows), st.median([r["dx_mean"] for r in rows]),
                 st.median([r["res"] for r in rows]), st.median([r["ok"] for r in rows])))
        json.dump(rows, open(os.path.join(OUT, a.out, "summary.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
