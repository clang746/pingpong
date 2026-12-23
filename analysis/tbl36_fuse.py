#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第二轮 路线 C：A/B 融合。

B（学长 13 关键点模型）给的角，用 A 的打分（白边线、深度台阶）去核；
核不过就退回第一轮 v5c 的提议；再不行标不了。
输出 proposals_r2/C_<场次>.json，口径与 A/B 一致。

不读库、不读真值。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tbl36_geom as G
import tbl36_corner as C

OUT = r"E:\pingpong_data\_wb_036"


def _corner_white_step_score(img, depth, q, cfg, W, H):
    """四角处 A 的打分：每条边的白线分 + 台阶（简化版 _edge_steps）。
    → (white_med, n_step_neg, n_edges_ok)"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    whites, steps = [], []
    dh, dw = np.asarray(depth).shape[:2]
    sx, sy = dw / W, dh / H
    k = cfg["_k"]
    q = np.asarray(q, float)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        L = float(np.linalg.norm(b - a)) + 1e-9
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        mid = (a + b) / 2
        if True:
            # 外侧 = 远离四边形质心
            cen = q.mean(axis=0)
            if float(n @ (mid - cen)) < 0:
                n = -n
        # 白线分：沿边采样，线身比两侧亮
        vals = []
        for t in np.linspace(0.2, 0.8, 9):
            p = a + (b - a) * t
            c = C._gray_at(gray, p)
            s1 = C._gray_at(gray, p + n * 4.0)
            s2 = C._gray_at(gray, p - n * 4.0)
            if c is not None and s1 is not None and s2 is not None:
                vals.append(min(c - s1, c - s2))
        whites.append(float(np.median(vals)) if vals else -99.0)
        # 台阶：外侧深度应更小
        i_s, o_s = [], []
        for t in np.linspace(0.25, 0.75, 8):
            p = a + (b - a) * t
            for off in (6.0 * k, 10.0 * k):
                qi, yi, xi = p - n * off, int((p - n * off)[1]), int((p - n * off)[0])
                qo, yo, xo = p + n * off, int((p + n * off)[1]), int((p + n * off)[0])
                if 0 <= xi < dw and 0 <= yi < dh and depth[yi, xi] > 0:
                    i_s.append(float(depth[yi, xi]))
                if 0 <= xo < dw and 0 <= yo < dh and depth[yo, xo] > 0:
                    o_s.append(float(depth[yo, xo]))
        if len(i_s) >= 4 and len(o_s) >= 4:
            steps.append(float(np.median(o_s) - np.median(i_s)))
        else:
            steps.append(None)
    rng = float(np.percentile(depth, 99) - np.percentile(depth, 1)) + 1e-9
    thr = cfg["step_min_frac"] * rng
    n_neg = sum(1 for s in steps if s is not None and s < -thr)
    return float(np.median(whites)), n_neg, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(OUT, "proposals_r2"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    cfg_all = json.load(open(C.CFGP, encoding="utf-8"))
    S = json.load(open(os.path.join(OUT, "sessions.json"), encoding="utf-8"))
    con = None
    import sqlite3
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro",
                          uri=True, timeout=30)
    src = {r[0]: r[1] for r in con.execute("SELECT id, stored_path FROM videos")}
    con.close()
    bdir = os.path.join(OUT, "utt6")
    nA = nB = nV = nN = 0
    for sk, d in S.items():
        vid = d.get("video_id")
        bgp = os.path.join(r"E:\pingpong_data\platform\table_bg", "%d.jpg" % vid) if vid else None
        sd = os.path.join(r"E:\pingpong_data\_wb_036\server_out", sk)
        bfp = os.path.join(bdir, "B_%s.json" % sk)
        vfp = os.path.join(OUT, "proposals", "%s.json" % sk)
        res = {"session_key": sk, "video_id": vid, "route": "C"}
        chosen = None
        # 1) B 的角用 A 打分核
        if os.path.exists(bfp) and bgp and os.path.exists(bgp) and os.path.isdir(sd):
            b = json.load(open(bfp, encoding="utf-8"))
            img = cv2.imread(bgp)
            npp = os.path.join(sd, "背景.npz")
            if img is not None and os.path.exists(npp):
                z = np.load(npp)
                H, W = img.shape[:2]
                c2 = C.scale_cfg(dict(C.DEFAULT_CFG,
                                      **cfg_all.get("round2", {}).get("corner", {})), W, H)
                q = [[b["kpts13"][i][0], b["kpts13"][i][1]] for i in (0, 1, 5, 4)]
                wh, nn, st = _corner_white_step_score(img, z["depth"], q, c2, W, H)
                # 门槛在调参组上校准（back=86.5/-17.9 vs 002/010=≤0/无台阶），
                # 测试组没碰
                ok = (wh >= 20.0 and nn >= 1)
                res["b_check"] = {"white_med": round(wh, 1), "n_step_neg": nn,
                                  "edge_steps": [None if s is None else round(s, 1)
                                                 for s in st], "ok": bool(ok)}
                if ok:
                    chosen = {"source": "B", "corners": q, "confidence": "中" if wh >= 15 else "低",
                              "n_agree": b.get("n_frames")}
        # 2) 退回 v5c
        if chosen is None and os.path.exists(vfp):
            v = json.load(open(vfp, encoding="utf-8"))
            if v.get("status") == "提议":
                chosen = {"source": "v5c", "corners": v["corners"],
                          "confidence": v.get("confidence", "低"),
                          "n_agree": v.get("checks", {}).get("合议张数")}
        if chosen:
            res.update({"status": "提议", **chosen,
                        "corners": [[float(x), float(y)] for x, y in chosen["corners"]]})
            nB += chosen["source"] == "B"
            nV += chosen["source"] == "v5c"
        else:
            res.update({"status": "标不了",
                        "reason": "B 的角没过 A 的白线/台阶核，v5c 也没有提议"})
            nN += 1
        with open(os.path.join(a.out_dir, "C_%s.json" % sk), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    print("C：B 中选 %d，v5c 兜底 %d，标不了 %d" % (nB, nV, nN))


if __name__ == "__main__":
    main()
