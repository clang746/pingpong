# -*- coding: utf-8 -*-
"""任务-061：H / T 的合成扰动量化（任务单验收第 3 条）。

在真实视频的一对相邻帧上做两种已知扰动，看「观测之间的推算」该怎么响应：

A. 平移 24 像素：把 t+1 帧整幅右移 24 px。正确响应 = 框也跟着右移 24 px。
   T（平面跟踪）应该跟过去；H（线性插值）在间隔内部不响应画面，误差≈24 px。
B. 遮住一个角：把 t+1 帧某个角周围 22% 画面宽的方块涂黑（模拟人挡近角）。
   正确响应 = 其余三个角仍准、框不缩。量 T 的四角误差与面积变化。

两版都只用同一对帧、同一组网格点估计（H 不用图像，作为对照）。
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, "/gemini/code/zoo/tbl50")
import tbl73_t as T73  # noqa: E402

VID = "/gemini/data-1/videos"
D = "/gemini/data-1/tbl50_human"
W = 960.0


def area(q):
    q = np.asarray(q, float)
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], -1)) -
                           np.dot(q[:, 1], np.roll(q[:, 0], -1))))


def corr_err(q, ref, W):
    q = np.asarray(q, float); ref = np.asarray(ref, float)
    best = min(np.linalg.norm(q - np.roll(ref, s, axis=0), axis=1).mean() for s in range(4))
    return 100.0 * best / W


def estimate_G(g0, g1, pts, maxlvl=4):
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, winSize=(25, 25), maxLevel=maxlvl)
    if nxt is None or st is None or int(st.sum()) < 8:
        return None
    back, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, nxt, None, winSize=(25, 25), maxLevel=maxlvl)
    fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
    good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)
    p0 = pts.reshape(-1, 2)[good]; p1 = nxt.reshape(-1, 2)[good]
    if len(p0) < 8:
        return None
    G, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if G is None or inl is None or int(inl.sum()) < 8:
        return None
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", default=os.path.join(D, "task061", "anchors_move.json"))
    ap.add_argument("--vids", default="19,61,80")
    ap.add_argument("--out", default=os.path.join(D, "task061", "synth.json"))
    a = ap.parse_args()
    AN = json.load(open(a.anchors, encoding="utf-8"))
    M = {str(x["video_id"]): x for x in json.load(open(os.path.join(D, "vid_meta.json"), encoding="utf-8"))}
    out = {}
    for vid in [x.strip() for x in a.vids.split(",") if x.strip()]:
        if vid not in AN:
            continue
        d = AN[vid]; kk = np.asarray(d["k"], float); Q = np.asarray(d["q"], float)
        meta = M[vid]; W0, H0 = float(meta["W"]), float(meta["H"])
        H = int(round(H0 * W / W0 / 2.0)) * 2
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        # 取一个间隔里的起点锚点与下一帧
        j = len(kk) // 2
        k0, q0 = int(kk[j]), Q[j].copy()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(k0 - 1, 0))
        ok, fr0 = cap.read(); ok2, fr1 = cap.read()
        cap.release()
        if not (ok and ok2):
            continue
        s = 640.0 / W
        def gray(f):
            return cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
        g0 = gray(fr0)
        pts = T73.grid_points(q0 * s)
        rec = {}
        # 基准：不扰动时推一帧
        g1 = gray(fr1)
        G = estimate_G(g0, g1, pts)
        if G is not None:
            rec["base_px"] = round(float(np.mean(np.linalg.norm(
                T73.apply_H(G, q0 * s) / s - q0, axis=1))), 2)
        # A：t+1 整幅右移 24 px
        Mshift = np.array([[1, 0, 24], [0, 1, 0]], np.float32)
        fr1s = cv2.warpAffine(fr1, Mshift, (fr1.shape[1], fr1.shape[0]))
        Gs = estimate_G(g0, gray(fr1s), pts)
        want = q0 + np.array([24.0, 0.0])
        if Gs is not None:
            got = T73.apply_H(Gs, q0 * s) / s
            rec["A_T_err_px"] = round(float(np.linalg.norm(got - want, axis=1).mean()), 2)
            rec["A_T_err_pctW"] = round(corr_err(got, want, W), 2)
        rec["A_H_err_px"] = 24.0          # 线性插值不响应画面：偏差就是整幅平移量
        rec["A_H_err_pctW"] = round(100.0 * 24.0 / W, 2)
        # B：遮住一个角（22% 画面宽的方块）
        fr1b = fr1.copy()
        x, y = q0[0]
        cx = x * fr1.shape[1] / W
        cy = y * fr1.shape[0] / float(H)
        h = int(0.22 * fr1.shape[1])
        x0 = max(0, int(cx) - h // 2); y0 = max(0, int(cy) - h // 2)
        cv2.rectangle(fr1b, (x0, y0), (min(fr1.shape[1] - 1, x0 + h), min(fr1.shape[0] - 1, y0 + h)),
                      (35, 35, 38), -1)
        Gb = estimate_G(g0, gray(fr1b), pts)
        if Gb is not None:
            got = T73.apply_H(Gb, q0 * s) / s
            rec["B_T_err_pctW"] = round(corr_err(got, q0, W), 2)
            rec["B_T_corner0_px"] = round(float(np.linalg.norm(got[0] - q0[0])), 1)
            rec["B_T_area_ratio"] = round(area(got) / max(area(q0), 1e-6), 3)
            rec["B_T_inliers_ok"] = True
        else:
            rec["B_T_err_pctW"] = None
            rec["B_T_note"] = "遮角后跟踪失败"
        out[vid] = rec
        print("v%s A: T %.2f%% (H 2.50%%)  B: T %s%% 角0偏 %s px 面积比 %s" % (
            vid, rec.get("A_T_err_pctW", -1), rec.get("B_T_err_pctW"),
            rec.get("B_T_corner0_px"), rec.get("B_T_area_ratio")), flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("写出", a.out)


if __name__ == "__main__":
    main()
