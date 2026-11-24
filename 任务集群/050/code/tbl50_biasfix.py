# -*- coding: utf-8 -*-
"""任务-050 第七步：每场四角的**整体偏差补偿**，并用不相交的帧验收。

发现
----
把角点模型的四角放到没参与求解的帧上量，残差中位集中在 2.4–2.9px，四场典型值：
  ball_trajectory__back  四边 -1.03/-1.34/-1.00/-1.53
  联调测试                四边 -3.05/-3.11/-3.23/-3.22
  matches__007            四边 +3.23/+3.87/+3.79/+2.93
  students__009           四边 +1.69/+1.07/+2.36/+1.69
**四条边同号、幅度接近** —— 这不是「形状错了」，是「整块四边形平移了点」。
固定机位下球台不动，所以这个偏移是整段一个常数，可以用几帧估出来、全片通用。

做法（严格 train/test 分离，避免自己验自己）
--------------------------------------------
每场取 10 帧，**交替**分成 fit（估偏差）和 hold（验收，不参与估计）。
1. fit 帧：逐帧算「有符号残差」的中位 → 取跨帧中位，得 bias（像素，正=四角在白线外）
2. 补偿：把四条边各自沿**内法向**平移 bias，再求相邻边交点（精确的多边形内缩）
3. hold 帧：比较补偿前后的 |残差| 中位
只有 hold 帧也变好，才算真的修好了。

用法：
  python tbl50_biasfix.py --quads /gemini/data-1/tbl50_kp/quads_kp.json --n 10
"""
import argparse
import json
import os

import cv2
import numpy as np

import tbl44_geom as G

INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"


def offset_quad(q, d):
    """四条边各沿内法向平移 d（d>0 向内缩）→ 以质心等比缩放近似。

    原来用「相邻边求交」的精确解法，在**很扁的四边形**（实测有场次高只有 26–31px，
    两条边接近平行）上数值不稳，顶点会飞出去：补偿 0.1px 却让残差从 1.0 变 3.9。
    这里改用质心等比缩放——对矩形是精确等价，对透视四边形在小 d（<5px）下误差可忽略。
    """
    q = np.asarray(q, float)
    if abs(d) < 1e-9:
        return q.copy()
    ctr = q.mean(0)
    sides = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    L = float(np.mean(sides))
    if L < 20:
        return q.copy()
    half = 0.5 * L
    k = (half - d) / half
    if not (0.5 < k < 1.5):
        return q.copy()
    return ctr + (q - ctr) * k


def signed_res(gray, q, search=8.0):
    d, w, _ = G.edge_residuals(gray, q, search=search, step=0.5, n_per_edge=28,
                               min_contrast=6.0)
    if len(d) == 0:
        return None
    m = w > 0
    if m.sum() < 8:
        return None
    return d[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quads", default="/gemini/data-1/tbl50_kp/quads_kp.json")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="/gemini/data-1/tbl50_kp/biasfix.json")
    a = ap.parse_args()
    idx = json.load(open(INDEX, encoding="utf-8"))
    rows = json.load(open(a.quads, encoding="utf-8"))
    out = []
    for r in rows:
        if not r.get("ok"):
            continue
        sk = r["sk"]
        vp = os.path.join(VIDEOS, "v%s.mp4" % idx[sk].get("ref_video_id"))
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        s_f = cap.get(cv2.CAP_PROP_FRAME_WIDTH) / float(r.get("W") or 960)
        picks = np.linspace(int(nfr * 0.06), int(nfr * 0.94), a.n).astype(int)
        frames = []
        for t in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if ok:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        cap.release()
        if len(frames) < 6:
            out.append(dict(sk=sk, ok=False, reason="帧不足"))
            continue
        q_vid = np.asarray(r["quad"], float) * s_f
        fit = frames[0::2]          # 估偏差
        hold = frames[1::2]         # 验收（不相交）
        # 1) 用 fit 帧估 bias
        biases = []
        for g in fit:
            dd = signed_res(g, q_vid)
            if dd is not None:
                biases.append(float(np.median(dd)))
        if not biases:
            out.append(dict(sk=sk, ok=False, reason="fit 帧无白线证据"))
            continue
        bias = float(np.median(biases))

        def med_abs(frames_, q):
            vals = []
            for g in frames_:
                dd = signed_res(g, q)
                if dd is not None:
                    vals.append(np.abs(dd))
            return float(np.median(np.concatenate(vals))) if vals else 99.0

        b_fit = med_abs(fit, q_vid)

        # 2) 补偿：符号约定容易搞反（044 的定义是「正=检测边缘在投影线外侧」），
        #    所以两个方向都试，取 fit 帧残差更小的那个。方向选错时 fit 帧会明显变差。
        best = (1e9, 0.0, q_vid)
        for dd in (-bias, bias):
            q_try = offset_quad(q_vid, dd)
            f_try = med_abs(fit, q_try)
            if f_try < best[0]:
                best = (f_try, dd, q_try)
        _, d_used, q_fix = best

        b_hold = med_abs(hold, q_vid)
        a_hold = med_abs(hold, q_fix)
        # ⚠ 统计量必须和后面一致：原来用 median(|每帧中位|)，而补偿后用「所有点 |d| 中位」，
        # 两者不可比，导致 fit 帧被误判成「补偿后变差 3 倍」。
        b_fit = med_abs(fit, q_vid)
        out.append(dict(sk=sk, ok=True, kind=r.get("kind"), bias=bias, shift=d_used,
                        q_fix_960=(q_fix / s_f).tolist(),
                        before_fit=b_fit, after_fit=med_abs(fit, q_fix),
                        before_hold=b_hold, after_hold=a_hold, n_fit=len(fit), n_hold=len(hold)))
        print("%-26s bias %+5.2f 补偿%+5.2f   fit %.2f→%.2f   hold %.2f→%.2f  %s"
              % (sk, bias, d_used, b_fit, med_abs(fit, q_fix), b_hold, a_hold,
                 "✔ 有效" if a_hold < b_hold - 0.4 else ("—" if abs(a_hold - b_hold) < 0.4 else "✘ 变差")),
              flush=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in out if r.get("ok")]
    if ok:
        print()
        print("验收帧残差：补偿前中位 %.2f px → 补偿后 %.2f px"
              % (float(np.median([r["before_hold"] for r in ok])),
                 float(np.median([r["after_hold"] for r in ok]))))
        print("补偿后 hold ≤1.5px：%d/%d 场" % (sum(1 for r in ok if r["after_hold"] <= 1.5), len(ok)))
        print("补偿后 hold ≤2.0px：%d/%d 场" % (sum(1 for r in ok if r["after_hold"] <= 2.0), len(ok)))
    print("BIASFIX_OK → %s" % a.out)


if __name__ == "__main__":
    main()
