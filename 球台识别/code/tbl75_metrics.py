# -*- coding: utf-8 -*-
"""任务-061：H / T 三指标对照（跟随时滞、遮挡收缩、最长连续缺框）。

指标定义（都能从轨迹 + 图像位移算出来，不看画面）：
1. 跟随时滞：图像速度 s_img(t)=|Δ|（相位相关，独立于四角）与框速度 s_box(t)=四角平均位移。
   在窗口 ±15 帧内做归一化互相关，取峰值偏移 δ：δ>0 = 框比画面晚 δ 帧。
2. 遮挡收缩：框面积 time series；收缩率 = 低于该段中位面积 85% 的帧占比，
   以及最长连续收缩时长（秒）。人挡近角时若把框缩回可见区域，这里会显著升高。
3. 最长连续缺框：show=0 的最长连续时长（秒）与该段总缺框占比。
另给：首次可靠挂框时刻（首个 show=1 的帧与秒）。
"""
import argparse
import json

import numpy as np


def area(q):
    return abs(cv2_area(q))


def cv2_area(q):
    q = np.asarray(q, float)
    x = q[:, 0]; y = q[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def box_vel(frames, n):
    ks = sorted(int(k) for k in frames.keys())
    q = np.array([frames[str(k)] for k in ks], float)[:n]
    d = np.linalg.norm(np.diff(q, axis=1), axis=2).mean(1)      # 每帧四角平均位移
    return np.concatenate([[0.0], d])[:n]


def lag_frames(s_img, s_box, maxlag=15):
    n = min(len(s_img), len(s_box))
    if n < 30:
        return None
    a = s_img[:n] - s_img[:n].mean()
    b = s_box[:n] - s_box[:n].mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return None
    best, bl = -1e9, 0
    for d in range(-maxlag, maxlag + 1):
        if d >= 0:
            x, y = a[:n - d], b[d:]
        else:
            x, y = a[-d:], b[:n + d]
        c = float(np.dot(x, y) / (na * nb))
        if c > best:
            best, bl = c, d
    return bl, round(best, 3)


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", required=True)
    ap.add_argument("--t", required=True)
    ap.add_argument("--motion", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    H = json.load(open(a.h, encoding="utf-8"))
    T = json.load(open(a.t, encoding="utf-8"))
    MO = json.load(open(a.motion, encoding="utf-8")) if a.motion else {}
    rows = {}
    for vid in sorted(set(H) & set(T), key=int):
        h, t = H[vid], T[vid]
        n = min(int(h["n"]), int(t["n"]))
        fps = 30.0
        if vid in MO:
            fps = float(MO[vid]["fps"])
        row = dict(n=n, fps=fps)
        for tag, tr in (("H", h), ("T", t)):
            sh = np.array([int(tr.get("show", {}).get(str(k), 1)) for k in range(n)])
            fr = tr.get("frames", {})
            ah = np.array([area(fr[str(k)]) if str(k) in fr else np.nan for k in range(n)])
            med = float(np.nanmedian(ah))
            low = np.nan_to_num(ah, nan=med) < 0.85 * med
            row[tag] = dict(
                show_pct=round(100.0 * sh.mean(), 1),
                first_show=next((k for k in range(n) if sh[k]), None),
                first_show_sec=round(next((k for k in range(n) if sh[k]), 0) / fps, 2),
                gap_max_sec=round(longest_run(sh == 0) / fps, 2),
                shrink_pct=round(100.0 * low.mean(), 1),
                shrink_max_sec=round(longest_run(low) / fps, 2),
                area_cv=round(float(np.nanstd(ah) / max(abs(med), 1e-6)), 3),
            )
            if vid in MO:
                si = np.array([np.hypot(d[0], d[1]) for d in MO[vid]["d"]][:n], float)
                sb = box_vel(tr["frames"], n)
                lg = lag_frames(si, sb)
                if lg:
                    row[tag]["lag_frames"] = int(lg[0])
                    row[tag]["lag_sec"] = round(lg[0] / fps, 2)
                    row[tag]["lag_corr"] = lg[1]
        rows[vid] = row
    print("%-4s %8s %8s %8s %8s %8s %8s %8s" %
          ("vid", "H缺框s", "T缺框s", "H收缩%", "T收缩%", "H迟滞帧", "T迟滞帧", "H/T首框"))
    for vid, r in rows.items():
        print("%-4s %8.1f %8.1f %8.1f %8.1f %8s %8s  %s/%s" % (
            vid, r["H"]["gap_max_sec"], r["T"]["gap_max_sec"],
            r["H"]["shrink_pct"], r["T"]["shrink_pct"],
            r["H"].get("lag_frames", "-"), r["T"].get("lag_frames", "-"),
            r["H"]["first_show_sec"], r["T"]["first_show_sec"]))
    if a.out:
        json.dump(rows, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("写出", a.out)


if __name__ == "__main__":
    main()
