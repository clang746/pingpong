# -*- coding: utf-8 -*-
"""任务-050 续单 · 处理 B：只看前后时刻（用现成视频轨迹 + 独立对应点补偿相机运动）。

做法（任务单第 2 条）：
  · 取同视频 t 与 t−k（默认 k=15，约半秒）的球台四角，两者都来自 `tracks_all.json`
    （第十八轮的视频级跟踪，逐帧四角，58 段）；
  · 用**独立对应点**（ORB 背景特征，不是台子本身）估 t−k→t 的单应 H，把 t−k 的四角映射过来；
  · 量映射后的对应角点平均位移 ÷ 主台预测长边 L，记 `shift_pct`；
  · 换镜头（视频不同）、缺检测、补偿缺依据（匹配点太少/内点率低）分别记原因，不硬算。

输出每帧的 shift_pct，供 tbl50_alarm_sweep.py 与误差做相关性/阈值分析。

用法：
  /gemini/code/envs/zs10/bin/python tbl50_neighbor.py [--k 15]
"""
import argparse
import json
import os

import cv2
import numpy as np

A = "/gemini/data-1/tbl50_human_all"
T = "/gemini/data-1/tbl50_human/tracks_all.json"
VID = "/gemini/data-1/videos"
OUT = os.path.join(A, "neighbor_shift.json")


def gray_at(cap, fno, width=960):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fno))
    ok, im = cap.read()
    if not ok:
        return None
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if g.shape[1] != width:
        g = cv2.resize(g, (width, int(round(g.shape[0] * width / g.shape[1]))))
    return g


def homography(g0, g1):
    """用背景特征估 g0→g1 的单应；返回 (H, 内点率, 匹配数)。"""
    orb = cv2.ORB_create(1500)
    k0, d0 = orb.detectAndCompute(g0, None)
    k1, d1 = orb.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 30 or len(k1) < 30:
        return None, 0.0, 0
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(ms) < 15:
        return None, 0.0, len(ms)
    ms = sorted(ms, key=lambda m: m.distance)[:500]
    p0 = np.float32([k0[m.queryIdx].pt for m in ms]).reshape(-1, 1, 2)
    p1 = np.float32([k1[m.trainIdx].pt for m in ms]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    if H is None:
        return None, 0.0, len(ms)
    return H, float(mask.sum()) / len(ms), len(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    labels = {r["frame_id"]: r for r in json.load(open(os.path.join(A, "labels_ext.json"), encoding="utf-8"))}
    exam = [r["frame_id"] for r in json.load(open("/gemini/data-1/tbl50_cv/eval_curve2_40.json", encoding="utf-8"))]
    tracks = json.load(open(T, encoding="utf-8"))

    out = {}
    for fid in sorted(exam):
        r = labels.get(fid)
        if r is None:
            continue
        vid = str(r.get("video_id"))
        n = int(r.get("frame_no", 0) or 0)
        tv = tracks.get(vid)
        if not tv or not tv.get("ok"):
            out[fid] = dict(ok=False, why="该视频没有视频级轨迹")
            continue
        fr = tv["frames"]
        q_prev = fr.get(str(n - a.k)) or fr.get(str(n - a.k - 1)) or fr.get(str(n - a.k + 1))
        q_cur = fr.get(str(n))
        if q_prev is None or q_cur is None:
            out[fid] = dict(ok=False, why="轨迹里缺这一帧或前一帧")
            continue
        cap = cv2.VideoCapture(os.path.join(VID, "v%s.mp4" % vid))
        g0 = gray_at(cap, n - a.k)
        g1 = gray_at(cap, n)
        cap.release()
        if g0 is None or g1 is None:
            out[fid] = dict(ok=False, why="读不到视频帧")
            continue
        H, inl, nm = homography(g0, g1)
        if H is None or inl < 0.5:
            out[fid] = dict(ok=False, why="相机运动补偿缺依据（内点率 %.2f/%d 匹配）" % (inl, nm))
            continue
        qp = np.asarray(q_prev, float).reshape(4, 2)
        qc = np.asarray(q_cur, float).reshape(4, 2)
        # 用同一个单应把前一帧四角映射到当前帧（独立对应点，不看台子）
        pr = cv2.perspectiveTransform(qp.reshape(-1, 1, 2), H).reshape(-1, 2)
        side = max(float(np.linalg.norm(qc[i] - qc[(i + 1) % 4])) for i in range(4))
        d = float(np.mean(np.linalg.norm(pr - qc, axis=1)))
        out[fid] = dict(ok=True, k=a.k, shift_pct=round(100.0 * d / max(side, 1e-6), 2),
                        side_px=round(side, 1), inlier=round(inl, 2), matches=nm)

    ok = [v for v in out.values() if v.get("ok")]
    print("算了 %d/%d 帧；失败原因：%s" % (
        len(ok), len(out),
        {k: sum(1 for v in out.values() if v.get("why") == k)
         for k in set(v.get("why") for v in out.values() if v.get("why"))}))
    if ok:
        s = np.array([v["shift_pct"] for v in ok])
        print("时序位移 shift_pct：p10 %.1f 中位 %.1f p90 %.1f max %.1f"
              % (np.percentile(s, 10), np.median(s), np.percentile(s, 90), s.max()))
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("NEIGHBOR_OK -> %s" % a.out)


if __name__ == "__main__":
    main()
