# -*- coding: utf-8 -*-
"""任务-049 第 1b 步：量「手腕速度峰」和「真实击球帧」差几帧（公开数据 120fps）。

为什么：我们的视频没有球轨迹，只能用腕速找击球；要知道腕速峰比真实击球早/晚多少帧，
才能把击球时刻定到帧级（现在组员标的时刻是整秒，误差 5–15 帧）。

做法：
  1. 从扩充标注里按（技术 × 正反手）分层抽样，每组最多 --per 个击球（默认 12，总上限 --max 120）；
  2. 每个击球取 ±--half 帧（默认 30，120fps 下 ±0.25 s），逐帧跑 YOLOv8n-pose（COCO17）；
  3. 左/右腕各算 2D 速度（3 帧中值），取峰值大的那只腕当「击球手」；
  4. 记 lag = 腕速峰帧 − 击球帧（负=峰在击球前）。

口径写死：lag 中位、|lag|≤2 帧比例、p10/p90；按技术分开报。只统计峰值速度 > --vmin（默认 800 px/s）的样本，
否则说明这一拍根本没挥（捡球/静止）。

用法（服务器上）：
  python hum49_impact_lag.py --json /tmp/opentt_json --videos /gemini/data-1/openttgames \
      --out /gemini/code/zoo/rv49/lag.json --per 12 --max 120 --half 30
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

TECH = ["serve", "push", "block", "loop", "flick", "smash", "chop", "lob"]


def sample(json_dir, per, cap):
    picks = []
    for v in sorted(os.path.basename(p)[:-len("_labels.json")]
                    for p in glob.glob(os.path.join(json_dir, "*_labels.json"))):
        lab = json.load(open(os.path.join(json_dir, v + "_labels.json")))
        buckets = {}
        for t, s in lab.items():
            tok = s.split()[0].split("_") if s.split() else []
            if len(tok) < 3 or tok[0] not in ("left", "right"):
                continue
            tech = "_".join(tok[2:])
            if tech not in TECH:
                continue
            buckets.setdefault((tok[1], tech), []).append(int(t))
        for key, ts in buckets.items():
            ts = sorted(ts)
            if len(ts) > per:
                idx = np.linspace(0, len(ts) - 1, per).astype(int)   # 均匀取，别都挤在开头
                ts = [ts[i] for i in idx]
            for t in ts:
                picks.append(dict(video=v, frame=t, hand=key[0], tech=key[1]))
    picks.sort(key=lambda r: (r["tech"], r["hand"], r["video"], r["frame"]))
    if len(picks) > cap:
        idx = np.linspace(0, len(picks) - 1, cap).astype(int)
        picks = [picks[i] for i in idx]
    return picks


def read_window(path, center, half):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    f0 = max(0, center - half)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f0 - 30))      # 先退到前面，再逐帧读，避免 seek 偏
    cur = max(0, f0 - 30)
    while cur < f0:
        if not cap.grab():
            cap.release()
            return None
        cur += 1
    frames = []
    for _ in range(2 * half + 1):
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()
    return frames


def wrist_speed(kp, fps):
    """kp: (T,17,2) → 两只腕的 3 帧中值速度 (T-1, 2)，px/s。"""
    out = []
    for j in (9, 10):                       # COCO17 左腕/右腕
        v = np.linalg.norm(np.diff(kp[:, j], axis=0), axis=-1) * fps
        if len(v) >= 3:
            v = np.median(np.stack([v[:-2], v[1:-1], v[2:]]), 0)
            v = np.r_[v[0], v, v[-1]]
        out.append(v)
    return np.stack(out, 1)                 # (T-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="/tmp/opentt_json")
    ap.add_argument("--videos", default="/gemini/data-1/openttgames")
    ap.add_argument("--weights", default="/gemini/code/zoo/rv48/yolov8n-pose.pt")
    ap.add_argument("--out", default="/gemini/code/zoo/rv49/impact_lag.json")
    ap.add_argument("--per", type=int, default=12)
    ap.add_argument("--max", type=int, default=120)
    ap.add_argument("--half", type=int, default=30)
    ap.add_argument("--vmin", type=float, default=1500.0)
    ap.add_argument("--win", type=int, default=10)   # 只在击球 ±win 帧内找峰（整窗找峰会挑到别的动作）
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    picks = sample(a.json, a.per, a.max)
    print("抽样 %d 个击球（%d 组）" % (len(picks), len(set((p["tech"], p["hand"]) for p in picks))), flush=True)
    model = YOLO(a.weights)
    rows, t0 = [], time.time()
    for i, p in enumerate(picks):
        vp = os.path.join(a.videos, p["video"] + ".mp4")
        frames = read_window(vp, p["frame"], a.half)
        if not frames or len(frames) < 10:
            print("  %-8s f=%-7d 读帧失败" % (p["video"], p["frame"]), flush=True)
            continue
        fps = 120.0
        res = model.predict(frames, imgsz=a.imgsz, verbose=False, device="cpu", classes=[0])
        kp = np.full((len(frames), 17, 2), np.nan)
        for k, r in enumerate(res):
            if r.keypoints is None or len(r.keypoints) == 0:
                continue
            xy = r.keypoints.xy.cpu().numpy()            # (n,17,2)
            cf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(xy.shape[:2])
            # 取“面积最大”的那个人（离镜头近、通常就是击球的人）
            boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else None
            j = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))) if boxes is not None else 0
            kp[k] = xy[j]
        sp = wrist_speed(kp, fps)
        c = min(a.half, len(sp) - 1)
        # 「谁的腕」：击球那一两帧谁快谁就是击球手（对手这时候通常不动）
        lo, hi = max(0, c - 2), min(len(sp), c + 3)
        who = int(np.argmax(sp[lo:hi].max(0)))
        s = sp[:, who]
        # 峰只在击球 ±win 帧内找：整窗找会挑到引拍/随挥或对手的动作
        lo2, hi2 = max(0, c - a.win), min(len(s), c + a.win + 1)
        if np.nanmax(s[lo2:hi2]) < a.vmin:
            rows.append(dict(**p, ok=False, why="no_swing", peak=float(np.nanmax(s[lo2:hi2]))))
            continue
        pk = lo2 + int(np.nanargmax(s[lo2:hi2]))
        rows.append(dict(**p, ok=True, lag=pk - c, peak=float(s[pk]),
                         at_impact=float(s[c]), wrist="L" if who == 0 else "R",
                         nframes=len(frames)))
        if (i + 1) % 10 == 0:
            print("  %d/%d  用时 %.1f 分钟" % (i + 1, len(picks), (time.time() - t0) / 60), flush=True)

    ok = [r for r in rows if r.get("ok")]
    lags = np.array([r["lag"] for r in ok])
    print("\n有效 %d / %d 个；lag（峰−击球，帧）中位 %.1f，p10 %.1f，p90 %.1f；|lag|≤2 帧占 %.0f%%"
          % (len(ok), len(rows), np.median(lags), np.percentile(lags, 10),
             np.percentile(lags, 90), 100 * np.mean(np.abs(lags) <= 2)))
    print("峰值速度中位 %.0f px/s；击球那一帧的速度 / 峰 = %.2f（<1 说明击球时已在减速）"
          % (np.median([r["peak"] for r in ok]),
             np.median([r["at_impact"] / max(r["peak"], 1e-9) for r in ok])))
    print("\n%-7s %-10s %4s %6s %6s %6s %6s" % ("技术", "正反手", "n", "lag中位", "p10", "p90", "≤2帧"))
    for tech in TECH:
        for hand in ("forehand", "backhand"):
            sub = [r for r in ok if r["tech"] == tech and r["hand"] == hand]
            if not sub:
                continue
            L = np.array([r["lag"] for r in sub])
            print("%-7s %-10s %4d %6.1f %6.1f %6.1f %5.0f%%"
                  % (tech, hand, len(sub), np.median(L), np.percentile(L, 10),
                     np.percentile(L, 90), 100 * np.mean(np.abs(L) <= 2)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w"), ensure_ascii=False, indent=1)
    print("\n明细 →", a.out)
    print("LAG_OK")


if __name__ == "__main__":
    main()
