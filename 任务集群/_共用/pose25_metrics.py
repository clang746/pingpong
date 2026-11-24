#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 1 步（b）：按 6 类自动筛「难画面」候选。

只在这 8 段里挑（一张球台、固定机位、对打）：
    21/22 ball_trajectory__side、66/70/71/72/73/74 matches__002/006/007/008/009/010
排除：matches__001（镜头单向平移 28 px/秒，012 已测）、matches__004（画面里多张球台）、
      ball_trajectory__back/front_side（多球训练/大厅多台）、students/school_team（教学、多人、非对打）。

每帧算 6 个代理量，按类排序取候选（每段视频最多 3 张，保证不集中在一段）：
    手臂朝镜头  前臂投影 / 上臂投影 小（前臂被压扁）
    侧身        肩距 ÷ 躯干长 < 0.25
    远景人小    骨架包围框高 ÷ 画面高 < 1/3
    糊          击球时刻 ±0.1 秒（腕速最快的帧）
    被挡        髋/膝/踝里 ≥3 个点置信度 < 0.3，但肩颈还在
    背对        鼻子+双眼+双耳平均置信度 < 0.5，肩仍可信

产物：`_wb_025\\candidates.csv`、`_wb_025\\cand\\*.jpg`（缩略图）
"""

import csv
import glob
import os
import sqlite3

import cv2
import numpy as np
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_025"
CAND = os.path.join(OUT, "cand")
VIDS = (21, 22, 66, 70, 71, 72, 73, 74)
CONF = 0.3
NOSE, LE, RE, LEA, REA = 0, 1, 2, 3, 4
LSH, RSH, LEL, REL, LWR, RWR = 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKN, RKN, LANK, RANK, NECK, HIPM = 11, 12, 13, 14, 15, 16, 18, 19


def load(vid):
    con = sqlite3.connect("file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro",
                          uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    v = con.execute("SELECT id, session_key, stored_path, work_dir, fps FROM videos "
                    "WHERE id=?", (vid,)).fetchone()
    labs = con.execute("SELECT t_sec FROM labels WHERE video_id=? AND deleted_at IS NULL "
                       "AND technique IS NOT NULL", (vid,)).fetchall()
    con.close()
    f = glob.glob(os.path.join(v["work_dir"], "*_keypoints.npz"))[0]
    d = np.load(f, allow_pickle=True)
    return dict(v), [float(r["t_sec"]) for r in labs], d


def metrics(k, s, fps, i):
    ok = s[i] > CONF
    ys = k[i, ok, 1] if ok.sum() >= 4 else k[i, :, 1]
    h = float(ys.max() - ys.min()) if len(ys) else 0.0
    tl = float(np.linalg.norm(k[i, NECK] - k[i, HIPM])) if (s[i, NECK] > CONF and s[i, HIPM] > CONF) else np.nan
    sw = float(np.linalg.norm(k[i, LSH] - k[i, RSH])) if (s[i, LSH] > CONF and s[i, RSH] > CONF) else np.nan
    face = float(np.mean(s[i, [NOSE, LE, RE, LEA, REA]]))
    legs = int(sum(s[i, j] < CONF for j in (LHIP, RHIP, LKN, RKN, LANK, RANK)))
    ua = float(np.linalg.norm(k[i, LEL] - k[i, LSH])) if s[i, LEL] > CONF and s[i, LSH] > CONF else np.nan
    ur = float(np.linalg.norm(k[i, REL] - k[i, RSH])) if s[i, REL] > CONF and s[i, RSH] > CONF else np.nan
    fa = float(np.linalg.norm(k[i, LWR] - k[i, LEL])) if s[i, LWR] > CONF and s[i, LEL] > CONF else np.nan
    fr = float(np.linalg.norm(k[i, RWR] - k[i, REL])) if s[i, RWR] > CONF and s[i, REL] > CONF else np.nan
    return dict(h=h, torso=tl, sh=sw, face=face, legs=legs,
                fore=min([x for x in (fa, fr) if np.isfinite(x)] or [np.nan]),
                upper=min([x for x in (ua, ur) if np.isfinite(x)] or [np.nan]))


def main():
    os.makedirs(CAND, exist_ok=True)
    rows = []
    for vid in VIDS:
        v, labs, d = load(vid)
        k, s = d["kpts"].astype(np.float32), d["scores"].astype(np.float32)
        frames = np.asarray(d["frames"]).astype(np.int64)
        fps = float(np.asarray(d["fps"]).ravel()[0])
        H = int(v["stored_path"] and 0) or None
        cap = cv2.VideoCapture(v["stored_path"])
        H = int(cap.get(4))
        cap.release()
        # 腕速（两腕取大）
        sp = np.zeros(len(frames))
        for j in (LWR, RWR):
            d2 = np.linalg.norm(np.diff(k[:, j], axis=0), axis=1) * fps
            good = (s[1:, j] > CONF) & (s[:-1, j] > CONF)
            d2 = np.where(good, d2, 0)
            sp[1:] = np.maximum(sp[1:], d2)
        for i in range(len(frames)):
            m = metrics(k, s, fps, i)
            ratio = m["fore"] / m["upper"] if (np.isfinite(m["fore"]) and np.isfinite(m["upper"])
                                              and m["upper"] > 1e-6) else np.nan
            rows.append({"video_id": vid, "session_key": v["session_key"], "row": i,
                         "frame": int(frames[i]), "t": round(float(frames[i]) / fps, 3),
                         "bbox_h": round(m["h"], 1), "img_h": H,
                         "bbox_ratio": round(m["h"] / H, 3) if H else np.nan,
                         "torso": round(m["torso"], 1) if np.isfinite(m["torso"]) else "",
                         "shoulder_ratio": round(m["sh"] / m["torso"], 3)
                         if (np.isfinite(m["sh"]) and np.isfinite(m["torso"]) and m["torso"] > 1e-6) else "",
                         "face_score": round(m["face"], 3), "legs_low": m["legs"],
                         "fore_ratio": round(ratio, 3) if np.isfinite(ratio) else "",
                         "wrist_speed": round(float(sp[i]), 1),
                         "is_contact": int(any(abs(float(frames[i]) / fps - t) < 0.12 for t in labs))})
        print("视频 %-3d %-26s 帧 %4d  标注 %2d  置信度中位 %.2f"
              % (vid, v["session_key"][:26], len(frames), len(labs), float(np.median(s))))

    with open(os.path.join(OUT, "frames_metrics.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("写出 frames_metrics.csv（%d 帧）" % len(rows))


if __name__ == "__main__":
    main()
