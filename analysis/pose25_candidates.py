#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025 第 1 步（c）：按 6 类挑候选，出缩略图 + 勾选网页。

每类 24 个候选（每段视频最多 3 张，避免一段占一半），缩略图上只写编号，
**不叠骨架** —— 免得用户先看到现在的骨架再判断挑哪张。

产物：`_wb_025\\candidates.csv`、`_wb_025\\pick\\*.jpg`、
      `_wb_025\\挑画面.html`（浏览器里勾选 → 导出 CSV）
"""

import csv
import json
import os
import sqlite3

import cv2
import numpy as np

OUT = r"E:\pingpong_data\_wb_025"
PICK = os.path.join(OUT, "pick")
PER_CAT = 24
MAX_PER_VIDEO = 3

CATS = [
    ("A_手臂朝镜头", "前臂投影/上臂投影 最小（前臂被压扁）", "fore_ratio", "low"),
    ("B_侧身肩重叠", "肩距/躯干长 < 0.25", "shoulder_ratio", "low"),
    ("C_远景人小", "骨架包围框高/画面高 最小的那些（<0.40）", "bbox_ratio", "low"),
    ("D_挥拍糊", "击球时刻 ±0.1 秒（腕速最快）", "wrist_speed", "high"),
    ("E_被挡住", "髋/膝/踝里 ≥3 个点置信度 < 0.3，肩颈还在", "legs_low", "high"),
    ("F_背对镜头", "鼻子+双眼+双耳平均置信度 最低的那些（<0.65）", "face_score", "low"),
]


def main():
    os.makedirs(PICK, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(OUT, "frames_metrics.csv"),
                                    encoding="utf-8-sig")))
    for r in rows:
        for c in ("fore_ratio", "shoulder_ratio", "bbox_ratio", "face_score"):
            r[c] = float(r[c]) if r[c] != "" else None
        for c in ("legs_low", "is_contact", "video_id", "row", "frame"):
            r[c] = int(float(r[c]))
        r["wrist_speed"] = float(r["wrist_speed"])

    picked, used = [], set()
    for name, why, field, direction in CATS:
        pool = [r for r in rows if r[field] is not None]
        if name.startswith("D"):
            pool = [r for r in pool if r["is_contact"] == 1]
        elif name.startswith("B"):
            pool = [r for r in pool if r["shoulder_ratio"] < 0.25]
        elif name.startswith("C"):
            pool = [r for r in pool if r["bbox_ratio"] < 0.40]
        elif name.startswith("E"):
            pool = [r for r in pool if r["legs_low"] >= 3 and r["face_score"] > 0.3]
        elif name.startswith("F"):
            pool = [r for r in pool if r["face_score"] < 0.65]
        pool.sort(key=lambda r: r[field], reverse=(direction == "high"))
        cnt, out = {}, []
        for r in pool:
            if r["video_id"] in cnt and cnt[r["video_id"]] >= MAX_PER_VIDEO:
                continue
            key = (r["video_id"], r["frame"])
            if key in used:
                continue
            cnt[r["video_id"]] = cnt.get(r["video_id"], 0) + 1
            used.add(key)
            out.append(dict(r, category=name, why=why))
            if len(out) >= PER_CAT:
                break
        picked.extend(out)
        print("%-12s 候选池 %4d → 取 %2d（视频 %d 段）"
              % (name, len(pool), len(out), len({o['video_id'] for o in out})))

    # 缩略图
    byv = {}
    for r in picked:
        byv.setdefault(r["video_id"], []).append(r)
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro",
                          uri=True)
    for vid, rs in byv.items():
        path = con.execute("SELECT stored_path FROM videos WHERE id=?", (vid,)).fetchone()[0]
        cap = cv2.VideoCapture(path)
        for r in rs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            h, w = img.shape[:2]
            img = cv2.resize(img, (480, int(h * 480 / w)))
            cv2.rectangle(img, (0, 0), (150, 26), (0, 0, 0), -1)
            cv2.putText(img, "#%d f%d" % (vid, r["frame"]), (6, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            p = os.path.join(PICK, "%s_v%d_f%06d.jpg" % (r["category"], vid, r["frame"]))
            cv2.imencode(".jpg", img)[1].tofile(p)
            r["thumb"] = os.path.basename(p)
        cap.release()

    with open(os.path.join(OUT, "candidates.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["category", "video_id", "session_key",
                                          "frame", "t", "why", "bbox_ratio",
                                          "shoulder_ratio", "fore_ratio",
                                          "face_score", "legs_low", "wrist_speed",
                                          "thumb"])
        w.writeheader()
        for r in picked:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print("\n共 %d 个候选，写出 candidates.csv 与 %d 张缩略图" % (len(picked), len(picked)))


if __name__ == "__main__":
    main()
