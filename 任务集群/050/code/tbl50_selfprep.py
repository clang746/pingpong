# -*- coding: utf-8 -*-
"""任务-050 第四轮（服务器）：用我们 7 个场次的白线级位姿，把标准球台投影回原视频帧，
生成「我们场馆」的像素级掩膜当训练标签（零人工）。

方法学上的硬约束（写死，别越线）：
- **训练只碰 7 个固定机位场次**（TRAIN_SK）；评估只报另外 13 个没参与训练的场次的数字，
  参与训练的 7 场单列成「in-sample」，绝不混进主指标。
- 位姿来自 044 精配准（白线级 res≤2px）。移动镜头场次不做（位姿只在精修那几帧成立）。

用法（服务器）：
  /gemini/code/envs/tbl36/bin/python tbl50_selfprep.py
"""
import json
import os

import cv2
import numpy as np

OUT = "/gemini/data-1/tbl50_self"
POSES = "/gemini/data-1/tbl50_self/poses_best.json"
INDEX = "/gemini/data-1/tbl50_self/tbl44_index.json"
VIDEOS = "/gemini/data-1/videos"
L_T, W_T = 2.74, 1.525
TRAIN_SK = ["ball_trajectory__back", "lessons__023_35fdd2", "matches__001_e6d12a",
            "matches__002_7fa8c6", "matches__006_944c3d", "matches__008_6f0887",
            "matches__009_8dc3d0"]
N_FRAMES = 40


def quad_of(pose, f, W, H):
    """位姿 + 焦距 → 台面四角在（W,H）分辨率下的像素坐标。"""
    K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1]], np.float64)
    R, _ = cv2.Rodrigues(np.asarray(pose["rvec"], np.float64).reshape(3))
    t = np.asarray(pose["tvec"], np.float64).reshape(3)
    hl, hw = L_T / 2, W_T / 2
    obj = np.array([[-hl, -hw, 0], [hl, -hw, 0], [hl, hw, 0], [-hl, hw, 0]], np.float64)
    Xc = (R @ obj.T).T + t
    uv = (K @ Xc.T).T
    return uv[:, :2] / uv[:, 2:3]


def main():
    poses = json.load(open(POSES, encoding="utf-8"))
    idx = json.load(open(INDEX, encoding="utf-8"))
    d_out = os.path.join(OUT, "set")
    os.makedirs(os.path.join(d_out, "imgs"), exist_ok=True)
    os.makedirs(os.path.join(d_out, "masks"), exist_ok=True)
    total = 0
    for sk in TRAIN_SK:
        p = poses.get(sk)
        if not p:
            print("%-26s 无位姿，跳过" % sk)
            continue
        vid = idx[sk].get("ref_video_id")
        vp = os.path.join(VIDEOS, "v%s.mp4" % vid)
        if not os.path.exists(vp):
            print("%-26s 视频不存在 %s" % (sk, vp), flush=True)
            continue
        Wg, Hg = int(p["W"]), int(p["H"])
        qg = quad_of(p["pose"], float(p["f"]), Wg, Hg)
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n < 30:
            cap.release()
            print("%-26s 帧数异常 %d" % (sk, n))
            continue
        targets = np.linspace(int(n * 0.08), int(n * 0.92), N_FRAMES).astype(int)
        tset = set(int(x) for x in targets)
        i, saved = 0, 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i in tset:
                h, w = fr.shape[:2]
                sx, sy = 960.0 / w, 540.0 / h
                small = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
                q = qg * np.array([960.0 / Wg, 540.0 / Hg])
                mk = np.zeros((540, 960), np.uint8)
                cv2.fillConvexPoly(mk, np.round(q).astype(np.int32), 255)
                name = "%s_%04d" % (sk.replace("__", "-"), i)
                cv2.imwrite(os.path.join(d_out, "imgs", name + ".jpg"), small,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(os.path.join(d_out, "masks", name + ".png"), mk)
                saved += 1
            i += 1
            if i > max(tset):
                break
        cap.release()
        total += saved
        print("%-26s 视频 v%s 共 %d 帧，抽 %d 帧" % (sk, vid, n, saved), flush=True)
    json.dump(dict(n=total, weight=1.0, repeat=24, note="我们场馆自标注(7 场白线级位姿投影)",
                   train_sessions=TRAIN_SK),
              open(os.path.join(d_out, "meta.json"), "w"), ensure_ascii=False, indent=1)
    print("SELF_PREP_OK %d 张 → %s" % (total, d_out))


if __name__ == "__main__":
    main()
