#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 6 步：服务器 GPU 与本机对一下——同一批帧、同一个模型，比 26 个点。

服务器：
    python pub_align.py dump --video /path/x.mkv --start 900 --n 30 --out /gemini/code/pub017/align
本机（Pose2SimGPU 环境，包在 gpu_lock 里）：
    python pub_align.py local --frames align/frames --out align/local.npz
比较：
    python pub_align.py compare align/server.npz align/local.npz
"""
import argparse
import glob
import os
import sys

import numpy as np

MIN_SCORE = 0.3
W_DET = "/gemini/code/pub017/weights/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"
W_POSE = ("/gemini/code/pub017/weights/"
          "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx")


def model(device="cuda", local_weights=False):
    from rtmlib import BodyWithFeet
    if local_weights and os.path.exists(W_DET):
        return BodyWithFeet(det=W_DET, det_input_size=(640, 640), pose=W_POSE,
                            pose_input_size=(192, 256), backend="onnxruntime", device=device)
    return BodyWithFeet(mode="balanced", backend="onnxruntime", device=device)


def pick_person(keypoints, scores, prev_center=None):
    if keypoints is None or len(keypoints) == 0:
        return None, None, prev_center
    cands = []
    for k, s in zip(keypoints, scores):
        valid = k[s >= MIN_SCORE]
        if len(valid) < 5:
            continue
        area = float(np.ptp(valid[:, 0]) * np.ptp(valid[:, 1]))
        cands.append((k, s, valid.mean(axis=0), area))
    if not cands:
        return None, None, prev_center
    if prev_center is not None:
        k, s, c, _ = min(cands, key=lambda c: np.linalg.norm(c[2] - prev_center))
    else:
        k, s, c, _ = max(cands, key=lambda c: c[3])
    return k, s, c


def cmd_dump(a):
    import cv2
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    m = model(a.device, local_weights=True)
    kps, scs, frames = [], [], []
    for i in range(a.n):
        ok, fr = cap.read()
        if not ok:
            break
        cv2.imwrite(os.path.join(a.out, "frames", f"{a.start+i:06d}.jpg"), fr,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        k, s, _ = pick_person(*m(fr))
        if k is not None:
            kps.append(k)
            scs.append(s)
            frames.append(a.start + i)
    cap.release()
    np.savez_compressed(os.path.join(a.out, "server.npz"), kpts=np.stack(kps),
                        scores=np.stack(scs), frames=np.asarray(frames, dtype=np.int32))
    print(f"服务器：{len(frames)} 帧有骨架，帧号 {frames[0]}–{frames[-1]}，"
          f"26 点平均置信度 {np.mean(np.stack(scs)[:, :26]):.3f}")


def cmd_local(a):
    import cv2
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
    import gpu_lock
    files = sorted(glob.glob(os.path.join(a.frames, "*.jpg")))
    with gpu_lock.hold("任务017-对齐"):
        m = model(a.device, local_weights=False)
        kps, scs, frames = [], [], []
        for f in files:
            # cv2.imread 遇到中文路径会静默返回 None，用 imdecode 绕开
            fr = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_COLOR)
            k, s, _ = pick_person(*m(fr))
            if k is not None:
                kps.append(k)
                scs.append(s)
                frames.append(int(os.path.basename(f)[:6]))
    np.savez_compressed(a.out, kpts=np.stack(kps), scores=np.stack(scs),
                        frames=np.asarray(frames, dtype=np.int32))
    print(f"本机：{len(frames)} 帧有骨架，{a.out}")


def cmd_compare(a):
    A = np.load(a.server)
    B = np.load(a.local)
    fa, fb = A["frames"].tolist(), B["frames"].tolist()
    common = [f for f in fa if f in fb]
    print(f"服务器 {len(fa)} 帧 / 本机 {len(fb)} 帧，共同帧 {len(common)}")
    diffs = []
    for f in common:
        ka = A["kpts"][fa.index(f)]
        kb = B["kpts"][fb.index(f)]
        sa = A["scores"][fa.index(f)]
        sb = B["scores"][fb.index(f)]
        ok = (sa >= MIN_SCORE) & (sb >= MIN_SCORE)
        if ok.sum() == 0:
            continue
        d = np.linalg.norm(ka[ok] - kb[ok], axis=1)
        diffs.append((f, d.mean(), d.max(), int(ok.sum())))
    if not diffs:
        print("没有可比的点")
        return
    means = np.array([d[1] for d in diffs])
    maxs = np.array([d[2] for d in diffs])
    print(f"逐帧平均坐标差：均值 {means.mean():.2f} px，最大 {means.max():.2f} px")
    print(f"单点最大差：{maxs.max():.2f} px；参与点数中位数 {np.median([d[3] for d in diffs]):.0f}")
    worst = sorted(diffs, key=lambda d: -d[2])[:5]
    print("最差的 5 帧：", [(w[0], round(w[1], 2), round(w[2], 2)) for w in worst])
    verdict = "通过" if means.mean() < 2 and maxs.max() < 10 else "没对齐"
    print("结论：", verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "local", "compare"])
    ap.add_argument("--video")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out")
    ap.add_argument("--frames")
    ap.add_argument("--server")
    ap.add_argument("--local")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"dump": cmd_dump, "local": cmd_local, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
