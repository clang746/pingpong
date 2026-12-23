#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在服务器上给公开数据集片段跑 2D 骨架，存成平台同款 npz。

模型和平台完全一致：rtmlib.BodyWithFeet(mode="balanced") 的两个 onnx
（yolox_m 640x640 检测 + rtmpose-m halpe26 192x256），Halpe 26 点。
选人逻辑照 analysis/analyze_reference_video.py 的 pick_person()：
首帧选包围盒面积最大的，之后选中心离上一帧最近的，MIN_SCORE=0.3。

用法（服务器上）：
    python pub_pose.py --segments pub_segments_T3Set.csv \
        --root /gemini/data-1/public_datasets/t3set/raw \
        --out /gemini/data-1/public_datasets/t3set/keypoints \
        --limit 50 --device cuda
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

MIN_SCORE = 0.3
PAD_SEC = 0.5
W_DET = "/gemini/code/pub017/weights/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"
W_POSE = ("/gemini/code/pub017/weights/"
          "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx")


def build_model(device):
    from rtmlib import BodyWithFeet
    return BodyWithFeet(det=W_DET, det_input_size=(640, 640),
                        pose=W_POSE, pose_input_size=(192, 256),
                        backend="onnxruntime", device=device)


def pick_person(keypoints, scores, prev_center=None):
    """照抄 analysis/analyze_reference_video.py:71-102。"""
    if keypoints is None or len(keypoints) == 0:
        return None, None, prev_center
    cands = []
    for k, s in zip(keypoints, scores):
        valid = k[s >= MIN_SCORE]
        if len(valid) < 5:
            continue
        area = float(np.ptp(valid[:, 0]) * np.ptp(valid[:, 1]))
        center = valid.mean(axis=0)
        cands.append((k, s, center, area))
    if not cands:
        return None, None, prev_center
    if prev_center is not None:
        k, s, center, _ = min(cands, key=lambda c: np.linalg.norm(c[2] - prev_center))
    else:
        k, s, center, _ = max(cands, key=lambda c: c[3])
    return k, s, center


def run_clip(model, row, root, out_dir):
    path = os.path.join(root, row["src_video"])
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None, "打不开视频"
    fps = float(row["fps"])
    sf, ef = int(row["start_frame"]), int(row["end_frame"])
    pad = int(round(PAD_SEC * fps))
    a, b = max(0, sf - pad), ef + pad
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    kp_seq, ks_seq, frames = [], [], []
    prev = None
    idx = a
    while idx <= b:
        ok, frame = cap.read()
        if not ok:
            break
        kps, scs = model(frame)
        k, s, prev = pick_person(kps, scs, prev)
        if k is not None:
            kp_seq.append(k.astype(np.float32))
            ks_seq.append(s.astype(np.float32))
            frames.append(idx)
        idx += 1
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not kp_seq:
        return None, "一帧都没检出人"
    name = row["clip_id"] + "_keypoints.npz"
    dst = os.path.join(out_dir, name)
    np.savez_compressed(
        dst, kpts=np.stack(kp_seq), scores=np.stack(ks_seq),
        frames=np.asarray(frames, dtype=np.int32),
        fps=np.float32(fps), stride=np.int32(1),
        dataset=row["dataset"], clip_id=row["clip_id"], label_raw=row["label_raw"],
        our_slug="", player_pick="largest", src_w=np.int32(w), src_h=np.int32(h))
    return dict(npz=dst, n_total=b - a + 1, n_person=len(frames),
                mean_score=float(np.mean(np.max(np.stack(ks_seq), axis=1)))), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-class", type=int, default=0, help="每个 label_raw 最多取几条")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--report", default="")
    ap.add_argument("--interleave", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.segments, encoding="utf-8-sig")))
    if a.per_class:
        # 按原视频分散着挑：先按类分组，再在类内按视频轮转，避免全来自同一场
        by_cls = {}
        for r in rows:
            by_cls.setdefault(r["label_raw"], {}).setdefault(r["src_video"], []).append(r)
        keep = []
        for cls, vids in by_cls.items():
            picked, i = 0, 0
            while picked < a.per_class:
                added = False
                for v in vids.values():
                    if i < len(v) and picked < a.per_class:
                        keep.append(v[i])
                        picked += 1
                        added = True
                if not added:
                    break
                i += 1
        rows = keep
    if a.limit:
        rows = rows[:a.limit]
    if a.interleave:
        # 按类轮转，跑一半停下来也是每类都有一点的均衡样本
        by_cls = {}
        for r in rows:
            by_cls.setdefault(r["label_raw"], []).append(r)
        ordered, i = [], 0
        while True:
            added = False
            for v in by_cls.values():
                if i < len(v):
                    ordered.append(v[i])
                    added = True
            if not added:
                break
            i += 1
        rows = ordered

    os.makedirs(a.out, exist_ok=True)
    model = build_model(a.device)
    t0 = time.time()
    n_frame = 0
    okn, bad = 0, []
    out_rows = []
    for i, r in enumerate(rows, 1):
        if a.skip_existing and os.path.exists(os.path.join(a.out, r["clip_id"] + "_keypoints.npz")):
            continue
        t1 = time.time()
        info, err = run_clip(model, r, a.root, a.out)
        if info is None:
            bad.append((r["clip_id"], err))
        else:
            okn += 1
            n_frame += info["n_total"]
            info.update(label_raw=r["label_raw"], src_video=r["src_video"],
                        clip_id=r["clip_id"], sec=round(time.time() - t1, 2))
            out_rows.append(info)
        if i % 10 == 0 or i == len(rows):
            el = time.time() - t0
            print(f"[{i}/{len(rows)}] 成功 {okn} 失败 {len(bad)} "
                  f"帧 {n_frame} 用时 {el:.0f}s {n_frame/max(el,1e-6):.1f} fps", flush=True)

    if a.report:
        with open(a.report, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["clip_id", "label_raw", "src_video", "npz",
                                              "n_total", "n_person", "mean_score", "sec"])
            w.writeheader()
            w.writerows(out_rows)
    print(f"完成 {okn}/{len(rows)}，失败 {len(bad)}；共处理 {n_frame} 帧，"
          f"{n_frame/max(time.time()-t0,1e-6):.1f} fps")
    for c, e in bad[:10]:
        print("  失败", c, e)


if __name__ == "__main__":
    main()
