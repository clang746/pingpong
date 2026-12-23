#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 手部 21 点：MediaPipe HandLandmarker + H 骨架的腕点引导 ROI。

## 为什么用它

COCO17 只有腕（索引 9/10）一个点，**没有手掌和手指**——所以"手的样子"根本没有。
要看清握拍、手腕角度、发力末端，必须有手部关键点。

选 MediaPipe 而不是 HaMeR / WiLoR，理由都是硬的：
- **MediaPipe**：Apache-2.0，pip 装完就能跑，不需要注册下载 MANO，CPU 就够；
  输出 21 点（腕 + 5 指各 4 节），**和现有骨架的画法一致**（我们画的就是骨架线）。
- HaMeR（CVPR 2024，MIT）出的是 MANO 网格，更"真实"，但需要注册下载 MANO（学术非商用许可），
  权重 2.6 GB，而且要额外渲染网格——页面上是骨架风格，网格反而不搭。
- WiLoR（CVPR 2025）是 **CC-BY-NC-ND**（禁商用、禁衍生），这个项目不能用。

## 现实约束（实测，先在 v66 上验证）

手在原片里的尺寸 = 前臂像素长 × 0.7。13 段实测 **37–154 px**：
- v66 0-274：142 / 154 px（最好，1080p）
- v70 526-622：95 / 144 px
- v74 0-113：37 / 46 px（最小，720p）
手小于约 40 px 时手指基本分不开，只能给出手掌朝向。这一点会在结果里如实标出来。

## 怎么定位

H 骨架的腕点 → 投影到 2D（`focal` + 图像中心当主点）→ 以它为中心裁一个
「前臂长 × 1.5」的正方形 ROI → 送 HandLandmarker → 把 21 点映射回原图。
用 VIDEO 模式让它跨帧跟踪，比逐帧独立检测稳。
"""
import argparse
import json
import os

import numpy as np

import hum40_contact as C

# MediaPipe 21 点的连接关系（画骨架用）
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),            # 食指
    (0, 9), (9, 10), (10, 11), (11, 12),       # 中指
    (0, 13), (13, 14), (14, 15), (15, 16),     # 无名指
    (0, 17), (17, 18), (18, 19), (19, 20),     # 小指
    (5, 9), (9, 13), (13, 17), (0, 5),         # 掌骨（让手掌有个面）
]
HAND_NAMES = ["腕", "拇指1", "拇指2", "拇指3", "拇指4",
              "食指1", "食指2", "食指3", "食指4",
              "中指1", "中指2", "中指3", "中指4",
              "无名1", "无名2", "无名3", "无名4",
              "小指1", "小指2", "小指3", "小指4"]

WRISTS = (C.L_WR, C.R_WR)
ELBOWS = (C.L_EL, C.R_EL)


def project_cam(Xc, focal, hw):
    """相机系 (N,17,3) → 像素 (N,17,2)。x 右 / y 下 / z 前。"""
    h, w = hw
    z = np.maximum(Xc[..., 2], 1e-6)
    u = focal * Xc[..., 0] / z + w * 0.5
    v = focal * Xc[..., 1] / z + h * 0.5
    return np.stack([u, v], axis=-1)


def roi_of(pt, side_px, hw, pad=1.0):
    """以 pt 为中心、边长 side_px*pad 的正方形 ROI（clamp 到画面内）。"""
    h, w = hw
    half = 0.5 * side_px * pad
    x0 = int(round(pt[0] - half))
    y0 = int(round(pt[1] - half))
    x1 = int(round(pt[0] + half))
    y1 = int(round(pt[1] + half))
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    if x1c - x0c < 8 or y1c - y0c < 8:
        return None
    return x0c, y0c, x1c, y1c


def detect_clip(npz_path, video_path, out_path, cfg, max_frames=0, verbose=True):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    d = np.load(npz_path, allow_pickle=True)
    st = json.loads(str(d["settings"]))
    Xc = np.asarray(d["joints_cam"], np.float64)          # 相机系，米
    N = len(Xc)
    if max_frames:
        N = min(N, max_frames)
        Xc = Xc[:N]
    hw = (int(st["height"]), int(st["width"]))
    focal = float(st.get("focal") or (0.5 * hw[0] / np.tan(np.radians(30))))
    frames = np.asarray(d["frames"])[:N]

    uv = project_cam(Xc, focal, hw)                        # (N,17,2)
    # 前臂像素长（用来定 ROI 大小），逐帧算，取中位当基准
    fa = np.linalg.norm(uv[:, ELBOWS, :] - uv[:, WRISTS, :], axis=-1)   # (N,2)
    hand_px = fa * 0.7

    mp_path = cfg["hand"]["model"]
    if not os.path.exists(mp_path):
        alt = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), mp_path)
        if os.path.exists(alt):
            mp_path = alt
    if not os.path.exists(mp_path):
        raise SystemExit("找不到 hand_landmarker 模型：%s" % cfg["hand"]["model"])
    base = mpp.BaseOptions(model_asset_path=mp_path)
    opts = vision.HandLandmarkerOptions(
        base_options=base, num_hands=2,
        min_hand_detection_confidence=float(cfg["hand"]["det_conf"]),
        min_hand_presence_confidence=float(cfg["hand"]["pres_conf"]),
        min_tracking_confidence=float(cfg["hand"]["track_conf"]),
        running_mode=vision.RunningMode.VIDEO)
    dl = vision.HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit("打不开视频 %s" % video_path)
    want = set(int(f) for f in frames if f >= 0)
    if not want:
        raise SystemExit("该段没有有效帧号")
    # 段可能在长视频的中后段（v73 1002-1093 / 1394 帧），先定位再顺序读。
    # cv2.CAP_PROP_POS_FRAMES 是按帧 seek（关键帧对齐由 OpenCV 处理），比从头解码快得多。
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(want))
    by_frame = {}
    fidx = min(want)
    while fidx <= max(want):
        ret, img = cap.read()
        if not ret:
            break
        if fidx in want:
            by_frame[fidx] = img.copy()
        fidx += 1
    cap.release()
    missing = len(want) - len(by_frame)
    if missing:
        raise SystemExit("视频 %s 只有 %d/%d 个所需帧（缺 %d）——帧号对不上源视频？"
                         % (os.path.basename(video_path), len(by_frame), len(want), missing))

    h2d = np.full((N, 2, 21, 2), np.nan, np.float32)
    h3d = np.full((N, 2, 21, 3), np.nan, np.float32)
    det = np.zeros((N, 2), bool)
    score = np.zeros((N, 2), np.float32)
    # VIDEO 模式要求 timestamp **严格单调递增**。两只手共用同一个时间戳会直接报
    # ValueError: Input timestamp must be monotonically increasing，
    # 所以用一个全局 tick，每调用一次 detect 就 +1。
    tick = 0

    for t in range(N):
        img = by_frame.get(int(frames[t]))
        if img is None:
            continue
        for k in range(2):
            side = hand_px[t, k]
            if not np.isfinite(side) or side < 8:
                continue
            box = roi_of(uv[t, WRISTS[k]], side, hw, pad=float(cfg["hand"]["roi_pad"]))
            if box is None:
                continue
            x0, y0, x1, y1 = box
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tick += 1
            res = dl.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), tick)
            if not res.hand_landmarks:
                continue
            # 用「21 点的腕（第 0 点）离 H 的腕投影最近」来挑检测框，不依赖 handedness 标签
            best, bestd = None, 1e18
            cw, ch = (x1 - x0), (y1 - y0)
            for hs in res.hand_landmarks:
                p0 = np.array([x0 + hs[0].x * cw, y0 + hs[0].y * ch])
                dd = float(np.linalg.norm(p0 - uv[t, WRISTS[k]]))
                if dd < bestd:
                    best, bestd = hs, dd
            if best is None:
                continue
            P = np.array([[x0 + p.x * cw, y0 + p.y * ch] for p in best], np.float32)
            h2d[t, k] = P
            det[t, k] = True
            # mediapipe 1.2 的 landmark.visibility 是 None（handlandmarker 不给这个量），
            # 直接对 None 求 mean 会 TypeError；检出本身就当作 1.0。
            vis = [1.0 if getattr(p, "visibility", None) is None else float(p.visibility) for p in best]
            score[t, k] = float(np.mean(vis))
            if res.hand_world_landmarks:
                # world 是「以手中心为原点、米制」的相对坐标，尺度大致可信
                idx = res.hand_landmarks.index(best)
                W = np.array([[q.x, q.y, q.z] for q in res.hand_world_landmarks[idx]], np.float32)
                h3d[t, k] = W

    dl.close()

    out = {
        "hand2d": h2d, "hand3d_rel": h3d, "detected": det, "score": score,
        "hand_px": hand_px.astype(np.float32), "frames": frames,
        "wrist_uv": uv[:, WRISTS, :].astype(np.float32),
        "bones": np.array(HAND_BONES, np.int32), "names": np.array(HAND_NAMES),
        "settings": json.dumps({
            "src": os.path.basename(npz_path), "video": os.path.basename(video_path),
            "focal": focal, "hw": list(hw), "n_frames": N,
            "detect_ratio": [float(det[:, 0].mean()), float(det[:, 1].mean())],
            "hand_px_p50": [float(np.nanmedian(hand_px[:, 0])), float(np.nanmedian(hand_px[:, 1]))],
            "method": "mediapipe_handlandmarker_roi",
        }, ensure_ascii=False),
    }
    np.savez_compressed(out_path, **out)

    if verbose:
        print("  %-28s 帧 %3d  检出率 左 %3.0f%% / 右 %3.0f%%  手 %4.0f/%4.0f px"
              % (os.path.basename(out_path), N, det[:, 0].mean() * 100, det[:, 1].mean() * 100,
                 np.nanmedian(hand_px[:, 0]), np.nanmedian(hand_px[:, 1])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="H 档 npz（用它的 joints_cam 与 focal）")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()
    cfg = C.load_cfg()
    detect_clip(a.npz, a.video, a.out, cfg, max_frames=a.max_frames)


if __name__ == "__main__":
    main()
