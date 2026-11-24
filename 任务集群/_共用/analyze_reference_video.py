#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
参考库单视频 2D 姿态分析工具。

用途(见 标准动作参考库-收集指南.md):
    对参考库里的单个视频(国家队片段/教学视频)提取 2D 关键点,输出:
      1. 逐帧关节角度曲线 CSV + PNG(肘/肩/膝/躯干前倾 + 手腕速度)
      2. 自动定位"挥拍时刻"(手腕速度峰值),导出带骨架标注的关键帧截图

⚠️ 诚实边界(方案 v3):
    这是"画面平面内"的 2D 角度,只有在视角相近时才可互相比较,
    不能当 3D 角度真值。3D 真值只能来自我们自己的多机位系统。
    角度约定:输出"内角"(手臂伸直=180°)和"屈曲角"(伸直=0°,与 OpenSim 一致)两列。

用法:
    python analyze_reference_video.py 视频.mp4 [--hand right] [--mode balanced]
        [--stride 1] [--max-seconds N] [--top-peaks 3] [--out-dir 目录]
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np
from video_io import open_video
from paths import DATA_ROOT

# Halpe26 关键点编号(前 17 个与 COCO 一致)
KP = {
    "nose": 0,
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
}
SKELETON = [  # 画骨架用的连线(关键点编号对)
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]
MIN_SCORE = 0.3  # 低于该置信度的帧,角度记为 NaN


def interior_angle(a, b, c):
    """三点 a-b-c 在 b 处的内角(度)。任一点无效返回 NaN。"""
    if np.any(np.isnan([*a, *b, *c])):
        return np.nan
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return np.nan
    cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def trunk_lean(l_sh, r_sh, l_hip, r_hip):
    """躯干相对画面竖直方向的前后倾角(度,0=竖直)。"""
    pts = [l_sh, r_sh, l_hip, r_hip]
    if np.any(np.isnan([c for p in pts for c in p])):
        return np.nan
    sh_mid = (np.asarray(l_sh) + np.asarray(r_sh)) / 2
    hip_mid = (np.asarray(l_hip) + np.asarray(r_hip)) / 2
    v = sh_mid - hip_mid  # 指向头顶
    if np.linalg.norm(v) < 1e-6:
        return np.nan
    # 图像坐标 y 向下,竖直向上 = (0,-1)
    cosang = np.clip(-v[1] / np.linalg.norm(v), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))


def pick_person(keypoints, scores, prev_center=None, guide=None):
    """多人时选主角。

    策略: 首帧选骨架包围盒面积最大的人(主角通常离镜头最近、画面占比最大);
    之后每帧选中心点离上一帧最近的人(跟踪,防止身份跳到路人身上)。
    返回 (kpts[26,2], score[26], center) 或 (None, None, prev_center)。

    guide:这一帧"该跟的那个人"的中心点(上传者在 /myvideo 点了"这是我",
    由 backend/self_pick.py 从多人轨迹插值出来)。给了就**只认离它最近、
    且离得不远的那个人**;离得远(那个人这一帧没检出)就宁可这帧空着,
    也不去抓别人。**不给(None)时和原来一模一样** —— 所有普通上传都走这条路,
    行为不能变(2026-09-19 用新旧代码逐项对比验证过)。
    """
    if guide is not None:
        return _pick_guided(keypoints, scores, guide, prev_center)
    if keypoints is None or len(keypoints) == 0:
        return None, None, prev_center
    cands = []
    for k, s in zip(keypoints, scores):
        valid = k[s >= MIN_SCORE]
        if len(valid) < 5:
            continue
        area = float(np.ptp(valid[:, 0]) * np.ptp(valid[:, 1]))  # NumPy 2.x 兼容
        center = valid.mean(axis=0)
        cands.append((k, s, center, area))
    if not cands:
        return None, None, prev_center
    if prev_center is not None:
        k, s, center, _ = min(cands, key=lambda c: np.linalg.norm(c[2] - prev_center))
    else:
        k, s, center, _ = max(cands, key=lambda c: c[3])
    return k, s, center


# 引导模式下,候选人中心离引导点超过"他自己身高"的这个比例,就算这一帧
# 没检出要跟的人。引导点是每 4 帧一个的多人轨迹插值出来的,4 帧里人最多
# 挪小半个身位;而旁边的人通常离开大半个身位以上。
GUIDE_MAX_FRAC = 0.5


def _pick_guided(keypoints, scores, guide, prev_center):
    """按引导点选人。→ 同 pick_person。离引导点都太远时返回 (None, None, prev_center)。"""
    if keypoints is None or len(keypoints) == 0:
        return None, None, prev_center
    g = np.asarray(guide, dtype=float)
    best = None
    for k, s in zip(keypoints, scores):
        valid = k[s >= MIN_SCORE]
        if len(valid) < 5:
            continue
        center = valid.mean(axis=0)
        d = float(np.linalg.norm(center - g))
        h = float(np.ptp(valid[:, 1])) or 1.0
        if d <= GUIDE_MAX_FRAC * h and (best is None or d < best[3]):
            best = (k, s, center, d)
    if best is None:
        return None, None, prev_center
    return best[0], best[1], best[2]


def get(kpts, kscores, name):
    """取关键点坐标,置信度不足给 NaN。"""
    i = KP[name]
    if kscores[i] < MIN_SCORE:
        return np.array([np.nan, np.nan])
    return kpts[i]


def draw_skeleton(frame, kpts, kscores):
    for a, b in SKELETON:
        if kscores[a] >= MIN_SCORE and kscores[b] >= MIN_SCORE:
            pa = tuple(np.round(kpts[a]).astype(int))
            pb = tuple(np.round(kpts[b]).astype(int))
            cv2.line(frame, pa, pb, (0, 255, 0), 2)
    for i in range(17):
        if kscores[i] >= MIN_SCORE:
            cv2.circle(frame, tuple(np.round(kpts[i]).astype(int)), 4, (0, 0, 255), -1)
    return frame


def moving_average(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    pad = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def main():
    ap = argparse.ArgumentParser(description="参考库单视频 2D 姿态分析")
    ap.add_argument("video")
    ap.add_argument("--hand", choices=["right", "left"], default="right", help="持拍手")
    ap.add_argument("--mode", choices=["lightweight", "balanced", "performance"],
                    default="balanced")
    ap.add_argument("--stride", type=int, default=1, help="每 N 帧处理一帧(长视频提速)")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--top-peaks", type=int, default=3, help="导出几个挥拍关键帧")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()

    if not os.path.exists(args.video):
        sys.exit(f"[错误] 文件不存在: {args.video}")
    if not args.video.isascii():
        print("[警告] 视频路径含非英文字符,OpenCV 可能打不开,建议移到 " + DATA_ROOT + "/")

    out_dir = args.out_dir or os.path.splitext(args.video)[0] + "_analysis"
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.video))[0]

    print(f"加载 RTMPose 模型({args.mode}, {args.device})...")
    from rtmlib import BodyWithFeet
    model = BodyWithFeet(mode=args.mode, backend="onnxruntime", device=args.device)

    cap = open_video(args.video)
    if not cap.isOpened():
        sys.exit(f"[错误] OpenCV 无法打开视频(路径含中文?文件损坏?): {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    limit = int(args.max_seconds * fps) if args.max_seconds else 10**9

    H = "r_" if args.hand == "right" else "l_"
    rows, frames_cache = [], {}
    frame_idx = -1
    prev_center = None
    print("逐帧分析中(CPU 上较慢,耐心)...")
    while True:
        ok, frame = cap.read()
        frame_idx += 1
        if not ok or frame_idx >= limit:
            break
        if frame_idx % args.stride:
            continue
        keypoints, scores = model(frame)
        kpts, kscores, prev_center = pick_person(keypoints, scores, prev_center)
        t = frame_idx / fps
        if kpts is None:
            rows.append({"frame": frame_idx, "time_s": t})
            continue

        sh, el = get(kpts, kscores, H + "shoulder"), get(kpts, kscores, H + "elbow")
        wr, hp = get(kpts, kscores, H + "wrist"), get(kpts, kscores, H + "hip")
        kn, an = get(kpts, kscores, H + "knee"), get(kpts, kscores, H + "ankle")
        elbow = interior_angle(sh, el, wr)
        shoulder = interior_angle(hp, sh, el)
        knee = interior_angle(hp, kn, an)
        lean = trunk_lean(get(kpts, kscores, "l_shoulder"), get(kpts, kscores, "r_shoulder"),
                          get(kpts, kscores, "l_hip"), get(kpts, kscores, "r_hip"))
        rows.append({
            "frame": frame_idx, "time_s": round(t, 4),
            "elbow_interior_deg": elbow,
            "elbow_flex_deg": 180 - elbow if not np.isnan(elbow) else np.nan,
            "shoulder_deg": shoulder, "knee_interior_deg": knee,
            "trunk_lean_deg": lean,
            "wrist_x": wr[0], "wrist_y": wr[1],
            "mean_score": float(np.mean(kscores)),
        })
        frames_cache[frame_idx] = (frame, kpts.copy(), kscores.copy())
        if len(frames_cache) > 2000:  # 防内存爆,只保留最近的
            frames_cache.pop(next(iter(frames_cache)))
    cap.release()

    n_ok = sum(1 for r in rows if "elbow_interior_deg" in r)
    print(f"共处理 {len(rows)} 帧,检测到人体 {n_ok} 帧")
    if n_ok < 10:
        sys.exit("[错误] 有效帧太少,无法分析(人太小/遮挡/视频问题)")

    # 手腕速度(px/s),用于定位挥拍时刻
    wx = np.array([r.get("wrist_x", np.nan) for r in rows], dtype=float)
    wy = np.array([r.get("wrist_y", np.nan) for r in rows], dtype=float)
    dt = args.stride / fps
    speed = np.full(len(rows), np.nan)
    speed[1:] = np.sqrt(np.diff(wx) ** 2 + np.diff(wy) ** 2) / dt
    speed_smooth = moving_average(np.nan_to_num(speed, nan=0.0), 5)
    for r, s in zip(rows, speed_smooth):
        r["wrist_speed_px_s"] = round(float(s), 1)

    from scipy.signal import find_peaks
    min_dist = max(1, int(0.8 / dt))  # 两次挥拍至少间隔 0.8 秒
    peaks, props = find_peaks(speed_smooth, distance=min_dist,
                              height=np.nanpercentile(speed_smooth, 75))
    top = peaks[np.argsort(props["peak_heights"])[::-1][:args.top_peaks]]

    # CSV
    csv_path = os.path.join(out_dir, f"{name}_angles.csv")
    keys = ["frame", "time_s", "elbow_interior_deg", "elbow_flex_deg", "shoulder_deg",
            "knee_interior_deg", "trunk_lean_deg", "wrist_speed_px_s", "mean_score"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # 曲线图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tt = [r["time_s"] for r in rows]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(tt, [r.get("elbow_interior_deg", np.nan) for r in rows], label="elbow interior")
    axes[0].plot(tt, [r.get("shoulder_deg", np.nan) for r in rows], label="shoulder")
    axes[0].plot(tt, [r.get("knee_interior_deg", np.nan) for r in rows], label="knee interior")
    axes[0].plot(tt, [r.get("trunk_lean_deg", np.nan) for r in rows], label="trunk lean")
    axes[0].set_ylabel("angle (deg)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{name}  2D joint angles ({args.hand} hand)")
    axes[1].plot(tt, speed_smooth, color="purple")
    for p in top:
        axes[1].axvline(rows[p]["time_s"], color="red", linestyle="--", alpha=0.7)
    axes[1].set_ylabel("wrist speed (px/s)")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title("wrist speed (red dashed = detected stroke moments)")
    plt.tight_layout()
    plot_path = os.path.join(out_dir, f"{name}_curves.png")
    plt.savefig(plot_path, dpi=120)
    plt.close()

    # 关键帧
    saved = []
    for rank, p in enumerate(sorted(top), 1):
        fi = rows[p]["frame"]
        if fi not in frames_cache:
            continue
        frame, kpts, kscores = frames_cache[fi]
        img = draw_skeleton(frame.copy(), kpts, kscores)
        el = rows[p].get("elbow_interior_deg", np.nan)
        label = f"t={rows[p]['time_s']:.2f}s elbow={el:.0f}deg" if not np.isnan(el) \
            else f"t={rows[p]['time_s']:.2f}s"
        cv2.putText(img, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        kf = os.path.join(out_dir, f"{name}_keyframe{rank}_f{fi}.jpg")
        cv2.imwrite(kf, img)
        saved.append(kf)

    print("\n=== 输出 ===")
    print(f"  角度数据 : {csv_path}")
    print(f"  曲线图   : {plot_path}")
    for kf in saved:
        print(f"  关键帧   : {kf}")
    print(f"\n检测到 {len(top)} 个挥拍时刻(手腕速度峰值):")
    for p in sorted(top):
        r = rows[p]
        el = r.get("elbow_interior_deg", np.nan)
        el_txt = f", 肘内角 {el:.0f}°" if not np.isnan(el) else ""
        print(f"  t={r['time_s']:.2f}s (帧{r['frame']}), 腕速 {r['wrist_speed_px_s']:.0f}px/s{el_txt}")


if __name__ == "__main__":
    main()
