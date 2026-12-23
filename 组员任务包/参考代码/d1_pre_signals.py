# -*- coding: utf-8 -*-
"""d1 前置信号一键提取:对单个视频输出四份 JSON(镜头切点 / 相机漂移 / 质量分段 / 轨迹体检)。

## 判据出处(不重新发明,常量与判据照搬主线脚本)

  shots   <- analysis/shot_split.py          CUT_DIFF=0.45, MIN_SHOT_S=2.0, DECODE_STRIDE=2
  camera  <- analysis/camera_segments.py     STEP=5, SCALE=(480,270), STILL=0.25 px/帧, MIN_SEC=3.0
  quality <- analysis/video_quality_segments.py  15 秒/段, 踝置信>0.3 采样>=20, h/H>=0.30 判好,
                                             旋转: 包围盒高宽比中位 < 1.1 → 疑似转 90°
  tracks  <- analysis/check_tracking.py      JUMP_TORSO=1.0(躯干长), SCALE_JUMP=0.4, BAD_JUMPS=3

## 帧号约定(重要)

  - 帧号一律从 0 起(与 OpenCV 帧索引一致);
  - 所有区间都是 [start, end) 半开区间,end 不包含;
  - fps 与总帧数取自视频文件本身(cv2),keypoints.npz 里的 fps 仅用于交叉核对;
  - 段边界按真实帧号(帧率换算),不再沿用旧版"每 450 个采样当 15 秒"的假设
    (旧版假定 stride=1 且 30fps,采样 npz 里 stride 可能不为 1)。

## 依赖

  numpy, opencv-python;同目录需要 shot_split.py 和 video_io.py(只 import,不改它们)。
  不加载任何姿态模型 —— 质量分段与轨迹体检直接读已有的 *_keypoints.npz / *_persons.npz。

## 用法

  python d1_pre_signals.py <视频1.mp4> [视频2.mp4 ...] [--npz-dir 目录] [--out-dir 目录]

  --npz-dir   去哪找 <视频名>_keypoints.npz / <视频名>_persons.npz(缺省与视频同目录)。
              找不到 npz 时 quality/tracks 两份会标注 skipped,shots/camera 照常输出。
  --out-dir   JSON 输出目录(缺省 <视频名>_signals/)。
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shot_split import detect_shots  # noqa: E402  复用主线帧差切点逻辑,常量不复制

# ---- camera(照搬 camera_segments.py) ----
CAM_STEP = 5               # 每 5 帧采一次
CAM_SCALE = (480, 270)
CAM_STILL = 0.25           # px/帧(缩略图尺度),≤ 此值算静止
CAM_MIN_SEC = 3.0          # 连续静止 ≥3 秒才算可用片段

# ---- quality(照搬 video_quality_segments.py;SEG 用真实帧率换算) ----
QUAL_SEC = 15.0            # 每段秒数
QUAL_MIN_SAMPLES = 20      # 段内踝点可信采样数下限
QUAL_H_RATIO = 0.30        # 人高(鼻-踝中垂距)/画面高 ≥ 0.30 判"好"
ROT_ASPECT = 1.1           # 包围盒高宽比中位 < 1.1 → 疑似转了 90°
ROT_SAMPLE_EVERY = 15      # 旋转判定每 15 个采样算一次

# ---- tracks(照搬 check_tracking.py) ----
JUMP_TORSO = 1.0           # 一帧内髋中点挪动超过这么多个躯干长 = 疑似换人
SCALE_JUMP = 0.4           # 躯干长突变超过这个比例 = 疑似换人
BAD_JUMPS = 3              # 跳变这么多次以上 = 严重

# Halpe26 编号(与 analyze_reference_video.KP 一致)
NOSE, LSH, RSH, LWR, RWR = 0, 5, 6, 9, 10
LHIP, RHIP, LANK, RANK = 11, 12, 15, 16


def video_meta(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def sig_shots(path, fps, n):
    """硬切点。直接复用 shot_split.detect_shots(内部也用 open_video 转正)。"""
    shots, sfps, stotal = detect_shots(path)
    return {
        "signal": "shot_split.detect_shots",
        "params": {"cut_diff": 0.45, "min_shot_s": 2.0, "decode_stride": 2},
        "video_fps": fps, "total_frames": n,
        "n_shots": len(shots),
        "shots_frame": [[int(a), int(b)] for a, b in shots],  # [start, end) 帧
        "note": "区间 [start,end) 半开;短于 2s 的镜头已按 MIN_SHOT_S 丢弃",
    }


def sig_camera(path, fps, n):
    """相机漂移/静止区间。逐 CAM_STEP 帧相位相关,480x270 缩略图。"""
    cap = cv2.VideoCapture(path)
    win = cv2.createHanningWindow(CAM_SCALE, cv2.CV_32F)
    prev = None
    mags, responses, at = [], [], []
    i = 0
    while i < n:
        if not cap.grab():
            break
        if i % CAM_STEP == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), CAM_SCALE)
            g = cv2.GaussianBlur(g, (5, 5), 0)
            if prev is not None:
                (dx, dy), resp = cv2.phaseCorrelate(np.float32(prev), np.float32(g), win)
                mags.append(float(np.hypot(dx, dy) / CAM_STEP))
                responses.append(float(resp))
                at.append(i)
            prev = g
        i += 1
    cap.release()
    if not mags:
        return {"signal": "phaseCorrelate", "skipped": "无可用帧", "video_fps": fps,
                "total_frames": n, "still_ranges_frame": [], "mags": [], "responses": []}
    m = np.array(mags)
    still = m <= CAM_STILL
    # 全部连续静止段(≥ CAM_MIN_SEC 秒),[start_frame, end_frame) 半开
    seg_sec = CAM_STEP / fps
    ranges, run = [], 0
    for j, s in enumerate(still):
        if s:
            run += 1
        else:
            if run and run * seg_sec >= CAM_MIN_SEC:
                ranges.append([int(at[j - run]), int(at[j])])
            run = 0
    if run and run * seg_sec >= CAM_MIN_SEC:
        ranges.append([int(at[len(still) - run]), int(n)])
    return {
        "signal": "camera phaseCorrelate (camera_segments.py 判据)",
        "params": {"step": CAM_STEP, "scale": list(CAM_SCALE),
                   "still_px_per_frame": CAM_STILL, "min_still_sec": CAM_MIN_SEC},
        "video_fps": fps, "total_frames": n,
        "median_px_per_frame": round(float(np.median(m)), 4),
        "still_ratio": round(float(still.mean()), 3),
        "still_ranges_frame": ranges,          # 连续静止 ≥3s 的区间,[start,end)
        "response_note": "response 为相位相关响应值(0~1),原版未标定阈值,仅供参考:"
                         "手持摇镜主要是平移;画面旋转/特效会让响应值整体掉",
        "sample_frames": at,                   # 每个采样对应的帧号(前一个采样帧)
        "mags": [round(x, 3) for x in mags],   # px/帧,与 sample_frames 一一对应
        "responses": [round(x, 3) for x in responses],
    }


def _load_npz(path_stem, npz_dir):
    kp_p = os.path.join(npz_dir, path_stem + "_keypoints.npz")
    pp = os.path.join(npz_dir, path_stem + "_persons.npz")
    kp = np.load(kp_p) if os.path.exists(kp_p) else None
    pp = np.load(pp) if os.path.exists(pp) else None
    return kp, pp


def sig_quality(kp, fps, n, w, h):
    """质量分段 + 旋转判定。判据照搬 video_quality_segments.py,段边界按真实帧号。"""
    kpts, sc = kp["kpts"], kp["scores"]
    samp_frames = kp["frames"].astype(int)
    npz_fps = float(kp["fps"])
    seg_frames = max(1, int(round(QUAL_SEC * fps)))   # 15 秒的真实帧数
    # 旋转:包围盒高宽比(原版逻辑)
    aspects = []
    for i in range(0, len(kpts), ROT_SAMPLE_EVERY):
        ok = sc[i] > 0.3
        if ok.sum() < 6:
            continue
        xs, ys = kpts[i][ok, 0], kpts[i][ok, 1]
        bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
        if bw > 20 and bh > 20:
            aspects.append(bh / bw)
    rot = "疑似转90" if aspects and float(np.median(aspects)) < ROT_ASPECT else "正常"
    # 分段:按采样帧号落进 15 秒的真实帧区间
    segs = []
    seg_id = 0
    while True:
        a_f, b_f = seg_id * seg_frames, (seg_id + 1) * seg_frames
        idx = [i for i in range(len(kpts))
               if a_f <= samp_frames[i] < b_f and sc[i][LANK] > 0.3 and sc[i][RANK] > 0.3]
        if not idx and a_f >= n:
            break
        entry = {"seg": seg_id, "start_frame": int(a_f), "end_frame": int(min(b_f, n)),
                 "start_sec": round(a_f / fps, 1), "n_ankle_ok": len(idx)}
        if len(idx) >= QUAL_MIN_SAMPLES:
            P = np.array([(kpts[i][LANK] + kpts[i][RANK]) / 2.0 for i in idx])
            span = float(np.max(np.linalg.norm(P[:, None] - P[None], axis=2))) / w
            hh = [abs(kpts[i][NOSE][1] - float(np.mean([kpts[i][LANK][1], kpts[i][RANK][1]])))
                  for i in idx if sc[i][NOSE] > 0.3]
            h_ratio = float(np.median(hh)) / h if hh else 0.0
            entry.update({"span_over_W": round(span, 3),
                          "person_h_over_H": round(h_ratio, 3),
                          "good": bool(h_ratio >= QUAL_H_RATIO),
                          "why": "人高占比达标" if h_ratio >= QUAL_H_RATIO
                          else "人高占比不足(<0.30,人太小/太远)"})
        else:
            entry.update({"good": None, "why": "踝点可信采样不足(<%d),不判" % QUAL_MIN_SAMPLES})
        segs.append(entry)
        if a_f >= n:
            break
        seg_id += 1
    good = [s for s in segs if s.get("good")]
    return {
        "signal": "video_quality_segments 判据(段边界按真实帧号,不再按采样索引)",
        "params": {"seg_seconds": QUAL_SEC, "min_ankle_samples": QUAL_MIN_SAMPLES,
                   "good_h_over_H": QUAL_H_RATIO, "rot_aspect": ROT_ASPECT},
        "video_fps": fps, "npz_fps": npz_fps, "total_frames": n,
        "frame_size": [w, h],
        "n_keypoint_samples": len(kpts),
        "rotation_check": {"median_aspect": round(float(np.median(aspects)), 2) if aspects else None,
                           "verdict": rot,
                           "note": "高宽比 <1.1 疑似内容转了 90°(任务-011 判据);"
                                   "只判『转没转』,往哪边转用骨架头脚语义另判"},
        "segs": segs,
        "good_segs": len(good), "total_segs": len(segs),
        "first_good_frame": good[0]["start_frame"] if good else None,
    }


def sig_tracks(pp, fps, n):
    """轨迹体检。对 persons.npz 每条轨迹跑 check_tracking 同判据。"""
    if pp is None:
        return {"signal": "check_tracking 判据", "skipped": "无 *_persons.npz"}
    n_tracks = int(pp["n_tracks"])
    tracks = []
    for t in range(n_tracks):
        tid = int(pp["ids"][t]) if "ids" in pp else t
        # 键名按原轨迹号存(multi_person.save 用 tid),编号可能不连续(断轨重开后跳号)
        kp = pp["kp_%d" % tid].astype(float)    # [N,26,2] 采样帧的关节
        sc = pp["sc_%d" % tid].astype(float)
        fr = pp["fr_%d" % tid].astype(int)      # 采样帧号
        ok = sc > 0.3
        sel_ok = ok[:, [LSH, RSH, LHIP, RHIP]].all(axis=1)
        if sel_ok.sum() < 10:
            tracks.append({"track_id": tid, "n_samples": len(fr), "level": "样本不足",
                           "jump_times_sec": []})
            continue
        hip = (kp[:, LHIP, :] + kp[:, RHIP, :]) / 2.0
        sh = (kp[:, LSH, :] + kp[:, RSH, :]) / 2.0
        torso = np.linalg.norm(sh - hip, axis=1)
        med = float(np.nanmedian(torso))
        if not np.isfinite(med) or med <= 1:
            tracks.append({"track_id": tid, "n_samples": len(fr), "level": "躯干长无效",
                           "jump_times_sec": []})
            continue
        fi = np.where(sel_ok)[0]
        step = np.linalg.norm(np.diff(hip[fi], axis=0), axis=1) / med
        tj = np.abs(np.diff(torso[fi])) / med
        n_jump = int((step > JUMP_TORSO).sum())
        n_scale = int((tj > SCALE_JUMP).sum())
        mx = float(np.nanmax(step)) if step.size else 0.0
        if n_jump >= BAD_JUMPS or mx > 5:
            level = "严重"
        elif n_jump or mx > 1.0 or n_scale >= 3:
            level = "可疑"
        else:
            level = "干净"
        jt = [round(float(fr[fi[k + 1]]) / fps, 1) for k in np.where(step > JUMP_TORSO)[0]]
        tracks.append({"track_id": tid, "n_samples": int(sel_ok.sum()),
                       "frame_range": [int(fr[fi[0]]), int(fr[fi[-1]]) + 1],
                       "jumps": n_jump, "max_jump_torso": round(mx, 2),
                       "scale_jumps": n_scale, "level": level,
                       "jump_times_sec": jt[:10]})
    bad = [t for t in tracks if t.get("level") == "严重"]
    return {
        "signal": "check_tracking 判据(JUMP_TORSO=1.0 躯干长, SCALE_JUMP=0.4, BAD_JUMPS=3)",
        "video_fps": fps, "total_frames": n,
        "n_tracks": n_tracks,
        "tracks": tracks,
        "summary": {"严重": len(bad),
                    "可疑": sum(1 for t in tracks if t.get("level") == "可疑"),
                    "干净": sum(1 for t in tracks if t.get("level") == "干净")},
        "note": "等级『严重/可疑』的轨迹:下游不要裸信 track_id,受影响拍剔除或降权;"
                "ID 断裂重开是正常现象,先体检/合并再消费",
    }


def main():
    ap = argparse.ArgumentParser(description="d1 前置信号一键提取(shots/camera/quality/tracks)")
    ap.add_argument("videos", nargs="+", help="视频路径(可多个)")
    ap.add_argument("--npz-dir", default=None, help="<名>_keypoints.npz/_persons.npz 所在目录")
    ap.add_argument("--out-dir", default=None, help="JSON 输出目录")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    for vid in args.videos:
        stem = os.path.splitext(os.path.basename(vid))[0]
        meta = video_meta(vid)
        if meta is None:
            print("打不开视频,跳过:", vid)
            continue
        fps, n = meta
        npz_dir = args.npz_dir or os.path.dirname(os.path.abspath(vid))
        out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(vid)),
                                               stem + "_signals")
        os.makedirs(out_dir, exist_ok=True)
        kp, pp = _load_npz(stem, npz_dir)
        cap = cv2.VideoCapture(vid)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        cap.release()
        pieces = {
            "video": os.path.abspath(vid),
            "stem": stem,
            "fps": fps, "total_frames": n, "frame_size": [w, h],
            "frame_convention": "帧号从 0 起;所有区间 [start,end) 半开,end 不包含",
        }
        out_files = {}
        pieces["shots"] = sig_shots(vid, fps, n)
        pieces["camera"] = sig_camera(vid, fps, n)
        pieces["quality"] = (sig_quality(kp, fps, n, w, h) if kp is not None
                             else {"skipped": "未找到 %s_keypoints.npz(先跑 analyze_reference_video.py)"
                                   % stem})
        pieces["tracks"] = sig_tracks(pp, fps, n) if pp is not None \
            else {"skipped": "未找到 %s_persons.npz(先跑 multi_person.save)" % stem}
        out_p = os.path.join(out_dir, stem + "_d1_signals.json")
        json.dump(pieces, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        out_files["signals"] = out_p
        q = pieces["quality"]
        t = pieces["tracks"]
        print("%-12s fps=%.2f %d 帧 | 镜头 %d 个 | 静止占比 %s | 旋转:%s | 好段 %s/%s | 轨迹 %s"
              % (stem, fps, n, pieces["shots"]["n_shots"],
                 pieces["camera"].get("still_ratio", "-"),
                 q.get("rotation_check", {}).get("verdict", "-") if isinstance(q, dict) else "-",
                 q.get("good_segs", "-") if isinstance(q, dict) else "-",
                 q.get("total_segs", "-") if isinstance(q, dict) else "-",
                 t.get("summary", "-") if isinstance(t, dict) else "-"))
        print("  输出:", out_p)


if __name__ == "__main__":
    main()
