# -*- coding: utf-8 -*-
"""T3Set 考试第一步（本机）：按 IMU 挑击球 → 抽视频帧 → RTMW 2D 手点 → 居中裁剪手部。

输出：
  <out>/<round>/<stroke>_f%04d.jpg    （每帧一张，居中裁剪）
  <out>/meta.json                     （段/击球/帧号/手别/裁剪参数）
  <out>/rtmw/<round>/<stroke>.npz     （原始 2D 手点，留档）

用法：
  python analysis/hum43_t3s_crop.py --t3s <DATA_ROOT>/_wb_040/t3s --out <DATA_ROOT>/_wb_040/t3s/crops \
      --rounds anonymous_0021_pendulum_round_02 ... --strokes 3 --win 0.75 --fps 60
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

RTMW_DET = DATA_ROOT + "/_wb_040/_rtmw/yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"
RTMW_POSE = DATA_ROOT + "/_wb_040/_rtmw/end2end.onnx"


def sec(s):
    if " " in s:                      # "2024:12:19 10:16:23.000" → 取时分秒
        s = s.split(" ")[-1]
    h, m, rest = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t3s", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", nargs="+", required=True)
    ap.add_argument("--strokes", type=int, default=3)
    ap.add_argument("--win", type=float, default=0.75)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--side-factor", type=float, default=2.4)
    ap.add_argument("--force-k", type=int, default=None, help="强制手别（0左/1右），不给就按运动量自动判")
    a = ap.parse_args()

    os.environ.setdefault("TORCH_HOME", DATA_ROOT + "/_wb_040\_rtmw\cache")
    import cv2
    from rtmlib import Wholebody
    model = Wholebody(det=RTMW_DET, pose=RTMW_POSE, det_input_size=(640, 640),
                      pose_input_size=(288, 384), mode="performance",
                      backend="onnxruntime", device="cpu")
    os.makedirs(a.out, exist_ok=True)
    meta = []
    for rnd in a.rounds:
        rdir = os.path.join(a.t3s, "rounds", rnd)
        aj = json.load(open(os.path.join(rdir, "sensor", "aligned.json"), encoding="utf-8"))
        vids = glob.glob(os.path.join(a.t3s, "videos", rnd + ".mkv"))
        if not vids:
            print("缺视频，跳过", rnd); continue
        cap = cv2.VideoCapture(vids[0])
        fps = cap.get(cv2.CAP_PROP_FPS) or a.fps
        nf = int(cap.get(cap.get(cv2.CAP_PROP_FRAME_COUNT) if False else cv2.CAP_PROP_FRAME_COUNT))
        # 按击球峰值挑最猛的几拍
        ranks = []
        for i, s in enumerate(aj):
            pm = s.get("PeakMoment", {})
            w = float(np.linalg.norm([pm.get(k, 0) for k in ("agl_speed_x", "agl_speed_y", "agl_speed_z")]))
            ranks.append((w, i))
        ranks.sort(reverse=True)
        picks = [i for _, i in ranks[: a.strokes]]
        print("%-34s fps=%.1f 帧=%d 取击球 %s" % (rnd, fps, nf, picks))
        for si in picks:
            s = aj[si]
            t_video0 = sec(s["start_time_video"])
            t_hit = sec(s["stroke_time_on_imu"])
            # 视频帧时间 = start_time_video + idx/fps；IMU 与视频同一墙钟
            f0 = int(round((t_hit - t_video0 - a.win) * fps))
            f1 = int(round((t_hit - t_video0 + a.win) * fps))
            f0, f1 = max(0, f0), min(nf - 1, f1)
            seg = "%s_s%02d" % (rnd, si)
            sdir = os.path.join(a.out, seg)
            os.makedirs(sdir, exist_ok=True)
            # 第一遍：抽帧 + RTMW（先不裁），把整段的 2D 手点收齐
            pts_all, conf_all, frames_all = [], [], []
            for fi in range(f0, f1 + 1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, img = cap.read()
                if not ok:
                    continue
                kp, sc = model(img)
                k = np.asarray(kp, float); c = np.asarray(sc, float)
                if k.ndim == 3:
                    k = k[0]; c = c[0]
                P = np.stack([k[91:112], k[112:133]])            # (2,21,2) 左/右
                C = np.stack([c[91:112], c[112:133]])
                C = 1.0 / (1.0 + np.exp(-C))                     # SIMCC → 0~1
                pts_all.append(P); conf_all.append(C); frames_all.append(fi)
            P_all = np.asarray(pts_all, float); C_all = np.asarray(conf_all, float)
            if len(P_all) < 10:
                print("  %s 帧太少，跳过" % seg); continue
            # 用「整段手腕运动量」定打球的是一只哪只手（逐帧按置信度选会左右乱跳）
            mot = []
            for kk in (0, 1):
                w = P_all[:, kk, 0, :]
                d = np.linalg.norm(np.diff(w, axis=0), axis=-1)
                ok = np.isfinite(d)
                mot.append(float(np.percentile(d[ok], 95)) if ok.any() else 0.0)   # 用 p95：挥拍峰值能把手分开
            k_best = int(np.argmax(mot)) if a.force_k is None else int(a.force_k)
            # 第二遍：按固定手别裁（居中、2.4×包围盒长边、出界反射补）
            for t_i, fi in enumerate(frames_all):
                P = P_all[t_i, k_best]; C = C_all[t_i, k_best]
                m = np.isfinite(P).all(axis=-1) & (C > 0.3)
                if m.sum() < 4:
                    continue
                p = P[m]
                cx, cy = float(p[:, 0].mean()), float(p[:, 1].mean())
                side = float(np.clip(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) * a.side_factor, 60, 620))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, img = cap.read()
                if not ok:
                    continue
                h, w = img.shape[:2]
                half = side / 2
                x0, y0 = int(round(cx - half)), int(round(cy - half))
                x1, y1 = int(round(cx + half)), int(round(cy + half))
                pl, pt = max(0, -x0), max(0, -y0)
                pr, pb = max(0, x1 - w), max(0, y1 - h)
                crop_img = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else img
                crop = crop_img[y0 + pt:y1 + pt, x0 + pl:x1 + pl]
                if crop.size == 0:
                    continue
                fn = "%s_f%04d_k%d.jpg" % (seg, fi, k_best)
                cv2.imwrite(os.path.join(sdir, fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                meta.append({"round": rnd, "stroke": si, "frame": fi, "k": k_best,
                             "file": fn, "dir": seg, "motion": mot,
                             "t_video": round(fi / fps, 4), "win": a.win})
            print("   %s 打球手=%s（运动量p95 左 %.1f / 右 %.1f px/帧）" % (
                seg, "右" if k_best == 1 else "左", mot[0], mot[1]))
            np.savez_compressed(os.path.join(a.out, "rtmw_%s.npz" % seg),
                                pts=np.asarray(pts_all), conf=np.asarray(conf_all),
                                frames=np.arange(f0, f1 + 1), fps=np.float32(fps))
        cap.release()
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8"))
    print("CROP_OK 共 %d 张，meta 写好" % len(meta))


if __name__ == "__main__":
    main()
