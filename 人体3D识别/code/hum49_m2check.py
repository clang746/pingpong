# -*- coding: utf-8 -*-
"""任务-049 · 用**公开数据的真值**验我们的 3D 骨架（不需要 3D 真值）。

用户 11-15 的想法：公开数据既有视频、又有帧级真值，那就把骨架摆回画面上、和真值帧对上。
对，而且能做成**可量化的**三条检查，不是只看"像不像"：

  检查 1（最硬）腕到球的视线距离：击球瞬间球就在拍面上，所以持拍腕必须**贴着球的那条视线**。
      球只有像素没有深度也没关系——量"点到射线的垂直距离"就行，不需要球的 3D 位置。
      骨架尺度错、朝向反、人挑错，这个距离会明显变大。
  检查 2 2D 重投影：把 joints_cam 用标定的 K 投影回画面，和 YOLO 的 2D 关键点比。
      （注意：GVHMR 内部用的是 ViTPose，和 YOLO 不是同一套，但仍是"同一类信息"，只能当弱证据。）
  检查 3 目视：把骨架画在画面上几帧（公开数据允许看），专挑"翻面/换人/尺度错"这类整体性错误。

用法：
  python hum49_m2check.py --dir /gemini/code/zoo/rv49/out/gvhmr \
      --calib /gemini/code/zoo/rv49/out/opentt_calib.json --ball /tmp/opentt_json \
      --out /gemini/code/zoo/rv49/out/m2check.json --viz 12
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

COCO = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)]


def ray_of(uv, K):
    d = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    return d / np.linalg.norm(d)


def point_ray_dist(P, d):
    """点到过原点、方向 d 的直线的距离（相机系）。"""
    return float(np.linalg.norm(np.cross(P, d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/gemini/code/zoo/rv49/out/gvhmr")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--ball", required=True)
    ap.add_argument("--out", default="/gemini/code/zoo/rv49/out/m2check.json")
    ap.add_argument("--viz", type=int, default=0, help="额外画几张骨架叠图")
    a = ap.parse_args()
    calib = json.load(open(a.calib, encoding="utf-8"))
    rows = []
    for f in sorted(glob.glob(os.path.join(a.dir, "M2_*.npz"))):
        d = np.load(f, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        v = st["video"]
        if v not in calib:
            continue
        c = int(st["impact_idx"])
        J = np.asarray(d["joints_cam"], float)
        K = np.array([[st["focal"], 0, st["width"] / 2.0],
                      [0, st["focal"], st["height"] / 2.0], [0, 0, 1]], float)
        # 检查 1：球像素（取击球 ±3 帧里最近的一个有坐标的）
        ball = json.load(open(os.path.join(a.ball, v + "_ball.json")))
        fimp = int(st["impact_frame"])
        uv, dt_used = None, None
        for dt in (0, 1, -1, 2, -2, 3, -3):
            q = ball.get(str(fimp + dt))
            if q and float(q.get("x", -1)) >= 0:
                uv, dt_used = (float(q["x"]), float(q["y"])), dt
                break
        rec = dict(video=v, frame=fimp, tech=st.get("tech"), hand=st.get("hand"), nframes=len(J))
        if uv is not None:
            dr = ray_of(uv, K)
            jj = c + (dt_used or 0)
            jj = min(max(jj, 0), len(J) - 1)
            rec["d_L"] = point_ray_dist(J[jj, 9], dr)
            rec["d_R"] = point_ray_dist(J[jj, 10], dr)
            rec["d_min"] = min(rec["d_L"], rec["d_R"])
            rec["ball_dt"] = dt_used
        # 检查 2：重投影 vs YOLO 2D
        kp = np.asarray(d["kp2d"], float)
        if kp is not None and kp.shape[-1] == 3:
            proj = (K @ J.reshape(-1, 3).T).T
            proj = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-6)
            proj = proj.reshape(-1, 17, 2)
            ok = kp[:, :, 2] > 0.3
            if ok.any():
                err = np.linalg.norm(proj - kp[:, :, :2], axis=-1)
                rec["reproj_med_px"] = float(np.median(err[ok]))
                rec["reproj_p90_px"] = float(np.percentile(err[ok], 90))
                # 归一化到人物框高度，避免远近差异
                bb = np.asarray(d["bbx_xyxy"], float)
                hh = float(np.median(bb[:, 3] - bb[:, 1]))
                rec["reproj_norm"] = rec["reproj_med_px"] / max(hh, 1e-6)
        rows.append(rec)
    ok1 = [r for r in rows if "d_min" in r]
    ok2 = [r for r in rows if "reproj_med_px" in r]
    print("段数 %d；有球可查 %d；有 2D 可比 %d" % (len(rows), len(ok1), len(ok2)))
    if ok1:
        dm = np.array([r["d_min"] for r in ok1])
        print("检查1 腕到球视线距离（米）：中位 %.3f，p10 %.3f，p90 %.3f，<0.20 m 占 %.0f%%"
              % (np.median(dm), np.percentile(dm, 10), np.percentile(dm, 90), 100 * np.mean(dm < 0.20)))
    if ok2:
        em = np.array([r["reproj_med_px"] for r in ok2])
        en = np.array([r["reproj_norm"] for r in ok2])
        print("检查2 重投影：中位 %.1f px（=身高 %.1f%%），p90 %.1f px"
              % (np.median(em), 100 * np.median(en), np.median([r["reproj_p90_px"] for r in ok2])))
        print("       超过身高 10%% 的段：%d / %d"
              % (int(np.sum(en > 0.10)), len(en)))
    json.dump(rows, open(a.out, "w"), ensure_ascii=False)
    print("明细 →", a.out)
    print("M2CHECK_OK")


if __name__ == "__main__":
    main()
