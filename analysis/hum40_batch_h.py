#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 H 档批量：F → 置信度加权 + 生物力学约束的整段拟合 → H。

输入：`E://pingpong_data//_wb_040//npz//F_hum40_*.npz`
输出：`E://pingpong_data//_wb_040//npz//H_hum40_*.npz`、`_wb_040\\H指标.csv`
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

import hum40_contact as C
import hum40_fit as F
import hum40_smooth as S

PNP = r"E:/pingpong_data/_wb_011/session_pnp.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"E:/pingpong_data/_wb_040/npz")
    ap.add_argument("--csv", default=r"E:/pingpong_data/_wb_040/H指标.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--one", default="", help="只处理名字里含这个串的片段（逐段独立进程，省内存）")
    ap.add_argument("--pnp", default=PNP)
    a = ap.parse_args()
    cfg = C.load_cfg()
    pnp = json.load(open(a.pnp, encoding="utf-8"))

    rows = []
    print("%-4s %-12s %5s %5s %7s %7s %7s %6s %8s %8s" % (
        "vid", "区段", "帧", "轮", "腿骨mm", "反关节", "穿地", "膝min", "踝p95前", "踝p95后"))
    files = sorted(glob.glob(os.path.join(a.dir, "F_hum40_*.npz")))
    if a.one:
        files = [p for p in files if a.one in os.path.basename(p)]
    if a.limit:
        files = files[:a.limit]
    for p in files:
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        if C.session_frame_key(st) not in pnp:
            continue
        Fd = st["F"]
        s = pnp[C.session_frame_key(st)]
        R = np.asarray(s["R"])
        t = np.asarray(s["t"]).reshape(3)
        Xw = C.cam_to_world(np.asarray(d["joints_cam"], np.float64), R, t)
        kp = np.asarray(d["kp2d"], np.float64)
        gz = float(Fd["ground_z"])
        ah = np.array(Fd["diag"]["a_h_cm"]) / 100.0
        hw = (int(st["height"]), int(st["width"]))
        # 着地掩码必须先去闪烁再用：F 的抬脚阈值卡在 6 cm，会在阈值附近来回跳，
        # 出现「抬起 1 帧又落地」。直接把原始掩码喂进等式约束，等于每跳一次就把脚拽一下。
        pl = np.asarray(d["planted"], bool)
        pl = np.stack([S.deflicker(pl[:, k], cfg["smooth"]["deadband_run"],
                                   pos=Xw[:, C.L_AN if k == 0 else C.R_AN, :2],
                                   max_jump_cm=cfg["smooth"]["deadband_jump_cm"])
                       for k in range(2)], axis=1)
        t0 = time.time()
        Y, info = F.fit(Xw, kp, s, cfg, planted=pl, ground_z=gz, a_h=ah, image_hw=hw)
        Yc = C.world_to_cam(Y, R, t)
        st2 = dict(st)
        st2["H"] = {"cfg": "analysis/hum40_cfg.json#fit", "diag": info, "input": "F",
                    "planted_used": pl.astype(np.uint8).tolist()}
        name = "H_hum40_v%s_%s_%s" % (st.get("video_id"), st.get("start"), st.get("end"))
        np.savez_compressed(
            os.path.join(a.dir, name + ".npz"),
            frames=np.asarray(d["frames"]), t=np.asarray(d["t"]), fps=np.float64(d["fps"]),
            planted=np.asarray(d["planted"]),
            joints_cam=Yc.astype(np.float32), kp2d=kp.astype(np.float32),
            bbx_xyxy=np.asarray(d["bbx_xyxy"]), track_id=np.int64(d["track_id"]),
            method=np.str_("H_hum40_fit"), settings=json.dumps(st2, ensure_ascii=False))

        jb, ja = info["jump_before"]["foot"], info["jump_after"]["foot"]
        rows.append({
            "file": name + ".npz", "video_id": st.get("video_id"),
            "start": st.get("start"), "end": st.get("end"), "frames": len(Y),
            "seconds": round(time.time() - t0, 1), "rounds": info["rounds"],
            "bone_leg_mm": info["bone_err_mm_max"], "bone_all_mm": info["bone_err_all_mm"],
            "limit_viol": info["limit_violations"], "bend_viol": info["bend_violations"],
            "below_floor": info["below_floor"],
            "knee_min": info["knee_min_deg"], "knee_p50": info["knee_p50_deg"],
            "reproj_px": info["reproj_med_px"],
            "move_p50": info["move_p50_cm"], "move_max": info["move_max_cm"],
            "ankle_p95_before": jb[1], "ankle_p95_after": ja[1],
            "ankle_max_before": jb[2], "ankle_max_after": ja[2],
            "all_p95_before": info["jump_before"]["all"][1],
            "all_p95_after": info["jump_after"]["all"][1],
            "all_p95_clean_before": info.get("all_p95_clean_before"),
            "all_p95_clean_after": info.get("all_p95_clean_after"),
            "ankle_max_clean_before": info.get("ankle_max_clean_before"),
            "ankle_max_clean_after": info.get("ankle_max_clean_after"),
            "dirty_frames": info.get("dirty_frames"),
            "angvel_max_before": info["angvel_before"][2],
            "angvel_max_after": info["angvel_after"][2],
        })
        print("%-4s %-12s %5d %5d %7.3f %7d %7d %6.1f %8.2f %8.2f" % (
            st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")), len(Y),
            info["rounds"], info["bone_err_mm_max"], info["bend_violations"],
            info["below_floor"], info["knee_min_deg"], jb[1], ja[1]))

    if rows:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\n%d 段；CSV %s" % (len(rows), a.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
