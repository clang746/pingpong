#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步 G 档批量（G2）：读 F 档结果 → 先定脚、再定胯、最后解膝 → 出 G 档。

输入：`E:\\pingpong_data\\_wb_040\\npz\\F_hum40_*.npz`（只读）
输出：`E:\\pingpong_data\\_wb_040\\npz\\G_hum40_*.npz`
      `E:\\pingpong_data\\_wb_040\\G指标.csv`
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

import hum40_contact as C
import hum40_smooth as S

PNP = r"E:\pingpong_data\_wb_011\session_pnp.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"E:\pingpong_data\_wb_040\npz")
    ap.add_argument("--csv", default=r"E:\pingpong_data\_wb_040\G指标.csv")
    ap.add_argument("--out-tag", default="G")
    a = ap.parse_args()
    cfg = C.load_cfg()
    pnp = json.load(open(PNP, encoding="utf-8"))

    rows = []
    print("%-4s %-12s %5s %17s %17s %7s %7s %5s %s" % (
        "vid", "区段", "轮数", "踝跳 中位/p95/max", "踝跳 后 中位/p95/max",
        "脚滑", "骨长mm", "脏帧", "胯移cm"))
    for p in sorted(glob.glob(os.path.join(a.dir, "F_hum40_*.npz"))):
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        F = st["F"]
        key = C.session_frame_key(st)
        if key not in pnp:
            continue
        kp = np.asarray(d["kp2d"], np.float64)
        s = pnp[key]
        R = np.asarray(s["R"])
        t = np.asarray(s["t"]).reshape(3)
        Xw = C.cam_to_world(np.asarray(d["joints_cam"], np.float64), R, t)
        gz = float(F["ground_z"])
        ah = np.array(F["diag"]["a_h_cm"]) / 100.0
        if "planted" in d.files:
            planted = np.asarray(d["planted"], bool)   # F 直接落的掩码（构造精确）
        else:
            planted = np.abs(Xw[:, [C.L_AN, C.R_AN], 2] - gz - ah[None, :]) < 5e-4

        Y, info = S.smooth(Xw, kp, cfg, planted=planted, ground_z=gz, a_h=ah,
                           height=float(st.get("height") or 720))
        Yc = C.world_to_cam(Y, R, t)
        st2 = dict(st)
        st2["G"] = {"cfg": "analysis/hum40_cfg.json#smooth", "diag": info, "input": "F"}
        name = "G_hum40_v%s_%s_%s" % (st.get("video_id"), st.get("start"), st.get("end"))
        np.savez_compressed(
            os.path.join(a.dir, name + ".npz"),
            frames=np.asarray(d["frames"]), t=np.asarray(d["t"]), fps=np.float64(d["fps"]),
            joints_cam=Yc.astype(np.float32), kp2d=kp.astype(np.float32),
            bbx_xyxy=np.asarray(d["bbx_xyxy"]), track_id=np.int64(d["track_id"]),
            method=np.str_("G_hum40_smooth"), settings=json.dumps(st2, ensure_ascii=False))

        jb, ja = info["jump_before"], info["jump_after"]
        rows.append({
            "file": name + ".npz", "video_id": st.get("video_id"),
            "start": st.get("start"), "end": st.get("end"), "frames": len(Y),
            "rounds": info["rounds"],
            "ankle_p50_before": jb["foot"][0], "ankle_p95_before": jb["foot"][1],
            "ankle_max_before": jb["foot"][2],
            "ankle_p50_after": ja["foot"][0], "ankle_p95_after": ja["foot"][1],
            "ankle_max_after": ja["foot"][2],
            "knee_p95_before": jb["knee"][1], "knee_p95_after": ja["knee"][1],
            "all_p95_before": jb["all"][1], "all_p95_after": ja["all"][1],
            "all_max_before": jb["all"][2], "all_max_after": ja["all"][2],
            "bone_err_mm": info["bone_err_mm_max"],
            "foot_slip_cm": info["foot_slip_max_cm"],
            "ankle_below_floor_cm": info["ankle_below_floor_cm"],
            "root_move_p50": info["root_move_cm"][0], "root_move_max": info["root_move_cm"][1],
            "root_cap_hit": info["root_cap_hit"],
            "unreachable": info["unreachable_frames"],
            "ankle_pull_cm": info["ankle_pull_max_cm"],
            "ankle_max_clean_cm": info["ankle_max_clean_cm"],
            "all_p95_clean_before": info["all_p95_clean_before"],
            "all_p95_clean_after": info["all_p95_clean_after"],
            "at_vmax_pct": info["at_vmax_ratio"],
            "frozen_runs": "/".join(str(v) for v in info["frozen_runs"]),
            "kept_runs": "/".join(str(v) for v in info["kept_runs"]),
            "deflicker_flips": info["deflicker_flips"],
            "dirty_frames": info["dirty_frames"], "segments": info["dirty_segments"],
        })
        print("%-4s %-12s %5d %6.2f/%6.2f/%6.2f %6.2f/%6.2f/%6.2f %7.4f %7.4f %5d %5.1f" % (
            st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")),
            info["rounds"], jb["foot"][0], jb["foot"][1], jb["foot"][2],
            ja["foot"][0], ja["foot"][1], ja["foot"][2],
            info["foot_slip_max_cm"], info["bone_err_mm_max"],
            info["dirty_frames"], info["root_move_cm"][1]))

    if rows:
        cols = list(rows[0].keys())
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print("\n%d 段；CSV %s" % (len(rows), a.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
