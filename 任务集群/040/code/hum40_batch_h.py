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
        # 任务-049（11-16）：**新场次 plane_fit 把"地面"拟到了台面高度**——
        # 实测 v29/v30 存档 ground_z=+0.0076（台面 z=0 附近）、v57=-0.068，
        # 而真地面在台面下方 ≈0.76 m（球台高度）。H 拿它钉脚 = 把脚钉上台面：
        # 踝被上拉 ~0.64 m，0.84 m 的腿塞进几厘米 → 膝整条折到 30° 下限
        # （髋踝距 0.64→0.28 m，这就是页面上"F 正确、H 折腿"的根因）。
        # 物理校验：台面 z=0，地面必须在台面下方 0.5–1.0 m；不在就退回标定值 -0.76
        # （旧 13 段 pnp 口径，v66 用它膝角 109° 正常）。正本清源要修 batch_f 的
        # plane_fit 拟合对象，这里先做 H 端的保底。
        if not (-1.0 <= gz <= -0.5):
            print("  地面 gz=%.3f m 不在台面下方合理区间（台面 z=0），退回标定值 -0.76"
                  % gz)
            gz = -0.76
        ah = np.array(Fd["diag"]["a_h_cm"]) / 100.0
        hw = (int(st["height"]), int(st["width"]))
        # 着地掩码必须先去闪烁再用：F 的抬脚阈值卡在 6 cm，会在阈值附近来回跳，
        # 出现「抬起 1 帧又落地」。直接把原始掩码喂进等式约束，等于每跳一次就把脚拽一下。
        pl = np.asarray(d["planted"], bool)
        pl = np.stack([S.deflicker(pl[:, k], cfg["smooth"]["deadband_run"],
                                   pos=Xw[:, C.L_AN if k == 0 else C.R_AN, :2],
                                   max_jump_cm=cfg["smooth"]["deadband_jump_cm"])
                       for k in range(2)], axis=1)
        # 任务-049（用户 11-15 定）：**脚被拍到时不再把脚钉地板**。
        # 依据：旧 13 段腿基本没拍到（腿部 2D conf≈0.36、踝 0.20），2D 项对腿几乎不起作用，
        # 「钉地等式」说了算，腿其实是比例猜出来的——所以旧结果看起来没毛病；
        # 新场次腿真被拍到（conf≈0.72），2D 说腿直、钉地说脚贴地，两約束矛盾时 H 把膝折到下限
        # （实测 v29 膝角 M2 111° → F 86° → H 34°，v66 同链路 132/116/109）。
        # 规则：哪条腿看得清，哪条腿就不钉——等式退回「只罚穿地」的单边约束，位置交给观测。
        # 阈值在 hum40_cfg.json#fit.leg_conf_seen，可调。
        thr = float(cfg["fit"].get("leg_conf_seen", 0.5))
        leg_conf = np.stack([kp[:, [11, 13, 15], 2].mean(1),
                             kp[:, [12, 14, 16], 2].mean(1)], axis=1)
        seen = leg_conf >= thr
        n_unpin = int((pl & seen).sum())
        if n_unpin:
            print("  腿部可见（conf>=%.2f）解除钉地 %d/%d 帧" % (thr, n_unpin, pl.size))
        pl = pl & ~seen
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
        # 任务-049 待办修复：--one 逐段模式原来用 "w" 整写，会把之前的行覆盖掉。
        # 改成读旧行合并追加（同键去重：后跑的覆盖同段旧行）。
        old, fields = [], None
        if os.path.exists(a.csv):
            with open(a.csv, encoding="utf-8-sig") as fh:
                rd = csv.DictReader(fh)
                fields = rd.fieldnames
                old = list(rd)
        key = lambda r: (r.get("video_id"), r.get("start"), r.get("end"))
        merged = {key(r): r for r in old}
        for r in rows:
            merged[key(r)] = r
        out_rows = list(merged.values())
        fn = list(fields or rows[0].keys())
        for r in rows:
            for k in r:
                if k not in fn:
                    fn.append(k)
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fn)
            w.writeheader()
            w.writerows(out_rows)
        print("\n%d 段（含历史 %d）；CSV %s" % (len(out_rows), len(old), a.csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
