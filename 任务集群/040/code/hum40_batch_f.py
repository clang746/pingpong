#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步补丁：对全部 17 段跑 F 档（按人体比例猜脚），出对照数字。

输入：`E:\\pingpong_data\\_wb_032\\npz\\v1_hum32_*.npz`（M2，只读）
输出：`E:\\pingpong_data\\_wb_040\\npz\\F_hum40_<片段>.npz`
      `E:\\pingpong_data\\_wb_040\\F指标.csv`

顺带做两件校验（这两件才是「这方法靠不靠谱」的证据）：
  1) 比例 r：用 4 段下肢可见素材（v21）实测 L2/L1。
  2) 「脚在膝下方」这个先验偏多少：v21 的踝是真的，可直接量小腿相对竖直的夹角。

用法：
  python analysis/hum40_batch_f.py --only 21 --verbose
  python analysis/hum40_batch_f.py
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

import hum40_contact as C
import hum40_anthro as A
import hum40_pin as P

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = r"E:\pingpong_data\_wb_032\npz"
DEFAULT_OUT = r"E:\pingpong_data\_wb_040\npz"
DEFAULT_CSV = r"E:\pingpong_data\_wb_040\F指标.csv"
PNP = r"E:\pingpong_data\_wb_011\session_pnp.json"


def gather(src):
    out = []
    for p in sorted(glob.glob(os.path.join(src, "v1_hum32_*.npz"))):
        b = os.path.basename(p)
        if "wrist" in b or "_M3_" in b:
            continue
        d = np.load(p, allow_pickle=True)
        if "joints_cam" not in d.files:
            continue
        st = json.loads(str(d["settings"])) if "settings" in d.files else {}
        out.append((p, st, np.asarray(d["joints_cam"], np.float64),
                    np.asarray(d["kp2d"], np.float64), float(d["fps"]),
                    np.asarray(d["bbx_xyxy"], np.float64) if "bbx_xyxy" in d.files else None,
                    int(d["track_id"]) if "track_id" in d.files else None))
    return out


def shin_tilt_deg(Xw):
    """踝相对膝的方向与「竖直向下」的夹角（度）。用真实可见的踝才算得准。"""
    v = Xw[:, [C.L_AN, C.R_AN], :] - Xw[:, [C.L_KN, C.R_KN], :]
    n = np.linalg.norm(v, axis=2)
    up = np.array([0.0, 0.0, -1.0])
    cosang = (v @ up) / np.maximum(n, 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    return ang, (np.linalg.norm(v[:, :, :2], axis=2))      # 水平偏移（米）


def still_slip(X, fps, thr=0.2):
    """只在「髋几乎不动」的帧上量脚的水平位移（cm/帧）。

    全帧平均位移没意义——人真跑动时脚就该动。用户说的「脚在滑」是
    **人站着的时候脚还在挪**，所以只在髋速 < thr 的帧上比。
    """
    hip = 0.5 * (X[:, C.L_HIP] + X[:, C.R_HIP])[:, :2]
    v = np.linalg.norm(np.diff(hip, axis=0), axis=1) * fps
    still = v < thr
    dv = np.linalg.norm(np.diff(X[:, [C.L_AN, C.R_AN], :2], axis=0), axis=2)
    if still.sum() < 3:
        return float("nan"), float(still.mean())
    return float(np.median(dv[still]) * 100), float(still.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--only", default="")
    ap.add_argument("--pnp", default=PNP,
                    help="场次 PnP json（默认生产 _wb_011/session_pnp.json；_wb_051 用 opentt pnp）")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = C.load_cfg()
    pnp = json.load(open(args.pnp, encoding="utf-8")) if os.path.exists(args.pnp) else {}
    all_rows = gather(args.src)
    if not all_rows:
        print("没有输入")
        return 1
    sess = C.build_session_frames([(p, st, Xc, kp[..., 2]) for p, st, Xc, kp, _, _, _ in all_rows],
                                  pnp, cfg)

    # ---------- 校验 1：比例 r（用踝可见的段） ----------
    print("== 校验 1：小腿/大腿比例 r（只用踝点置信度≥0.5 的帧）==")
    rr = []
    for (p, st, Xc, kp, fps, bbx, tid) in all_rows:
        if C.leg_visibility(kp, st.get("width"), st.get("height"), cfg)["ok"]:
            m = (kp[:, [C.L_AN, C.R_AN], 2] >= 0.5).all(1)
            if m.sum() < 5:
                continue
            L1 = np.linalg.norm(Xc[m][:, [13, 14]] - Xc[m][:, [11, 12]], axis=2)
            L2 = np.linalg.norm(Xc[m][:, [15, 16]] - Xc[m][:, [13, 14]], axis=2)
            r = float(np.median(L2 / L1))
            rr.append(r)
            print("  v%s %s-%s  r=%.4f（%d 帧可见）" % (
                st.get("video_id"), st.get("start"), st.get("end"), r, int(m.sum())))
    r_meas = float(np.median(rr)) if rr else float("nan")
    print("  合并 r = %.4f ；cfg 用 %.4f（教材 0.246/0.245=1.004）" % (
        r_meas, cfg["anthro"]["r_shank_thigh"]))

    # ---------- 校验 2：小腿竖直先验偏多少（v21 踝是真的） ----------
    print("\n== 校验 2：「脚在膝下方」先验 vs 实测（v21，踝点真值）==")
    for (p, st, Xc, kp, fps, bbx, tid) in all_rows:
        if not C.leg_visibility(kp, st.get("width"), st.get("height"), cfg)["ok"]:
            continue
        key = C.session_frame_key(st)
        s = sess[key]
        Xw = C.cam_to_world(Xc, s["R"], s["t"])
        ang, off = shin_tilt_deg(Xw)
        print("  v%s %s-%s  小腿与竖直夹角 p50=%.1f° p90=%.1f°，踝相对膝水平偏移 p50=%.1f cm" % (
            st.get("video_id"), st.get("start"), st.get("end"),
            np.median(ang), np.percentile(ang, 90), np.median(off) * 100))

    # ---------- 主批 ----------
    rows_in = all_rows
    if args.only:
        keep = set(args.only.split(","))
        rows_in = [r for r in rows_in if str(r[1].get("video_id")) in keep]
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()

    print("\n场次坐标系：")
    for k, v in sess.items():
        print("  %-24s %-9s ground=%7.3f %s" % (
            k, v["source"], v["ground_z"],
            ("拟合残留 %.2f cm、与相机 −y 差 %.1f°" % (v["info"].get("residual_cm_p50", 0),
                                                   v["info"].get("tilt_vs_cam_up_deg", 0)))
            if v["source"] == "plane_fit" else ("err_px=%s" % v["info"].get("err_px"))))

    # ---------- 比例 r 的三级取用：本段实测 → 同视频同 track 实测 → 全局 ----------
    # 用户 2026-11-09 04:28：「只要有一帧暴露过腿的比例就尽量用，没办法了再猜」。
    # 只有「踝在画面里且 conf≥0.5」的帧上 |踝-膝| 才是观测；其余帧是模型外推，不能拿来算 r。
    meas = {}
    for (path, st, Xc, kp2d_, fps_, bbx_, tid_) in all_rows:
        k = (str(st.get("video_id")), tid_)
        s_ = sess[C.session_frame_key(st)]
        Xw_ = C.cam_to_world(Xc, s_["R"], s_["t"])
        r_, n_ = A.measure_r(Xw_, kp2d_, st.get("width"), st.get("height"), cfg)
        meas[(path, tid_)] = (r_, n_)
        if r_ is not None:
            meas.setdefault(k, []).append((r_, n_))
    print("\n== 比例 r 的来源（本段 → 同视频同人 → 全局 %.3f）==" % cfg["anthro"]["r_shank_thigh"])
    for (path, st, Xc, kp2d_, fps_, bbx_, tid_) in all_rows:
        r_, n_ = meas[(path, tid_)]
        if r_ is not None:
            print("  v%-3s %-12s 本段实测 r=%.4f（%d 帧踝可见）" % (
                st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")), r_, n_))
        else:
            pool = meas.get((str(st.get("video_id")), tid_), [])
            if pool:
                best = max(pool, key=lambda t: t[1])
                print("  v%-3s %-12s 本段只 %d 帧可见 → 借同视频同 track 的 r=%.4f（%d 帧）" % (
                    st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")),
                    n_, best[0], best[1]))
            else:
                print("  v%-3s %-12s 本段只 %d 帧可见、同视频也没有 → 用全局 %.3f" % (
                    st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")),
                    n_, cfg["anthro"]["r_shank_thigh"]))

    rows, skipped = [], []
    print("\n%-4s %-11s %5s %6s %8s %7s %7s %8s %7s %7s %7s %s" % (
        "vid", "区间", "帧", "接地", "下沉中位", "踝高F", "踝高M2", "膝移", "滑移", "重投影", "伸展", "结论"))
    for (path, st, Xc, kp2d, fps, bbx, tid) in rows_in:
        key = C.session_frame_key(st)
        s = sess[key]
        R, t, gz = s["R"], s["t"], s["ground_z"]
        conf = kp2d[..., 2]
        Xw = C.cam_to_world(Xc, R, t)
        tag = "v%s %d-%d" % (st.get("video_id"), st.get("start"), st.get("end"))

        vis = A.leg_view(kp2d, st.get("width"), st.get("height"), cfg)
        if not vis["ok"]:
            # 膝也没入镜：整条腿都是估的，仍然出结果，但必须写明
            why = ("膝也不可见（膝可见 %.0f%%），整条腿都是估的" % (vis["knee_ratio"] * 100)
                   if vis["knee_ratio"] < 0.5 else "髋不可见")
            skipped.append((tag, why))
            if args.verbose:
                print("%-4s %-11s  注意：%s" % (st.get("video_id"),
                                              "%s-%s" % (st.get("start"), st.get("end")), why))

        # r：本段实测 → 同视频同 track 实测 → 全局
        r_clip, r_n = meas[(path, tid)]
        if r_clip is not None:
            r_use, r_src = r_clip, "clip"
        else:
            pool = meas.get((str(st.get("video_id")), tid), [])
            if pool:
                r_use, r_src = max(pool, key=lambda t: t[1])[0], "video"
            else:
                r_use, r_src = float(cfg["anthro"]["r_shank_thigh"]), "global"

        t0 = time.time()
        Xf, info = A.pin_anthro(Xw, gz, cfg, r=r_use)
        dt = time.time() - t0

        K = C.make_K(st.get("focal"), st.get("width"), st.get("height"))
        rb = P.res_reproj_px(Xw, kp2d, conf, K, R, t, cfg["opt"]["conf_min"])
        ra = P.res_reproj_px(Xf, kp2d, conf, K, R, t, cfg["opt"]["conf_min"])
        ratio = (ra["median"] / rb["median"]) if rb and ra and rb["median"] > 1e-9 else None

        # 对照：M2 自己的踝离地多少（这就是用户看到的「飘」）
        m2_h = (Xw[:, [C.L_AN, C.R_AN], 2] - gz) * 100
        f_h = (Xf[:, [C.L_AN, C.R_AN], 2] - gz) * 100
        m2_slip = float(np.median(np.linalg.norm(np.diff(
            Xw[:, [C.L_AN, C.R_AN], :2], axis=0), axis=2)) * 100)
        f_slip = float(np.median(np.linalg.norm(np.diff(
            Xf[:, [C.L_AN, C.R_AN], :2], axis=0), axis=2)) * 100)
        m2_still, still_ratio = still_slip(Xw, fps)
        f_still, _ = still_slip(Xf, fps)

        settings = dict(st)
        settings["F"] = {"ground_z": round(float(gz), 4), "ground_source": s["source"],
                         "ground_info": s.get("info", {}),
                         "cfg": "analysis/hum40_cfg.json#anthro",
                         "r_measured": round(r_meas, 4),
                         "r_used": round(r_use, 4), "r_source": r_src, "r_frames": int(r_n),
                         "leg_view": vis, "diag": info, "seconds": round(dt, 2)}
        # 把「这一帧这只脚踩在地上吗」原样存下来（世界系里是构造出来的，精确）。
        # 下游 G 档必须用它，不要拿 z 去比阈值——npz 存 float32，误差约 2e-5 m，
        # 阈值卡 1e-6 会把所有踩地帧都判成抬脚（G2 第一版就是这么错的）。
        ah_leg = np.array([b["a_h"] for b in A.bone_table(Xw, cfg, r=r_use)])
        planted_mask = np.abs(Xf[:, [C.L_AN, C.R_AN], 2] - (gz + ah_leg[None, :])) < 1e-9
        name = "F_hum40_v%s_%s_%s" % (st.get("video_id"), st.get("start"), st.get("end"))
        Xf_cam = C.world_to_cam(Xf, R, t)
        np.savez_compressed(
            os.path.join(args.out_dir, name + ".npz"),
            frames=np.asarray([st.get("start", 0) + i for i in range(len(Xf_cam))], np.int64),
            t=np.arange(len(Xf_cam)) / fps, fps=np.float64(fps),
            joints_cam=Xf_cam.astype(np.float32),
            kp2d=kp2d.astype(np.float32),
            planted=planted_mask.astype(np.uint8),
            bbx_xyxy=(bbx if bbx is not None else np.zeros((len(Xf_cam), 4), np.float32)).astype(np.float32),
            track_id=np.int64(tid if tid is not None else -1),
            method=np.str_("F_hum40_anthro"),
            settings=json.dumps(settings, ensure_ascii=False))

        rows.append({
            "file": name + ".npz",
            "video_id": st.get("video_id"), "start": st.get("start"), "end": st.get("end"),
            "frames": len(Xf), "session": key, "ground_source": s["source"],
            "ground_z": round(float(gz), 3),
            "knee_visible": vis["knee_ratio"], "leg_view_ok": vis["ok"],
            "r_used": round(r_use, 4), "r_source": r_src, "r_frames": int(r_n),
            "L1_cm": info["L1_cm"][0], "L2_cm": info["L2_cm"][0], "a_h_cm": info["a_h_cm"][0],
            "drop_p50_cm": info["dz_cm"][1], "drop_max_cm": info["dz_cm"][0],
            "drop_frames": info["drop_frames"],
            "f_ankle_h_cm": round(float(np.median(f_h)), 2),
            "m2_ankle_h_cm": round(float(np.median(m2_h)), 2),
            "m2_ankle_h_p10": round(float(np.percentile(m2_h, 10)), 2),
            "m2_ankle_h_p90": round(float(np.percentile(m2_h, 90)), 2),
            "f_below_ratio": round(float((f_h < -2.0).mean()), 4),
            "m2_below_ratio": round(float((m2_h < -2.0).mean()), 4),
            "f_slip": round(f_slip, 3), "m2_slip": round(m2_slip, 3),
            "still_ratio": round(still_ratio, 3),
            "m2_slip_still": None if m2_still != m2_still else round(m2_still, 3),
            "f_slip_still": None if f_still != f_still else round(f_still, 3),
            "drag_p50": info["drag_cm"][0], "drag_max": info["drag_max_cm"],
            "knee_shift_L": info["knee_shift_cm"][0], "knee_shift_R": info["knee_shift_cm"][1],
            "knee_flex_deg": info["knee_flex_deg_p50"], "reach_p50": info["reach_ratio_p50"],
            "planted_L": info["planted_ratio"][0], "planted_R": info["planted_ratio"][1],
            "steps": "%s" % info["segments"],
            "bone_dev_mm": info["bone_err_mm"],
            "m2_reproj": rb["median"] if rb else None, "f_reproj": ra["median"] if ra else None,
            "reproj_ratio": round(ratio, 2) if ratio else None,
            "move_p50": info["move_p50_cm"], "move_max": info["max_move_cm"],
            "upper_rigid_mm": info["upper_body_rigid_mm"],
            "seconds": round(dt, 1),
        })
        print("%-4s %-11s %5d %6.2f %7.1f %7.1f %8.1f %7.1f %7.2f %5.1f→%4.1f %7.3f %s" % (
            st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")), len(Xf),
            1.0 - float(np.mean(info["planted_ratio"])), info["dz_cm"][1],
            float(np.median(f_h)), float(np.median(m2_h)),
            max(info["knee_shift_cm"]), f_slip,
            rb["median"] if rb else 0, ra["median"] if ra else 0,
            info["reach_ratio_p50"],
            ("重投影×%.1f" % ratio) if ratio else ""))

    if rows:
        cols = list(rows[0].keys())
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print("\n完成 %d 段，用时 %.1f s" % (len(rows), time.time() - t_all))
    if skipped:
        print("下肢不可见（结果仍输出，但整条腿是估的）：")
        for s in skipped:
            print("  %s：%s" % s)
    if rows:
        print("CSV: %s" % args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
