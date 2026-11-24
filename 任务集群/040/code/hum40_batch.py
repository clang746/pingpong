#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 第 2 步（B 档）之三：对 032 的 17 段 M2 逐段跑接触约束，出对照数字。

输入：`E:\\pingpong_data\\_wb_032\\npz\\v1_hum32_*.npz`（M2，只读）
输出：`E:\\pingpong_data\\_wb_040\\npz\\B_hum40_<片段>.npz`（joints_cam，和 M2 同格式）
      `E:\\pingpong_data\\_wb_040\\B指标.csv`

对照口径（重要）：
  「着地帧」的掩码**只在 M2 上算一次**，B 的指标也用同一套掩码。
  否则 B 把脚拉下来之后自己判出新的着地帧，等于自己给自己打分。
  同理，`hum32_biomech.py` 早期那条「左脚飘 10 cm」是**全帧中位**，把抬脚算成了飘；
  本脚本一律用「着地帧」口径，两者会在结果里分开写。

用法：
  python analysis/hum40_batch.py --limit 2          # 先跑两段看看
  python analysis/hum40_batch.py                    # 全 17 段
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

import hum40_contact as C
import hum40_pin as P
import hum40_ik as IK

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = r"E:\pingpong_data\_wb_032\npz"
DEFAULT_OUT = r"E:\pingpong_data\_wb_040\npz"
DEFAULT_CSV = r"E:\pingpong_data\_wb_040\B指标.csv"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="只跑某个 video_id，逗号分隔")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--model", default="ik", choices=("ik", "opt"),
                    help="ik=两骨 IK（默认，确定性）；opt=scipy 优化（已弃用，留作对照）")
    args = ap.parse_args()

    cfg = C.load_cfg()
    pnp = json.load(open(PNP, encoding="utf-8")) if os.path.exists(PNP) else {}
    rows_in = gather(args.src)
    if args.only:
        keep = set(args.only.split(","))
        rows_in = [r for r in rows_in if str(r[1].get("video_id")) in keep]
    if args.limit:
        rows_in = rows_in[:args.limit]
    if not rows_in:
        print("没有输入")
        return 1

    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()

    # 场次坐标系：用【全部】M2 片段拟合（--only 时也要用全量，否则 v21 只有一段、平面拟合样本不够）
    all_rows = gather(args.src)
    sess = C.build_session_frames([(p, st, Xc, kp[..., 2]) for p, st, Xc, kp, _, _, _ in all_rows],
                                  pnp, cfg)
    print("场次坐标系 %d 个：" % len(sess))
    for k, v in sess.items():
        info = v.get("info", {})
        print("  %-24s %-9s ground=%7.3f %s" % (
            k, v["source"], v["ground_z"],
            ("plane 残留 %.2f cm、上方向与相机 −y 差 %.1f°" % (
                info.get("residual_cm_p50", 0), info.get("tilt_vs_cam_up_deg", 0)))
            if v["source"] == "plane_fit" else ("err_px=%s" % info.get("err_px"))))

    rows = []
    skipped = []
    print("\n%-4s %-11s %6s %9s %9s %9s %9s %8s %8s %s" % (
        "vid", "区间", "帧", "着地L/R", "踝M2 L/R", "踝B L/R", "重投影M2→B", "骨长mm", "位移cm", "结论"))
    for (path, st, Xc, kp2d, fps, bbx, tid) in rows_in:
        key = C.session_frame_key(st)
        s = sess[key]
        R, t, gz = s["R"], s["t"], s["ground_z"]
        conf = kp2d[..., 2]
        Xw = C.cam_to_world(Xc, R, t)
        contact = C.detect_contact(Xw, fps, gz, cfg, conf)

        tag = "v%s %d-%d" % (st.get("video_id"), st.get("start"), st.get("end"))

        # 下肢没入镜就不做 B：踝点是模型沿腿外推的，钉它等于钉编出来的位置
        vis = C.leg_visibility(kp2d, st.get("width"), st.get("height"), cfg)
        if not vis["ok"]:
            skipped.append((tag, "下肢未入镜（膝 y=%.2fH、踝 y=%.2fH、踝贴边 %.0f%%、可见 %.0f%%）"
                            % (vis["knee_v_med"], vis["ankle_v_med"],
                               vis["ankle_at_edge"] * 100, vis["ratio"] * 100)))
            print("%-4s %-11s %6d  跳过：下肢未入镜（膝 y=%.2fH，踝 y=%.2fH）" % (
                st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")),
                len(Xc), vis["knee_v_med"], vis["ankle_v_med"]))
            continue

        if not contact["segments"]:
            skipped.append((tag, "没判出着地帧（脚不在画面/置信度低）"))
            print("%-4s %-11s %6d  跳过：没判出着地帧" % (
                st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")), len(Xc)))
            continue

        t0 = time.time()
        K = C.make_K(st.get("focal"), st.get("width"), st.get("height"))
        if args.model == "ik":
            Xb, info = IK.pin(Xw, gz, contact, cfg)
            diag = {
                "model": "two_bone_ik",
                "reproj_before": P.res_reproj_px(Xw, kp2d, conf, K, R, t, cfg["opt"]["conf_min"]),
                "reproj_after": P.res_reproj_px(Xb, kp2d, conf, K, R, t, cfg["opt"]["conf_min"]),
                "bone_dev_mm_after": info["bone_err_mm"],
                "smooth_mm_before": P.smooth_dev_mm(Xw),
                "smooth_mm_after": P.smooth_dev_mm(Xb),
                "contact_before": P.contact_report(Xw, gz, contact),
                "contact_after": P.contact_report(Xb, gz, contact),
                "max_move_cm": info["max_move_cm"],
                "move_p50_cm": info["move_p50_cm"],
                "root_z_cm": info["dz_cm"],
                "root_xy_cm": info["foot_xy_move_cm"],
                "upper_body_rigid_mm": info["upper_body_rigid_mm"],
                "unreachable": info["unreachable"],
                "iterations": 0,
            }
            method_name = "B_hum40_ik_pin"
        else:
            Xb, diag = P.optimize(Xw, kp2d, conf, K, R, t, gz, contact, cfg, verbose=args.verbose)
            method_name = "B_hum40_contact_pin"
        dt = time.time() - t0

        # 指标：两版都用 M2 的着地掩码
        m2 = C.clip_metrics(Xw, gz, contact, fps)
        b = C.clip_metrics(Xb, gz, contact, fps)
        lean2 = C.lean_metrics(Xw)
        leanb = C.lean_metrics(Xb)

        pin_ok = all((f["height_p50_cm"] is not None and f["height_p50_cm"] <= cfg["report"]["pin_ok_cm"])
                     for f in b["feet"] if f["height_p50_cm"] is not None)
        rb, ra = diag["reproj_before"], diag["reproj_after"]
        ratio = (ra["median"] / rb["median"]) if rb and ra and rb["median"] > 1e-9 else None
        verdict = []
        verdict.append("钉住" if pin_ok else "没钉住")
        if ratio and ratio > cfg["report"]["reproj_warn_ratio"]:
            verdict.append("重投影×%.1f" % ratio)

        # 存 B 结果（回相机系，和 M2/下游 C 档同格式）
        Xb_cam = C.world_to_cam(Xb, R, t)
        settings = dict(st)
        settings["B"] = {
            "ground_z": round(float(gz), 4),
            "ground_source": s["source"],
            "ground_info": s.get("info", {}),
            "cfg": "analysis/hum40_cfg.json",
            "contact": {"segments": len(contact["segments"]),
                        "stance_ratio": contact["stance_ratio"]},
            "leg_visibility": vis,
            "diag": diag,
            "seconds": round(dt, 2),
        }
        name = "B_hum40_v%s_%s_%s" % (st.get("video_id"), st.get("start"), st.get("end"))
        np.savez_compressed(
            os.path.join(args.out_dir, name + ".npz"),
            frames=np.asarray([st.get("start", 0) + i for i in range(len(Xb_cam))], np.int64),
            t=np.arange(len(Xb_cam)) / fps, fps=np.float64(fps),
            joints_cam=Xb_cam.astype(np.float32),
            kp2d=kp2d.astype(np.float32),
            bbx_xyxy=(bbx if bbx is not None else np.zeros((len(Xb_cam), 4), np.float32)).astype(np.float32),
            track_id=np.int64(tid if tid is not None else -1),
            method=np.str_(method_name),
            settings=json.dumps(settings, ensure_ascii=False))

        row = {
            "file": name + ".npz",
            "video_id": st.get("video_id"), "start": st.get("start"), "end": st.get("end"),
            "frames": len(Xb), "seconds": round(dt, 1),
            "session": key, "ground_source": s["source"],
            "ground_z": round(float(gz), 3),
            "stance_L": contact["stance_ratio"][0], "stance_R": contact["stance_ratio"][1],
            "m2_ankle_L_p50": m2["feet"][0]["height_p50_cm"],
            "m2_ankle_R_p50": m2["feet"][1]["height_p50_cm"],
            "b_ankle_L_p50": b["feet"][0]["height_p50_cm"],
            "b_ankle_R_p50": b["feet"][1]["height_p50_cm"],
            "m2_ankle_p95": m2["feet"][0]["height_p95_cm"],
            "b_ankle_p95": b["feet"][0]["height_p95_cm"],
            "m2_below_ratio": m2["below_ground_ratio_all"],
            "b_below_ratio": b["below_ground_ratio_all"],
            "m2_slip": m2["slip_cm_per_frame"], "b_slip": b["slip_cm_per_frame"],
            "m2_reproj": rb["median"] if rb else None,
            "b_reproj": ra["median"] if ra else None,
            "reproj_ratio": round(ratio, 2) if ratio else None,
            "bone_dev_mm": diag["bone_dev_mm_after"],
            "smooth_mm": "%s→%s" % (diag["smooth_mm_before"], diag["smooth_mm_after"]),
            "lean_f_m2": lean2["lean_forward_deg"], "lean_f_b": leanb["lean_forward_deg"],
            "lean_s_m2": lean2["lean_side_deg"], "lean_s_b": leanb["lean_side_deg"],
            "ankle_diff_m2": lean2["ankle_diff_cm"], "ankle_diff_b": leanb["ankle_diff_cm"],
            "move_p50": diag["move_p50_cm"], "move_max": diag["max_move_cm"],
            "iterations": diag["iterations"],
            "verdict": "+".join(verdict),
        }
        rows.append(row)

        f2 = lambda v: "—" if v is None else "%.1f" % v
        print("%-4s %-11s %6d %4.2f/%.2f %5s/%5s %5s/%5s %5.1f→%5.1f(%s) %8.2f %5.1f/%5.1f %s" % (
            st.get("video_id"), "%s-%s" % (st.get("start"), st.get("end")), row["frames"],
            row["stance_L"], row["stance_R"],
            f2(row["m2_ankle_L_p50"]), f2(row["m2_ankle_R_p50"]),
            f2(row["b_ankle_L_p50"]), f2(row["b_ankle_R_p50"]),
            row["m2_reproj"] or 0, row["b_reproj"] or 0,
            ("×%.1f" % ratio) if ratio else "—",
            row["bone_dev_mm"], row["move_p50"], row["move_max"], row["verdict"]))

    if rows:
        cols = list(rows[0].keys())
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print("\n完成 %d 段，跳过 %d 段，用时 %.1f s" % (len(rows), len(skipped), time.time() - t_all))
    for s in skipped:
        print("  跳过 %s：%s" % s)
    if rows:
        print("CSV: %s" % args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
