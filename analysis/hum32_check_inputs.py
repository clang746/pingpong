#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-032 第 0 步：只读核输入，出 `_wb_032\\inputs_check.md`。

对每段视频给一行：fps、宽高、有没有 PnP（球台四角反算）、PnP 误差、
83 张难画面所在时刻相对标定帧的漂移（按 camera_segments 的线性漂移模型折算成 px@1920）。

只读这些文件，不写库、不碰平台：
- E:/pingpong_data/_wb_025/挑中的画面.csv
- E:/pingpong_data/_wb_012/camera_segments.json
- E:/pingpong_data/_wb_011/session_pnp.json
- E:/pingpong_data/_wb_032/pnp.json（视频 21 的补算结果，本脚本只读不写）
"""
import csv
import json
import os

WB025 = r"E:\pingpong_data\_wb_025"
WB032 = r"E:\pingpong_data\_wb_032"
PICKED = os.path.join(WB025, "挑中的画面.csv")
CAMSEG = r"E:\pingpong_data\_wb_012\camera_segments.json"
PNP11 = r"E:\pingpong_data\_wb_011\session_pnp.json"
PNP32 = os.path.join(WB032, "pnp.json")
OUT = os.path.join(WB032, "inputs_check.md")


def main():
    rows = list(csv.DictReader(open(PICKED, encoding="utf-8-sig")))
    camseg = json.load(open(CAMSEG, encoding="utf-8"))
    pnp11 = json.load(open(PNP11, encoding="utf-8"))
    pnp32 = json.load(open(PNP32, encoding="utf-8")) if os.path.exists(PNP32) else {}

    # video_id -> session_key（同一视频可能对应多个 session_key，取第一个）
    vid2sess = {}
    for r in rows:
        vid2sess.setdefault(r["video_id"], r["session_key"])

    # 平台库只读补齐缺的规格（视频 21 不在 camera_segments 里）
    import sqlite3
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro", uri=True)
    db = {str(r[0]): r[1:] for r in con.execute(
        "SELECT id,width,height,fps,n_frames FROM videos")}  # id -> (w,h,fps,n)
    con.close()

    # 每视频的难画面帧号
    frames_by_vid = {}
    for r in rows:
        frames_by_vid.setdefault(r["video_id"], []).append(int(r["frame"]))

    lines = [
        "# 任务-032 输入核对（只读核一遍，2026-11-05/06）",
        "",
        "数据：`挑中的画面.csv` 共 %d 行（A16/B16/C6/D16/E15/F14），视频 7 段：66→17、73→15、74→15、71→12、70→9、72→9、21→6。" % len(rows),
        "",
        "漂移列 = 难画面时刻按 camera_segments 的线性漂移模型（off_median + slope×Δt）折算的估计值，px@1920；",
        "Δt = 画面时刻 − 标定帧时刻。表中给出每段视频难画面漂移的中位数 / 最大值。",
        "",
        "| 视频号 | session_key | fps | 宽×高 | 帧数 | PnP | 焦距(px) | PnP重投影误差(px) | 难画面漂移中位/最大(px@1920) | 漂移>10px? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for vid in ["66", "73", "74", "71", "70", "72", "21"]:
        sess = vid2sess[vid]
        fr = sorted(frames_by_vid[vid])
        cs = camseg.get(sess, {})
        specs = db.get(vid)
        fps = cs.get("fps") or (specs[2] if specs else None)
        w, h = cs.get("src_width"), cs.get("src_height")
        if (w is None or h is None) and specs:
            w, h = specs[0], specs[1]
        nframes = cs.get("frames") or (specs[3] if specs else None)
        calib_frame = cs.get("calib_frame")
        slope = cs.get("drift_slope_px_per_sec") or 0.0
        off_med = cs.get("off_median_px")
        # 难画面漂移估计
        est = []
        if calib_frame is not None and off_med is not None and fps:
            for f in fr:
                dt = (f - calib_frame) / fps
                est.append(abs(off_med + slope * dt))
        est_s = "—" if not est else "%.1f / %.1f" % (
            sorted(est)[len(est) // 2], max(est))
        drift_bad = "是（超10px）" if (est and max(est) > 10) else ("否" if est else "—")

        # PnP：session_pnp.json（011）优先，其次 _wb_032/pnp.json（本任务补算）
        p = pnp11.get(sess) or pnp32.get(sess)
        if p:
            focal = p.get("focal")
            err = p.get("err_px")
            pnp_s = "有"
            focal_s = "%.1f" % focal if focal else "?"
            err_s = "%.2f" % err if err else "?"
        else:
            pnp_s = "无"
            focal_s = err_s = "—"

        # 视频 21 特殊说明
        note = ""
        if vid == "21" and pnp_s == "无":
            note = "（pnp_long_edge 实测：对边近平行，退化，焦距反算不出 → 只做相机系比较，球台视图留空）"

        lines.append(
            "| %s | %s | %s | %s×%s | %s | %s | %s | %s | %s | %s %s |" % (
                vid, sess, ("%.2f" % fps) if fps else "?",
                w or "?", h or "?", nframes or "?",
                pnp_s, focal_s, err_s, est_s, drift_bad, note))

    lines += [
        "",
        "## 结论",
        "",
        "- 视频 21（ball_trajectory__side）PnP 退化（对边近平行），6 张难画面只做相机系比较，球台视图留空。",
        "- 漂移超过 10 px@1920 的段照跑，网页上该段的球台视图标「相机可能偏了」。",
        "- RTMW 已有覆盖：`_wb_025/res_local_seq/wholebody.npz` 共 72 帧（index.csv：74→56、21→30、66→60、70→30 行，",
        "  实际算完 72 帧），其余帧本机 CPU 补跑。",
        "- `骨架判断.csv` 82 行：A_手臂朝镜头 已判 11 张（wholebody 9 / performance 2 / 空 5），其余 5 类空——",
        "  除 A 类外全部按「RTMW 最好」处理（用户 11-05 在任务-025 对比页看过图后的判断）。",
    ]
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("写出", OUT)
    print("\n".join(lines[6:17]))


if __name__ == "__main__":
    main()
