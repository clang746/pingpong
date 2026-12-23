#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""挑任务-027 要用的 5 段测试视频，输出 clips.csv。

    python analysis/depth27_pick.py

## 为什么挑这 5 段

深度模型好不好，要在我们自己的固定机位对打画面上量。挑的条件三条：
  1. 有人工点的球台四角（第 5 步拿球台当尺子复核）；
  2. 镜头在这段时间里基本不动（第 6 步看背景闪不闪）；
  3. 有任务-011 跑过的 4D-Humans 3D 结果（第 7 步对照关节前后顺序）。

## 数据从哪来（全部重新读，不照抄任务单的表）

  - 库（只读 `file:...?mode=ro`，**不 import backend/db.py**）：videos 表拿
    stored_path / work_dir / 宽高 / fps / 帧数；table_calib 拿四角（src='human'），
    table_unusable 用来排除"标不了"的场次；
  - `E:\\pingpong_data\\_wb_011\\camera_segments.json`：longest_still_range_frame；
  - `E:\\pingpong_data\\_wb_012\\camera_segments.json`：calib_frame（标定帧号）；
  - `_wb_011\\clips\\<id>_3d.npz`、`<id>_kp.npz` 是否存在。

## 输出

`E:\\pingpong_data\\_wb_027\\clips.csv`（utf-8-sig），列：
id, session, path, fps, width, height, corners(JSON), calib_frame,
win_start, win_end, still_start, still_end, n_frames, duration_sec, has_3d, has_kp

另写 `disk_start.json`：开工时 C、D、E 盘剩余空间（GB）。
脚本会和任务单给的期望值逐项核对，不一致的打印 [差] 但不退出（兜底规矩：
某段对不上就删掉这行、写原因，剩 4 段也接着做）。
"""
import csv
import io
import json
import os
import shutil
import sqlite3
import sys

DATA = r"E:\pingpong_data"
DB = os.path.join(DATA, "platform", "pingpong.db")
WB11 = os.path.join(DATA, "_wb_011")
WB12 = os.path.join(DATA, "_wb_012")
OUT_DIR = os.path.join(DATA, "_wb_027")
OUT_CSV = os.path.join(OUT_DIR, "clips.csv")
OUT_DISK = os.path.join(OUT_DIR, "disk_start.json")

# 任务单给的期望（只用来核对，不作为数据来源）
EXPECT = {
    14: dict(session="ball_trajectory__front_side", fps=30.0, wh=(1280, 720),
             still=(255, 1290), calib=432, win=(300, 750)),
    73: dict(session="matches__009_8dc3d0", fps=30.0, wh=(1280, 720),
             still=(190, 1020), calib=1140, win=(190, 640)),
    71: dict(session="matches__007_c93429", fps=30.0, wh=(1280, 720),
             still=(0, 420), calib=253, win=(0, 420)),
    74: dict(session="matches__010_d3938c", fps=30.0, wh=(1280, 720),
             still=(390, 1005), calib=750, win=(450, 900)),
    66: dict(session="matches__002_7fa8c6", fps=30.0, wh=(1920, 1080),
             still=(50, 225), calib=228, win=(50, 239)),
}


def disk_free_gb():
    out = {}
    for drive, letter in (("C", "C:"), ("D", "D:"), ("E", "E:")):
        try:
            t, u, f = shutil.disk_usage(letter + "\\")
            out[drive] = dict(total_gb=round(t / 1e9, 1), free_gb=round(f / 1e9, 1))
        except Exception as e:
            out[drive] = dict(error=str(e))
    return out


def load_json(path):
    with io.open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    disk = disk_free_gb()
    with io.open(OUT_DISK, "w", encoding="utf-8") as f:
        json.dump(disk, f, ensure_ascii=False, indent=1)
    print("开工磁盘:", json.dumps(disk, ensure_ascii=False))

    if not os.path.isfile(DB):
        print("[错] 库不在:", DB)
        return 2

    seg11 = load_json(os.path.join(WB11, "camera_segments.json"))
    seg12 = load_json(os.path.join(WB12, "camera_segments.json"))

    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    cur = con.cursor()
    ids = sorted(EXPECT)
    q = ("select id, session_key, width, height, fps, n_frames, duration,"
         " stored_path, work_dir, status from videos where id in (%s)"
         % ",".join("?" * len(ids)))
    rows = {r[0]: r for r in cur.execute(q, ids)}

    usable = {r[0] for r in cur.execute("select session_key from table_unusable")}
    calib = {}
    for r in cur.execute("select session_key, corners, src, ref_video_id, note"
                         " from table_calib where src='human'"):
        try:
            calib[r[0]] = dict(corners=json.loads(r[1]) if isinstance(r[1], str) else r[1],
                               ref_video_id=r[3], note=r[4])
        except Exception:
            calib[r[0]] = dict(corners=None, ref_video_id=r[3], note=r[4])
    con.close()

    out_rows = []
    problems = []
    for vid in ids:
        exp = EXPECT[vid]
        tag = "v%d" % vid
        if vid not in rows:
            problems.append("%s 库里没有这行" % tag)
            continue
        (_, sk, w, h, fps, nfr, dur, spath, wdir, status) = rows[vid]
        if sk != exp["session"]:
            problems.append("%s 场次名对不上: 库=%s 期望=%s" % (tag, sk, exp["session"]))
        if sk in usable:
            problems.append("%s 场次在 table_unusable 里，不该用" % tag)
            continue
        if sk not in calib or not calib[sk]["corners"]:
            problems.append("%s 没有人工四角" % tag)
            continue
        if not spath or not os.path.isfile(spath):
            problems.append("%s 视频文件不在: %s" % (tag, spath))
            continue

        # 镜头不动区间（_wb_011）与标定帧（_wb_012）
        s11 = seg11.get(sk)
        s12 = seg12.get(sk)
        if not s11 or "longest_still_range_frame" not in s11:
            problems.append("%s _wb_011 里没有 longest_still_range_frame" % tag)
            continue
        still = tuple(s11["longest_still_range_frame"])
        calib_frame = s12.get("calib_frame") if s12 else None
        if calib_frame is None:
            problems.append("%s _wb_012 里没有 calib_frame" % tag)
            continue

        win = exp["win"]
        has3d = os.path.isfile(os.path.join(WB11, "clips", "%d_3d.npz" % vid))
        haskp = os.path.isfile(os.path.join(WB11, "clips", "%d_kp.npz" % vid))
        if not has3d or not haskp:
            problems.append("%s 缺 npz: 3d=%s kp=%s" % (tag, has3d, haskp))
            continue

        # 和任务单期望逐项核
        if still != exp["still"]:
            problems.append("%s 不动区间 实测=%s 期望=%s" % (tag, still, exp["still"]))
        if int(calib_frame) != exp["calib"]:
            problems.append("%s 标定帧 实测=%s 期望=%s" % (tag, calib_frame, exp["calib"]))
        if abs(float(fps) - exp["fps"]) > 0.05:
            problems.append("%s fps 实测=%.3f 期望=%.1f" % (tag, fps, exp["fps"]))
        if (int(w), int(h)) != exp["wh"]:
            problems.append("%s 尺寸 实测=%sx%s 期望=%sx%s" % (tag, w, h, *exp["wh"]))
        if not (still[0] <= win[0] < win[1] <= still[1]):
            problems.append("%s 窗口 %s 超出不动区间 %s（照实记，仍纳入）"
                            % (tag, win, still))
        if win[1] > int(nfr):
            problems.append("%s 窗口超出总帧数 %d" % (tag, nfr))
            continue

        out_rows.append(dict(
            id=vid, session=sk, path=spath, fps=round(float(fps), 4),
            width=int(w), height=int(h),
            corners=json.dumps(calib[sk]["corners"], ensure_ascii=False),
            calib_frame=int(calib_frame), win_start=win[0], win_end=win[1],
            still_start=still[0], still_end=still[1],
            n_frames=int(nfr), duration_sec=round(float(dur), 3),
            has_3d=has3d, has_kp=haskp))

    cols = ["id", "session", "path", "fps", "width", "height", "corners",
            "calib_frame", "win_start", "win_end", "still_start", "still_end",
            "n_frames", "duration_sec", "has_3d", "has_kp"]
    with io.open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=cols)
        wtr.writeheader()
        for r in out_rows:
            wtr.writerow(r)

    print("\n写出 %s（%d 行）" % (OUT_CSV, len(out_rows)))
    for r in out_rows:
        print("  v%-3d %-28s %dx%d @%.1ffps  窗口 %d-%d  标定帧 %d"
              % (r["id"], r["session"], r["width"], r["height"], r["fps"],
                 r["win_start"], r["win_end"], r["calib_frame"]))
    if problems:
        print("\n和任务单/前提不一致的地方（照第 6 步规矩：贴读数、接着做）:")
        for p in problems:
            print("  [差]", p)
    else:
        print("\n全部与任务单一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
