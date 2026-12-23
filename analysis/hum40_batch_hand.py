#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-040 · 手部 21 点批量：13 段全部跑（检测 + 锚定 + 插值）。

视频来源**必须**用平台库 `videos.stored_path`（场次完整视频，帧号与 npz 一致）。
不要用 `_wb_011/clips/*.mp4`——那是别的截段（66.mp4 只有 240 帧，
而场次 66 是 275 帧），第一版拿它跑 v66 就错了，整段手都是错视频上的。

流程（每段）：
1. `hum40_hand.detect_clip`  —— H 腕投影引导 ROI → MediaPipe → 21 点
2. `hum40_hand_attach.attach` —— 手形插值补 ≤12 帧的空档 → 推测补全剩余空档
   （GLAMR 同款思想的轻量版：位置永远来自 H 的腕，只补手形，标 inferred）→ 锚定到 H 腕
输出：`E:\\pingpong_data\\_wb_040\\hands\\hand_H_hum40_<vid>_<start>_<end>.npz`

检测很慢（MediaPipe 逐段几分钟）：`_hand_tmp` 里已有该段的检测结果就直接复用，
要重跑检测加 `--force-detect`。全局先验（13 段检出帧均值手形）存在
`hands/_prior_mean.json`，给「整段没检出」的兜底。
"""
import argparse
import glob
import json
import os
import sqlite3
import time

import numpy as np

import hum40_contact as C
import hum40_hand as H
import hum40_hand_attach as HA

DB = r"E:\pingpong_data\platform\pingpong.db"
PNP = r"E:\pingpong_data\_wb_011\session_pnp.json"
HANDS = r"E:\pingpong_data\_wb_040\hands"


def source_video(video_id):
    con = sqlite3.connect("file:%s?mode=ro" % DB.replace("\\", "/"), uri=True)
    row = con.execute("select stored_path from videos where id=?", (video_id,)).fetchone()
    con.close()
    if not row:
        raise SystemExit("平台库里没有 video_id=%s" % video_id)
    path = row[0]
    if not os.path.exists(path):
        raise SystemExit("源视频不存在：%s" % path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只跑文件名含这个串的段")
    ap.add_argument("--tmp", default=r"E:\pingpong_data\_wb_040\_hand_tmp")
    ap.add_argument("--force-detect", action="store_true",
                    help="不复用 _hand_tmp 里的检测结果，重新跑 MediaPipe")
    ap.add_argument("--no-fill", action="store_true", help="不补推测帧（旧行为）")
    ap.add_argument("--no-orient", action="store_true", help="不做前臂朝向扶正（诊断用）")
    a = ap.parse_args()
    cfg = C.load_cfg()
    os.makedirs(HANDS, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)

    files = sorted(glob.glob(r"E:\pingpong_data\_wb_040\npz\H_hum40_*.npz"))
    if a.only:
        files = [p for p in files if a.only in os.path.basename(p)]
    print("共 %d 段" % len(files))

    # 全局先验：13 段检出帧的均值手形（兜底「整段没检出」），顺带落盘给单段 CLI 复用
    prior_mean = HA.build_prior(sorted(glob.glob(os.path.join(a.tmp, "*.npz"))))
    with open(os.path.join(HANDS, "_prior_mean.json"), "w", encoding="utf-8") as fh:
        json.dump({"mean": prior_mean.tolist()}, fh)
    print("全局先验手形已落盘 hands/_prior_mean.json")

    for p in files:
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        name = os.path.basename(p).replace(".npz", "")
        out = os.path.join(HANDS, "hand_" + name + ".npz")
        tmp = os.path.join(a.tmp, name + ".npz")
        t0 = time.time()
        try:
            if not os.path.exists(tmp) or a.force_detect:
                vid = int(st.get("video_id"))
                video = source_video(vid)
                H.detect_clip(p, video, tmp, cfg)
                src = "新检测 %.0fs" % (time.time() - t0)
            else:
                src = "复用检测"
            info = HA.attach(p, tmp, out, PNP, max_gap=12, verbose=False,
                             fill=not a.no_fill, orient=not a.no_orient,
                             prior_mean=prior_mean)
            print("  %-28s %s  检出 %s/%s  插值 %s/%s  推测 %s/%s"
                  % (name, src,
                     info["attached_frames"][0], info["attached_frames"][1],
                     info["interpolated_frames"][0], info["interpolated_frames"][1],
                     info["filled_frames"][0], info["filled_frames"][1]))
        except SystemExit as e:
            print("  %-28s 失败：%s" % (name, e))
        except Exception as e:
            print("  %-28s 异常：%s: %s" % (name, type(e).__name__, e))
    print("完成；产物在 %s" % HANDS)


if __name__ == "__main__":
    main()
