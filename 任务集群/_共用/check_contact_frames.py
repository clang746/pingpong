# -*- coding: utf-8 -*-
"""把"击球帧"截出来给人看:程序认的击球那一刻,到底是不是真的拍子碰球。

用户 2026-11-03:任务-020 结论"击球那一帧的姿势分不出正反手",用户怀疑
**击球那一刻本身就没认准**(还有不少击球被直接漏掉)。所以先别讨论特征,
把每一拍程序当作"击球"的那一帧前后截出来,用眼睛看。

程序当作击球时刻的 t:附近有系统检出的挥拍(手腕速度峰)就用那个峰,
没有就用组员标的时间(fb_harvest / 任务-013 的口径,见 strokes.csv 的 t_src)。

每拍一行:t 前 0.4/0.2/0.1 秒、t、t 后 0.1/0.2 秒,共 6 张,叠骨架,
持拍那只手腕画黄圈;组员标的时间落在哪张附近,那张标「标」。

用法:
  python analysis/check_contact_frames.py                 # 任务-020 的全部拍
  python analysis/check_contact_frames.py --csv 某清单.csv  # 要有 label_id,video_id,t 列
只读库、只读视频;输出 <DATA_ROOT>//_check_contact\\(index.html + 每拍一张条图)。
"""
import argparse
import csv
import glob
import html
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from video_io import open_video  # noqa: E402

DB = DATA_ROOT + "/platform\pingpong.db"
OUT = DATA_ROOT + "/_check_contact"
OFFS = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2]
TW = 300                                   # 每张缩到这么宽
# Halpe26 连线:躯干、手臂、腿
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 18), (18, 19)]


def load_kp(work_dir):
    if not work_dir or not os.path.isdir(work_dir):
        return None
    fs = glob.glob(os.path.join(work_dir, "*_keypoints.npz"))
    if not fs:
        return None
    z = np.load(fs[0])
    return {"k": z["kpts"], "s": z["scores"], "f": z["frames"]}


def kp_at(kp, frame):
    if kp is None or not len(kp["f"]):
        return None, None
    i = int(np.argmin(np.abs(kp["f"] - frame)))
    if abs(int(kp["f"][i]) - frame) > 2:
        return None, None
    return kp["k"][i], kp["s"][i]


def draw(img, k, s, wrist):
    if k is None:
        cv2.putText(img, "no skeleton", (10, 30), 0, 0.8, (0, 0, 255), 2)
        return
    sc = max(img.shape[:2]) / 900.0
    for a, b in BONES:
        if s[a] > 0.3 and s[b] > 0.3:
            cv2.line(img, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]),
                     (80, 255, 80), max(1, int(2 * sc)))
    if s[wrist] > 0.1:
        cv2.circle(img, tuple(int(v) for v in k[wrist]), int(14 * sc), (0, 220, 255),
                   max(2, int(3 * sc)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DATA_ROOT + "/_wb_020\feat_all.csv")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    con = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    os.makedirs(OUT, exist_ok=True)
    out_rows = []
    for n, r in enumerate(rows, 1):
        lid, vid, t = int(r["label_id"]), int(r["video_id"]), float(r["t"])
        v = con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()
        lab = con.execute("SELECT t_sec, technique FROM labels WHERE id=?", (lid,)).fetchone()
        if not v or not v["stored_path"] or not os.path.isfile(v["stored_path"]):
            out_rows.append((r, None, lab, "视频文件不在"))
            continue
        cap = open_video(v["stored_path"])
        fps = cap.get(cv2.CAP_PROP_FPS) or float(r.get("fps") or 30)
        kp = load_kp(v["work_dir"])
        wrist = 9 if r.get("hand") == "left" else 10   # Halpe26:9 左腕,10 右腕
        lt = float(lab["t_sec"]) if lab else None
        near = (int(np.argmin([abs(t + o - lt) for o in OFFS])) if lt is not None
                and min(abs(t + o - lt) for o in OFFS) <= 0.15 else -1)
        tiles = []
        for j, o in enumerate(OFFS):
            fr = int(round((t + o) * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(fr, 0))
            ok, img = cap.read()
            if not ok:
                img = np.zeros((180, 320, 3), np.uint8)
            else:
                k, s = kp_at(kp, fr)
                draw(img, k, s, wrist)
            h = int(img.shape[0] * TW / img.shape[1])
            img = cv2.resize(img, (TW, h))
            tag = ("t%+.1f" % o) if o else "t (算作击球)"
            col = (0, 0, 255) if o == 0 else (255, 255, 255)
            cv2.rectangle(img, (0, 0), (TW, 22), (0, 0, 0), -1)
            cv2.putText(img, tag.encode("ascii", "ignore").decode() or "t", (4, 16),
                        0, 0.5, col, 1)
            if o == 0:
                cv2.rectangle(img, (0, 0), (TW - 1, h - 1), (0, 0, 255), 3)
            if j == near:
                cv2.putText(img, "LABEL", (TW - 62, 16), 0, 0.5, (0, 255, 255), 1)
            tiles.append(img)
        cap.release()
        hh = max(x.shape[0] for x in tiles)
        tiles = [cv2.copyMakeBorder(x, 0, hh - x.shape[0], 0, 2, cv2.BORDER_CONSTANT)
                 for x in tiles]
        fn = "%03d_L%d_v%d.jpg" % (n, lid, vid)
        cv2.imwrite(os.path.join(OUT, fn), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
        out_rows.append((r, fn, lab, ""))
        if n % 20 == 0:
            print("  %d/%d" % (n, len(rows)), flush=True)

    cat = {"0": "反手", "1": "正手"}
    h = ["<!doctype html><meta charset=utf-8><title>击球帧核对</title>",
         "<style>body{font:14px system-ui,'Microsoft YaHei';margin:16px;background:#f4f1ea}"
         ".r{margin:0 0 18px}.i{margin:0 0 4px}.i b{font-size:15px}img{max-width:100%}</style>",
         "<h2>击球帧核对（%d 拍）</h2>" % len(out_rows),
         "<p>每行 6 张：程序算作击球时刻 t 的前 0.4 / 0.2 / 0.1 秒、<b style=color:red>t（红框）</b>、"
         "后 0.1 / 0.2 秒。绿线是骨架，<b>黄圈是持拍手腕</b>。右上角 LABEL = 组员标的时间落在这张附近。"
         "<br>请看：红框那张是不是拍子正好碰球？不是的话，真正的击球在哪张、或者根本不在这几张里。</p>"]
    for r, fn, lab, err in out_rows:
        lt = ("%.2f 秒" % lab["t_sec"]) if lab else "?"
        tech = lab["technique"] if lab else ""
        h.append("<div class=r><div class=i><b>标注 #%s</b> · 视频 %s · %s（%s）· "
                 "程序击球时刻 %.2f 秒 · 组员标的 %s %s</div>%s</div>" % (
                     r["label_id"], html.escape(r["video"]), cat.get(r.get("y"), ""),
                     html.escape(tech or ""), float(r["t"]), lt,
                     ("<b style=color:red>" + err + "</b>") if err else "",
                     ('<img src="%s" loading=lazy>' % fn) if fn else ""))
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write("\n".join(h))
    print("写好:", os.path.join(OUT, "index.html"))


if __name__ == "__main__":
    main()
