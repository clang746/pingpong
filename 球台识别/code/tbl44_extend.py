# -*- coding: utf-8 -*-
"""把 9 场无人标场次接入 044 管线（回答「未检出台面的怎么办」）。

背景：千问跑批/清晰度筛选/精化都只覆盖了有人标的 20 场；
另有 9 场无人标从未进管线。本脚本为其补齐数据基础：

  · 7 场有原视频（lessons__026, students__007/012/014/015/017/018）
    → 从视频抽 16 张清晰帧（与 tbl44_frames 同款规则简化版），
      写 data/<场次>/f*.jpg，更新 sharp_filter.json；
  · ball_trajectory__front：原视频丢失，用 reference_analysis 里的 3 张关键帧；
  · wang_demo：视频文件丢失、无任何底图 → 无法处理（如实报告）。

同时把 video_path/W/H 补进 tbl44_index.json（只补缺，不覆盖已有值）。

用法：python analysis/tbl44_extend.py
"""
import glob
import json
import os
import sqlite3
import sys

import cv2
import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbl44_geom as G      # noqa: E402

OUT = DATA_ROOT + "/_wb_044"
W36 = DATA_ROOT + "/_wb_036"
DB = DATA_ROOT + "/platform/pingpong.db"
MAXW = 1280
N_KEEP = 16

TARGETS = [
    "lessons__026_601dc2", "students__007_506d9b", "students__012_360902",
    "students__014_5339ba", "students__015_7c69e6", "students__017_376c93",
    "students__018_c3d918",
]
KF_TARGET = "ball_trajectory__front"     # 用 reference_analysis 的关键帧
DEAD = "wang_demo"


def sharpness(gray):
    g = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def extract_video(vpath, ddir, n_keep=N_KEEP):
    """从视频抽帧：均匀 48 个候选 → 按清晰度保留前 n_keep（时间上打散）。"""
    cap = cv2.VideoCapture(vpath)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 8:
        cap.release()
        return []
    pos = np.unique(np.linspace(0, n - 2, 48).astype(int))
    cand = []
    for p in pos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(p))
        ok, im = cap.read()
        if not ok or im is None:
            continue
        h, w = im.shape[:2]
        if w > MAXW:
            s = MAXW / w
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cand.append((int(p), im, sharpness(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))))
    cap.release()
    cand.sort(key=lambda x: -x[2])
    top = cand[:n_keep]
    top.sort(key=lambda x: x[0])          # 按帧号存盘
    os.makedirs(ddir, exist_ok=True)
    keep = []
    for p, im, s in top:
        fp = os.path.join(ddir, "f%06d.jpg" % p)
        cv2.imwrite(fp, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        keep.append(dict(path=fp.replace("\\", "/"), sharp=round(s, 1)))
    return keep


def main():
    sess = json.load(open(os.path.join(W36, "sessions.json"), encoding="utf-8"))
    idxp = os.path.join(OUT, "tbl44_index.json")
    idx = json.load(open(idxp, encoding="utf-8"))
    sfp = os.path.join(OUT, "diag", "sharp_filter.json")
    sharp = json.load(open(sfp, encoding="utf-8"))
    sfm = {r["sk"]: r for r in sharp}

    done, skipped = [], []
    for sk in TARGETS + [KF_TARGET]:
        meta = sess.get(sk) or {}
        vid = meta.get("video_id")
        d = os.path.join(OUT, "data", G.dir_of(sk))
        keep = []
        note = ""
        if sk == KF_TARGET:
            # front：原视频丢失，用 reference_analysis 的关键帧
            kfs = sorted(glob.glob(os.path.join(
                DATA_ROOT + "/reference_analysis/backhand_push_block",
                "ball_trajectory__front*", "ball_trajectory__front*_kf*.jpg")))
            os.makedirs(d, exist_ok=True)
            for i, p in enumerate(kfs):
                im = G.imread_safe(p)
                if im is None:
                    continue
                h, w = im.shape[:2]
                if w > MAXW:
                    s = MAXW / w
                    im = cv2.resize(im, None, fx=s, fy=s,
                                    interpolation=cv2.INTER_AREA)
                fp = os.path.join(d, "kf%02d.jpg" % i)
                cv2.imwrite(fp, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                keep.append(dict(path=fp.replace("\\", "/"),
                                 sharp=round(sharpness(cv2.cvtColor(
                                     im, cv2.COLOR_BGR2GRAY)), 1)))
            note = "关键帧 %d 张" % len(keep)
        else:
            # 视频路径：平台库
            con = sqlite3.connect(DB)
            row = con.execute("select stored_path from videos where id=?",
                              (vid,)).fetchone()
            con.close()
            vp = row[0] if row else None
            if not vp or not os.path.exists(vp):
                skipped.append((sk, "视频不存在 %s" % vp))
                continue
            keep = extract_video(vp, d)
            note = "视频抽帧 %d 张" % len(keep)
            if sk in idx and not idx[sk].get("video_path"):
                idx[sk]["video_path"] = vp
            if sk in idx and not idx[sk].get("W"):
                idx[sk]["W"] = meta.get("W", 0)
                idx[sk]["H"] = meta.get("H", 0)
        if len(keep) < 3:
            skipped.append((sk, "可用帧不足(%d)" % len(keep)))
            continue
        if not (idx.get(sk) or {}).get("W"):
            im0 = G.imread_safe(keep[0]["path"])
            if im0 is not None:
                idx.setdefault(sk, {})["W"] = im0.shape[1]
                idx[sk]["H"] = im0.shape[0]
        top = max(k["sharp"] for k in keep)
        row = dict(sk=sk, dir=d, n_total=len(keep), n_keep=len(keep),
                   n_drop=0, threshold=round(0.45 * top, 1), top=round(top, 1),
                   med_sharp=None, best=dict(keep[0]) if False else
                   max(keep, key=lambda k: k["sharp"]),
                   keep=keep, drop=[], note=note)
        if sk in sfm:
            sfm[sk].update(row)
        else:
            sharp.append(row)
        done.append((sk, note))
        print("%-26s %s" % (sk, note))

    json.dump(idx, open(idxp, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(sharp, open(sfp, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n完成 %d 场，跳过 %d 场" % (len(done), len(skipped)))
    for sk, why in skipped:
        print("  跳过 %-24s %s" % (sk, why))
    if DEAD not in [s for s, _ in skipped]:
        print("  跳过 %-24s 视频文件丢失且无任何底图（无法处理）" % DEAD)


if __name__ == "__main__":
    main()
