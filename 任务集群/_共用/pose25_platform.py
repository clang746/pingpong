#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-025：把平台现有的骨架（rtmlib BodyWithFeet balanced）在挑中的帧上取出来。

不重跑 —— 平台算好的 `*_keypoints.npz` 就是 balanced 模型的输出，
按帧号取对应行即可（同一帧、同一模型、同一预处理）。

产物：`_wb_025\\res_platform\\balanced.npz`
"""

import csv
import glob
import os

import numpy as np
from paths import DATA_ROOT

OUT = DATA_ROOT + "/_wb_025"
frames = list(csv.DictReader(open(os.path.join(OUT, "frames", "index.csv"),
                                  encoding="utf-8-sig")))


def main():
    dst = os.path.join(OUT, "res_platform")
    os.makedirs(dst, exist_ok=True)
    byv = {}
    for r in frames:
        byv.setdefault(int(r["video_id"]), []).append(r)
    kk, ss = [], []
    for r in frames:
        vid = int(r["video_id"])
        if vid not in byv or "cache" not in byv[vid]:
            con = __import__("sqlite3").connect(
                "file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro", uri=True)
            wd = con.execute("SELECT work_dir FROM videos WHERE id=?", (vid,)).fetchone()[0]
            con.close()
            f = glob.glob(os.path.join(wd, "*_keypoints.npz"))[0]
            d = np.load(f, allow_pickle=True)
            byv[vid] = {"cache": {int(fr): i for i, fr in enumerate(np.asarray(d["frames"]))},
                        "k": d["kpts"].astype(np.float32),
                        "s": d["scores"].astype(np.float32)}
        c = byv[vid]
        i = c["cache"].get(int(r["frame"]))
        if i is None:
            kk.append(np.zeros((26, 2), np.float32))
            ss.append(np.zeros((26,), np.float32))
        else:
            kk.append(c["k"][i])
            ss.append(c["s"][i])

    np.savez(os.path.join(dst, "balanced.npz"), kpts=np.array(kk), scores=np.array(ss),
             files=np.array([r["file"] for r in frames]))
    n_ok = sum(1 for s in ss if s.max() > 0.3)
    print("平台 balanced：%d 帧，%d 帧有检出，平均置信度 %.3f"
          % (len(kk), n_ok, float(np.mean([s.mean() for s in ss]))))


if __name__ == "__main__":
    main()
