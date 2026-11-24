# -*- coding: utf-8 -*-
"""把 persons.npz 的框按时间表重映射到 30fps 帧号（给重采样后的 GVHMR 用）。

原因：重采样视频是 K 帧 @30fps，而平台 persons.npz 是源帧率的。batch 用框裁人，
必须把框按 src_frame 索引重采样成 K 行，否则帧数对不上。

输出：/gemini/data-1/pose58/v{vid}_persons.npz（键名与平台一致：fr_i/kp_i/sc_i）
用法：python rv58_pose_remap.py --vids 105,113
"""
import argparse
import json
import os

import numpy as np

POSE = "/gemini/data-1/pose"
OUT = "/gemini/data-1/pose58"
TB = "/gemini/data-1/wb058/timebase_fast.json"


def remap_one(vid, tb):
    src = os.path.join(POSE, "v%d_persons.npz" % vid)
    if not os.path.exists(src):
        print("v%-4d !! 缺 persons" % vid)
        return None
    d = tb["v%d" % vid]
    src_idx = np.asarray([int(r[2]) for r in d["rows"]], np.int64)
    P = np.load(src, allow_pickle=True)
    ids = sorted(int(k.split("_")[1]) for k in P.files if k.startswith("fr_"))
    out = {}
    for i in ids:
        fr = np.asarray(P["fr_%d" % i], np.int64)
        kp = np.asarray(P["kp_%d" % i], np.float64)
        sc = np.asarray(P["sc_%d" % i], np.float64)
        # 源帧号 → 在该 track 采样点上的最近邻取值
        order = np.argsort(fr)
        fr_s, kp_s, sc_s = fr[order], kp[order], sc[order]
        pos = np.clip(np.searchsorted(fr_s, src_idx), 0, len(fr_s) - 1)
        out["fr_%d" % i] = np.arange(len(src_idx), dtype=np.int64)      # 重采样后是连续帧号
        out["kp_%d" % i] = kp_s[pos]
        out["sc_%d" % i] = sc_s[pos]
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, "v%d_persons.npz" % vid)
    np.savez_compressed(dst, **out)
    print("v%-4d tracks=%s → %d 帧 %s" % (vid, ids, len(src_idx), dst))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", required=True)
    a = ap.parse_args()
    tb = json.load(open(TB, encoding="utf-8"))
    for v in a.vids.split(","):
        remap_one(int(v), tb)


if __name__ == "__main__":
    main()
