#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-019 第 3 步（上）：在扩大后的拍上重算 2D / 3D 身体特征。

算法**照抄任务-013**（`fb_feat3d.py` 的 `body_frame` + 同一套公式），
只是数据源变成「已经有 3D 的 `_wb_011\\clips\\<vid>_3d.npz`」+「这次补传的
`_wb_019\\clips\\<vid>_s<i>_3d.npz`」两批拼起来。013 的文件一行没改。

每拍的来源选择：谁的 `frames` 同时含「击球帧 ±1」和「击球前 0.3 秒那帧」就用谁；
2D 也用同一段片段的 `kpts` 重算，保证同人同帧（和 013 一致）。

产物：`_wb_019\\feat3d_all.csv`
"""

import csv
import glob
import os
import sys

import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import fb_feat3d as F3          # 013 的身体坐标系（只 import，不改）  # noqa: E402
import fb_features as F2        # 013 的 Halpe26 / 躯干坐标 / 置信度      # noqa: E402

OUT = DATA_ROOT + "/_wb_019"
C011 = DATA_ROOT + "/_wb_011\clips"
C019 = os.path.join(OUT, "clips")
WIN = 0.30

NOSE, NECK, RSH, REL, RWR, LSH, LEL, LWR, HIPM = 0, 1, 2, 3, 4, 5, 6, 7, 8


def sources_for(vid):
    """该视频所有可用的 3D 片段：[(frames_set, J, kp dict, tag)]"""
    out = []
    for base, tag in ((C011, "011"), (C019, "019")):
        for f3 in sorted(glob.glob(os.path.join(base, "%d_*_3d.npz" % vid)) +
                         glob.glob(os.path.join(base, "%d_3d.npz" % vid))):
            name = os.path.basename(f3)
            if name.startswith("%d_p2_" % vid):
                continue                      # 013 明确不用另一个人的那份
            kf = f3.replace("_3d.npz", "_kp.npz")
            if not os.path.exists(kf):
                continue
            d3 = np.load(f3, allow_pickle=True)
            dk = np.load(kf, allow_pickle=True)
            frames = np.asarray(dk["frames"]).astype(np.int64)
            out.append({"f3": f3, "tag": tag + ":" + name, "J": d3["joints3d"],
                        "frames": frames, "idx": {int(f): i for i, f in enumerate(frames)},
                        "kpts": dk["kpts"].astype(np.float32),
                        "scores": dk["scores"].astype(np.float32),
                        "fps": float(np.asarray(dk["fps"]).ravel()[0])})
    return out


def pick(srcs, f_hit, f_pre):
    for s in srcs:
        if all((f_hit + d) in s["idx"] for d in (-1, 0, 1)) and f_pre in s["idx"]:
            return s
    return None


def main():
    os.makedirs(C019, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "list.csv"),
                                           encoding="utf-8-sig"))]
    hands = {r["video_id"]: r for r in csv.DictReader(
        open(os.path.join(DATA_ROOT + "/_wb_013", "hands.csv"), encoding="utf-8-sig"))}

    cache, out = {}, []
    nose_pos = nose_all = 0
    sw3d = []
    miss = []
    for r in rows:
        vid = int(r["video_id"])
        if vid not in cache:
            cache[vid] = sources_for(vid)
        srcs = cache[vid]
        fps = float(r["fps"])
        t = float(r["t"])
        f_hit = int(round(t * fps))
        f_pre = int(round((t - WIN) * fps))
        s = pick(srcs, f_hit, f_pre)
        if s is None:
            miss.append((vid, r["label_id"], f_hit))
            continue
        J, kp, sc = s["J"], s["kpts"], s["scores"]
        i, ip = s["idx"][f_hit], s["idx"][f_pre]
        k, k0 = J[i, :25], J[ip, :25]

        up, side, front, sw, shm = F3.body_frame(k)
        up0, side0, front0, sw0, shm0 = F3.body_frame(k0)
        # 鼻子朝前自检（按帧算，累计到全局）
        v = float((k[NOSE] - k[NECK]) @ front)
        nose_all += 1
        nose_pos += v > 0
        flip = v < 0
        if flip:
            front, front0 = -front, -front0
        sw3d.append(sw)

        hand = (hands.get(str(vid)) or {}).get("hand_used", "right")
        sg = 1 if hand == "right" else -1
        wr, el = (RWR, REL) if sg > 0 else (LWR, LEL)

        def lat3(kk, ss, j, wid):
            return float((kk[j] - ((kk[RSH] + kk[LSH]) / 2)) @ ss) / wid

        side_s = side * sg
        rec = {kk: r.get(kk, "") for kk in
               ("label_id", "video_id", "video", "group", "t", "frame", "fps",
                "slug", "y", "hand", "in_3d")}
        rec.update({"src": s["tag"], "sign": sg, "sw3d_m": round(sw, 4),
                    "front_flipped": int(flip),
                    "wl3": round(lat3(k, side_s, wr, sw), 4),
                    "el3": round(lat3(k, side_s, el, sw), 4),
                    "elf3": round(float((k[el] - shm) @ front) / sw, 4),
                    "sw3": round(lat3(k, side_s, wr, sw) - lat3(k0, side0 * sg, wr, sw0), 4)})
        d1, d0 = k[RSH] - k[LSH], k0[RSH] - k0[LSH]
        a0 = float(np.arctan2(d0 @ front0, d0 @ side0))
        a1 = float(np.arctan2(d1 @ front0, d1 @ side0))
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        rec["rot3"] = round(float(da) * sg / WIN, 4)

        # ---- 同一段片段的 2D（同人同帧）----
        sk = F2.Skel({"kpts": kp, "scores": sc, "frames": s["frames"], "fps": s["fps"]})
        wr2, el2_ = (F2.R_WR, F2.R_EL) if sg > 0 else (F2.L_WR, F2.L_EL)
        for c in ("wl2", "sw2", "el2", "rot2", "shw2", "old"):
            rec[c] = ""
        ih = sk.row_at_sec(t, [F2.L_SH, F2.R_SH, F2.NECK, F2.HIPM, wr2, el2_])
        ip2 = sk.row_at_sec(t - WIN, [F2.L_SH, F2.R_SH, F2.NECK, F2.HIPM, wr2, el2_])
        if ih is not None:
            kk = kp[ih]
            lat, up2, tl, shm2 = F2.torso(kk, sg)
            swp = float(np.linalg.norm(kk[F2.R_SH] - kk[F2.L_SH]))
            if tl > 1e-6:
                rec["wl2"] = round(float((kk[wr2] - shm2) @ lat) / tl, 4)
                rec["el2"] = round(float((kk[el2_] - shm2) @ lat) / tl, 4)
            if swp > 1e-6:
                rec["old"] = round(float((kk[wr2, 0] - shm2[0]) / swp), 4)
            if ip2 is not None:
                k0b = kp[ip2]
                lat0, _, tl0, shm0b = F2.torso(k0b, sg)
                if tl0 > 1e-6 and tl > 1e-6:
                    rec["sw2"] = round(rec["wl2"] - float((k0b[wr2] - shm0b) @ lat0) / tl0, 4)
                    rec["shw2"] = round(swp / tl - float(np.linalg.norm(
                        k0b[F2.R_SH] - k0b[F2.L_SH])) / tl0, 4)
            ia = sk.row_at_sec(t - WIN, [F2.L_SH, F2.R_SH])
            if ia is not None:
                angs = []
                for f in range(int(round((t - WIN) * s["fps"])), int(round(t * s["fps"])) + 1):
                    j = s["idx"].get(f)
                    if j is None or sc[j, F2.L_SH] < F2.CONF or sc[j, F2.R_SH] < F2.CONF:
                        continue
                    angs.append((f, F2.shoulder_angle(kp[j])))
                if len(angs) >= 2:
                    fl = np.array([a[0] for a in angs], dtype=float)
                    av = np.unwrap(np.array([a[1] for a in angs]))
                    dt = (fl[-1] - fl[0]) / s["fps"]
                    if dt > 1e-6:
                        rec["rot2"] = round(float(av[-1] - av[0]) * sg / dt, 4)
        out.append(rec)

    cols = ["label_id", "video_id", "video", "group", "t", "frame", "fps", "slug", "y",
            "hand", "sign", "src", "sw3d_m", "front_flipped",
            "wl3", "sw3", "el3", "elf3", "rot3", "wl2", "sw2", "el2", "rot2", "shw2", "old"]
    path = os.path.join(OUT, "feat3d_all.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    print("=== 扩样本后的 3D 特征 ===")
    print("拍数 %d（正 %d / 反 %d），场次 %d"
          % (len(out), sum(1 for r in out if r["y"] == "1"),
             sum(1 for r in out if r["y"] == "0"), len({r["group"] for r in out})))
    print("来源：011 %d 拍 / 019 %d 拍"
          % (sum(1 for r in out if r["src"].startswith("011")),
             sum(1 for r in out if r["src"].startswith("019"))))
    print("鼻子朝前 %d/%d = %.1f%%" % (nose_pos, nose_all, 100.0 * nose_pos / max(nose_all, 1)))
    print("3D 肩宽中位 %.3f m（%.3f–%.3f）"
          % (float(np.median(sw3d)), float(np.percentile(sw3d, 5)), float(np.percentile(sw3d, 95))))
    print("取不到片段的 %d 条：%s" % (len(miss), miss))
    print("写出 %s" % path)


if __name__ == "__main__":
    main()
