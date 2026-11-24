#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-020 第 3 步（上）：把 019 的 50 拍和这次新补的拍合成一张特征表。

算法完全照任务-013/019（import `fb_feat3d.body_frame` 和 `fb_features` 的 2D 那套），
数据源扩到三个目录：`_wb_011\clips`（011 留下的 28 拍）、`_wb_019\clips`（019 补的）、
`_wb_020\clips`（这次补的）。

**主考特征事先定死**：3D 用 `wl3` / `sw3`，2D 对照用 `wl2` / `sw2`。
其余特征（`el3`/`elf3`/`rot3`/`sh2`/`old`）照算，只进附表。

产物：`_wb_020\\feat_all.csv`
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
sys.path.insert(0, os.path.join(ROOT, "backend"))
import fb_feat3d as F3          # 013 的身体坐标系（只 import）   # noqa: E402
import fb_features as F2        # 013 的 Halpe26 / 躯干坐标        # noqa: E402

OUT = DATA_ROOT + "/_wb_020"
DIRS = [(DATA_ROOT + "/_wb_011\clips", "011"),
        (DATA_ROOT + "/_wb_019\clips", "019"),
        (os.path.join(OUT, "clips"), "020")]
WIN = 0.30
NOSE, NECK, RSH, REL, RWR, LSH, LEL, LWR, HIPM = 0, 1, 2, 3, 4, 5, 6, 7, 8


def sources_for(vid):
    out = []
    for base, tag in DIRS:
        pats = glob.glob(os.path.join(base, "%d_*_3d.npz" % vid)) + \
               glob.glob(os.path.join(base, "%d_3d.npz" % vid))
        for f3 in sorted(pats):
            name = os.path.basename(f3)
            if name.startswith("%d_p2_" % vid):
                continue
            kf = f3.replace("_3d.npz", "_kp.npz")
            if not os.path.exists(kf):
                continue
            d3 = np.load(f3, allow_pickle=True)
            dk = np.load(kf, allow_pickle=True)
            frames = np.asarray(dk["frames"]).astype(np.int64)
            out.append({"tag": "%s:%s" % (tag, name), "J": d3["joints3d"],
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
    os.makedirs(os.path.join(OUT, "clips"), exist_ok=True)
    import retrain_with_labels as R
    import technique_taxonomy as TX
    R.harvest_db()

    new_ids = {r["label_id"] for r in csv.DictReader(
        open(os.path.join(OUT, "pick.csv"), encoding="utf-8-sig"))}
    hands = {r["video_id"]: r for r in csv.DictReader(
        open(DATA_ROOT + "/_wb_013\hands.csv", encoding="utf-8-sig"))}

    cache, rows, miss = {}, [], []
    nose_pos = nose_all = 0
    sw3d = []
    for m in R.DB_MANIFEST:
        if TX.group_of(m["slug"]) not in ("正手", "反手"):
            continue
        vid = m["video_id"]
        if vid not in cache:
            cache[vid] = sources_for(vid)
        srcs = cache[vid]
        if not srcs:
            continue
        t = m.get("matched") if isinstance(m.get("matched"), (int, float)) else m.get("used")
        t = float(t)
        fps = srcs[0]["fps"]
        f_hit, f_pre = int(round(t * fps)), int(round((t - WIN) * fps))
        s = pick(srcs, f_hit, f_pre)
        if s is None:
            miss.append((vid, m["label_id"]))
            continue
        J, kp, sc = s["J"], s["kpts"], s["scores"]
        i, ip = s["idx"][f_hit], s["idx"][f_pre]
        k, k0 = J[i, :25], J[ip, :25]
        up, side, front, sw, shm = F3.body_frame(k)
        up0, side0, front0, sw0, shm0 = F3.body_frame(k0)
        nose_all += 1
        flip = float((k[NOSE] - k[NECK]) @ front) < 0
        nose_pos += not flip
        if flip:
            front, front0 = -front, -front0
        sw3d.append(sw)

        hand = (hands.get(str(vid)) or {}).get("hand_used", "right")
        sg = 1 if hand == "right" else -1
        wr, el = (RWR, REL) if sg > 0 else (LWR, LEL)

        def lat3(kk, ss, j, wid):
            return float((kk[j] - ((kk[RSH] + kk[LSH]) / 2)) @ ss) / wid

        side_s = side * sg
        rec = {"label_id": m["label_id"], "video_id": vid, "video": m["video"],
               "group": m["group"], "t": round(t, 3), "fps": round(fps, 3),
               "slug": m["slug"], "y": 1 if TX.group_of(m["slug"]) == "正手" else 0,
               "hand": hand, "sign": sg, "src": s["tag"],
               "is_new": int(str(m["label_id"]) in new_ids),
               "sw3d_m": round(sw, 4),
               "wl3": round(lat3(k, side_s, wr, sw), 4),
               "el3": round(lat3(k, side_s, el, sw), 4),
               "elf3": round(float((k[el] - shm) @ front) / sw, 4),
               "sw3": round(lat3(k, side_s, wr, sw) - lat3(k0, side0 * sg, wr, sw0), 4)}
        d1, d0 = k[RSH] - k[LSH], k0[RSH] - k0[LSH]
        a0 = float(np.arctan2(d0 @ front0, d0 @ side0))
        a1 = float(np.arctan2(d1 @ front0, d1 @ side0))
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        rec["rot3"] = round(float(da) * sg / WIN, 4)

        # 同一段片段的 2D（同人同帧）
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
        rows.append(rec)

    cols = ["label_id", "video_id", "video", "group", "t", "fps", "slug", "y", "hand",
            "sign", "src", "is_new", "sw3d_m",
            "wl3", "sw3", "el3", "elf3", "rot3", "wl2", "sw2", "el2", "rot2", "shw2", "old"]
    path = os.path.join(OUT, "feat_all.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    new = [r for r in rows if r["is_new"]]
    print("=== 合成后的特征表 ===")
    print("拍数 %d（正 %d / 反 %d），分组 %d，视频 %d"
          % (len(rows), sum(r["y"] for r in rows), sum(1 - r["y"] for r in rows),
             len({r["group"] for r in rows}), len({r["video_id"] for r in rows})))
    print("其中这次新增 %d（正 %d / 反 %d）；019 原有的 %d"
          % (len(new), sum(r["y"] for r in new), sum(1 - r["y"] for r in new),
             len(rows) - len(new)))
    print("来源：011 %d / 019 %d / 020 %d"
          % tuple(sum(1 for r in rows if r["src"].startswith(p)) for p in ("011", "019", "020")))
    print("鼻子朝前 %d/%d = %.1f%%" % (nose_pos, nose_all, 100.0 * nose_pos / max(nose_all, 1)))
    print("3D 肩宽中位 %.3f m（5–95%%: %.3f–%.3f）"
          % (float(np.median(sw3d)), float(np.percentile(sw3d, 5)),
             float(np.percentile(sw3d, 95))))
    print("没有 3D 覆盖的标注 %d 条（片头/缺片段）" % len(miss))
    print("写出 %s" % path)


if __name__ == "__main__":
    main()
