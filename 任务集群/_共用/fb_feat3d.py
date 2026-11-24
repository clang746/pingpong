#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-013 第 5 步：3D 身体特征（任务-011 片段覆盖到的拍）。

`joints3d` 是**原图相机坐标（米）**，前 25 个点是 OpenPose BODY_25：
0 鼻 1 颈 2 右肩 3 右肘 4 右腕 5 左肩 6 左肘 7 左腕 8 髋中 9 右髋 12 左髋。

身体坐标系完全从骨架自己搭（**不用球台 R、t**，尺度 k 和镜头漂移都影响不到）：
    上   = 颈 − 髋中
    侧   = 右肩 − 左肩，减掉在「上」方向的分量后归一
    前   = 上 × 侧，用鼻子验符号（鼻子朝前不足 90% 时改 侧 × 上）

特征（侧向、前方分量都 ÷ 3D 肩宽；3D 肩宽不会缩）：
    wl3  持拍腕侧向   sw3 挥拍方向（击球帧 − 前 0.3 s）
    el3  持拍肘侧向   elf3 持拍肘「前」向分量
    rot3 肩线绕「上」轴的转角：侧-前平面里 atan2，0.3 s 内的变化 × s ÷ 0.3

同一批拍用片段里的 `kpts` 按第 3 步的公式重算一遍 2D 特征，保证同人同帧。

产物：`_wb_013\\feat3d_subset.csv`
"""

import csv
import os
import sys

import numpy as np
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_features as F2                     # noqa: E402

OUT = DATA_ROOT + "/_wb_013"
CLIPS = DATA_ROOT + "/_wb_011\clips"
VIDS = (14, 65, 66, 70, 71, 72, 73, 74)
WIN = 0.30

# BODY_25
NOSE, NECK, RSH, REL, RWR, LSH, LEL, LWR, HIPM = 0, 1, 2, 3, 4, 5, 6, 7, 8


def body_frame(k):
    """(上, 侧, 前, 肩宽, 两肩中点)。k: (25,3)。"""
    up = k[NECK] - k[HIPM]
    up = up / (np.linalg.norm(up) + 1e-9)
    side = k[RSH] - k[LSH]
    side = side - (side @ up) * up
    side = side / (np.linalg.norm(side) + 1e-9)
    front = np.cross(up, side)
    front = front / (np.linalg.norm(front) + 1e-9)
    return up, side, front, float(np.linalg.norm(k[RSH] - k[LSH])), (k[RSH] + k[LSH]) / 2


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "strokes.csv"),
                                           encoding="utf-8-sig"))]
    hands = {r["video_id"]: r for r in csv.DictReader(
        open(os.path.join(OUT, "hands.csv"), encoding="utf-8-sig"))}

    out, qc = [], {"nose_pos": 0, "nose_all": 0, "flipped": {}, "sw3d": [],
                   "missing": {}}
    for vid in VIDS:
        cand = [r for r in rows if int(r["video_id"]) == vid and r["y"] in ("0", "1")]
        if not cand:
            continue
        f3 = os.path.join(CLIPS, "%d_3d.npz" % vid)
        fk = os.path.join(CLIPS, "%d_kp.npz" % vid)
        if not (os.path.exists(f3) and os.path.exists(fk)):
            qc["missing"][vid] = "片段文件缺失"
            continue
        d3 = np.load(f3, allow_pickle=True)
        dk = np.load(fk, allow_pickle=True)
        J = d3["joints3d"]
        kp = dk["kpts"].astype(np.float32)
        sc = dk["scores"].astype(np.float32)
        frames = np.asarray(dk["frames"]).astype(np.int64)
        fps = float(np.asarray(dk["fps"]).ravel()[0])
        fset = {int(f): i for i, f in enumerate(frames)}
        sk = F2.Skel({"kpts": kp, "scores": sc, "frames": frames, "fps": fps})
        hand = (hands.get(str(vid)) or {}).get("hand_used", "right")
        s = 1 if hand == "right" else -1

        # 先用整段片段验鼻子朝前的比例
        npos = ntot = 0
        for i in range(len(J)):
            _, side, front, sw, _ = body_frame(J[i, :25])
            v = float((J[i, NOSE] - J[i, NECK]) @ front)
            ntot += 1
            npos += v > 0
        frac = npos / max(ntot, 1)
        flip = frac < 0.9
        qc["flipped"][vid] = bool(flip)
        qc["nose_pos"] += npos
        qc["nose_all"] += ntot
        qc["sw3d"].extend([float(np.linalg.norm(J[i, RSH] - J[i, LSH]))
                           for i in range(0, len(J), max(1, len(J) // 50))])

        wr, el = (RWR, REL) if s > 0 else (LWR, LEL)
        for r in cand:
            t = float(r["t"])
            f_hit = int(round(t * fps))
            f_pre = int(round((t - WIN) * fps))
            if not all((f_hit + d) in fset for d in (-1, 0, 1)) or f_pre not in fset:
                qc.setdefault("out", []).append((vid, r["label_id"], f_hit))
                continue
            i, ip = fset[f_hit], fset[f_pre]
            k, k0 = J[i, :25], J[ip, :25]
            up, side, front, sw, shm = body_frame(k)
            if flip:
                front = -front
            up0, side0, front0, sw0, shm0 = body_frame(k0)
            if flip:
                front0 = -front0
            side_s = side * s          # 侧向轴按持拍手翻（左撇子整个反号）
            # 前向**不**乘 s：前方就是前方，翻了会把 elf3 的符号弄错

            if sw <= 1e-6 or sw0 <= 1e-6:
                qc.setdefault("out", []).append((vid, r["label_id"], f_hit))
                continue

            def lat3(kk, ss, j, wid):
                return float((kk[j] - ((kk[RSH] + kk[LSH]) / 2)) @ ss) / wid

            rec = {kk: r.get(kk, "") for kk in
                   ("label_id", "video_id", "video", "group", "session_key", "label_sec",
                    "t", "slug", "tech_cn", "cat", "y", "track_id", "work_dir")}
            rec.update({"hand": hand, "sign": s, "frame": f_hit, "fps": fps,
                        "sw3d_m": round(sw, 4), "front_flipped": int(flip),
                        "wl3": round(lat3(k, side_s, wr, sw), 4),
                        "el3": round(lat3(k, side_s, el, sw), 4),
                        "elf3": round(float((k[el] - shm) @ front) / sw, 4),
                        "sw3": round(lat3(k, side_s, wr, sw) - lat3(k0, side0 * s, wr, sw0), 4)})

            # 肩线绕「上」轴的转角：**以击球前那帧的侧-前平面为基准**。
            # 不能用当前帧自己的侧轴当基准 —— 侧轴就是从这条肩线搭出来的，角度恒为 0。
            # 平面用**未翻**的解剖侧 / 前，最后再 × s（规格就是这么写的）。
            d1 = k[RSH] - k[LSH]
            d0 = k0[RSH] - k0[LSH]
            a0 = float(np.arctan2(d0 @ front0, d0 @ side0))
            a1 = float(np.arctan2(d1 @ front0, d1 @ side0))
            da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi      # 折到 (−π, π]
            rec["rot3"] = round(float(da) * s / WIN, 4)

            # ---- 同一批拍重算 2D（用片段里的 kpts）----
            s2 = s if hand in ("right", "left") else 1
            wr2, el2_ = (F2.R_WR, F2.R_EL) if s2 > 0 else (F2.L_WR, F2.L_EL)
            ih = sk.row_at_sec(t, [F2.L_SH, F2.R_SH, F2.NECK, F2.HIPM, wr2, el2_])
            ip2 = sk.row_at_sec(t - WIN, [F2.L_SH, F2.R_SH, F2.NECK, F2.HIPM, wr2, el2_])
            for c in ("wl2", "sw2", "el2", "rot2", "shw2", "old"):
                rec[c] = ""
            if ih is not None:
                kk = kp[ih]
                lat, up2, tl, shm2 = F2.torso(kk, s2)
                swp = float(np.linalg.norm(kk[F2.R_SH] - kk[F2.L_SH]))
                if tl > 1e-6:
                    rec["wl2"] = round(float((kk[wr2] - shm2) @ lat) / tl, 4)
                    rec["el2"] = round(float((kk[el2_] - shm2) @ lat) / tl, 4)
                if swp > 1e-6:
                    rec["old"] = round(float((kk[wr2, 0] - shm2[0]) / swp), 4)
                if ip2 is not None:
                    k0b = kp[ip2]
                    lat0, _, tl0, shm0b = F2.torso(k0b, s2)
                    if tl0 > 1e-6 and tl > 1e-6:
                        rec["sw2"] = round(rec["wl2"] - float((k0b[wr2] - shm0b) @ lat0) / tl0, 4)
                        rec["shw2"] = round(swp / tl - float(np.linalg.norm(
                            k0b[F2.R_SH] - k0b[F2.L_SH])) / tl0, 4)
                ia = sk.row_at_sec(t - WIN, [F2.L_SH, F2.R_SH])
                if ia is not None:
                    angs = []
                    for f in range(int(round((t - WIN) * fps)), int(round(t * fps)) + 1):
                        j = fset.get(f)
                        if j is None or sc[j, F2.L_SH] < F2.CONF or sc[j, F2.R_SH] < F2.CONF:
                            continue
                        angs.append((f, F2.shoulder_angle(kp[j])))
                    if len(angs) >= 2:
                        fl = np.array([a[0] for a in angs], dtype=float)
                        av = np.unwrap(np.array([a[1] for a in angs]))
                        dt = (fl[-1] - fl[0]) / fps
                        if dt > 1e-6:
                            rec["rot2"] = round(float(av[-1] - av[0]) * s2 / dt, 4)
            out.append(rec)

    cols = ["label_id", "video_id", "video", "group", "session_key", "label_sec", "t",
            "frame", "fps", "slug", "tech_cn", "cat", "y", "track_id", "hand", "sign",
            "wl3", "sw3", "el3", "elf3", "rot3", "sw3d_m", "front_flipped",
            "wl2", "sw2", "el2", "rot2", "shw2", "old", "work_dir"]
    path = os.path.join(OUT, "feat3d_subset.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    print("=== 3D 子集 ===")
    print("进子集的拍 %d（正 %d / 反 %d），覆盖场次 %d"
          % (len(out), sum(1 for r in out if r["y"] == "1"),
             sum(1 for r in out if r["y"] == "0"), len({r["group"] for r in out})))
    print("鼻子朝前 %d/%d = %.1f%%（目标 ≥90%%）"
          % (qc["nose_pos"], qc["nose_all"], 100.0 * qc["nose_pos"] / max(qc["nose_all"], 1)))
    print("flip 前向的场次：%s" % {k: v for k, v in qc["flipped"].items() if v})
    print("3D 肩宽中位 %.3f m（目标 0.30–0.45）" % float(np.median(qc["sw3d"])))
    print("因帧不全被排除 %d 条：%s" % (len(qc.get("out", [])), qc.get("out", [])[:12]))
    print("缺片段：%s" % qc["missing"])
    for k in ("wl3", "sw3", "el3", "elf3", "rot3", "wl2", "sw2", "rot2"):
        for lab, nm in (("1", "正手"), ("0", "反手")):
            a = [float(r[k]) for r in out if r["y"] == lab and r.get(k, "") != ""]
            if a:
                print("%-5s %s n=%2d 中位 %+.3f" % (k, nm, len(a), float(np.median(a))))
    print("写出 %s" % path)


if __name__ == "__main__":
    main()
