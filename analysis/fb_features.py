#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-013 第 2、3 步：定持拍手 + 算 2D 身体坐标系特征。

第 2 步 持拍手
    `subjects` 里有 chosen=1 的视频（1、4、31、65）直接用库里的 `racket_hand`；
    其余按数据推：标注拍前后各 0.3 秒内，左腕 / 右腕速度中位数谁快谁是持拍手。
    视频 65 有两个 chosen，取 `track_id=0`（main 骨架跟的是它）。
    符号 s：右手 +1、左手 −1（左撇子整个侧向反号，按持拍手统一，不按朝向镜像）。

第 3 步 2D 特征（画面内搭躯干坐标，距离一律除躯干长 = 颈到髋中）
    wl2  腕侧向   (持拍腕 − 两肩中点)·侧向轴 ÷ 躯干长
    sw2  挥拍方向 wl2(击球帧) − wl2(击球前 0.3 s)
    el2  肘侧向   (持拍肘 − 两肩中点)·侧向轴 ÷ 躯干长
    rot2 肩线转速 画面肩线角 atan2(dy,dx) unwrap 后 0.3 s 内的变化 × s ÷ 0.3
    shw2 肩宽变化 视宽(肩宽÷躯干长) 击球帧 − 0.3 s 前
    old  老方法   (持拍腕 x − 两肩中点 x) ÷ 肩宽，只用画面 x

Halpe26：0 鼻 5 左肩 6 右肩 7 左肘 8 右肘 9 左腕 10 右腕 11 左髋 12 右髋 18 颈 19 髋中
置信度 < 0.3 的帧不用，前后最近的有效帧顶上（±3 帧），都没有就记缺失。

产物：`_wb_013\\hands.csv`、`_wb_013\\feat2d.csv`
"""

import csv
import glob
import os
import sys

import numpy as np
OUT = r"E:\pingpong_data\_wb_013"
CONF = 0.3
NEAR = 3                 # 击球帧前后几帧内找有效帧
WIN = 0.30               # 前后窗口（秒）

# Halpe26
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, NECK, HIPM = 11, 12, 18, 19


def load_kp(work_dir):
    fs = glob.glob(os.path.join(work_dir, "*_keypoints.npz"))
    if not fs:
        return None
    d = np.load(fs[0], allow_pickle=True)
    return {"kpts": d["kpts"].astype(np.float32),
            "scores": d["scores"].astype(np.float32),
            "frames": np.asarray(d["frames"]).astype(np.int64),
            "fps": float(np.asarray(d["fps"]).ravel()[0]),
            "path": fs[0]}


class Skel:
    """一段视频的骨架，带帧号→行号索引和逐帧置信。"""

    def __init__(self, d):
        self.k = d["kpts"]
        self.s = d["scores"]
        self.frames = d["frames"]
        self.fps = d["fps"]
        self.idx = {int(f): i for i, f in enumerate(self.frames)}
        self.n = len(self.frames)

    def row_near(self, frame, joints):
        """frame ±NEAR 帧内，离 frame 最近、且 joints 全部置信的一行；没有返回 None。"""
        for off in range(0, NEAR + 1):
            for f in ((frame,) if off == 0 else (frame - off, frame + off)):
                i = self.idx.get(int(f))
                if i is not None and all(self.s[i, j] >= CONF for j in joints):
                    return i
        return None

    def row_at_sec(self, t, joints):
        return self.row_near(int(round(t * self.fps)), joints)


def torso(kp, s):
    """返回 (侧向轴单位向量, 上向轴, 躯干长, 两肩中点)。"""
    lsh, rsh = kp[L_SH], kp[R_SH]
    neck, hipm = kp[NECK], kp[HIPM]
    lat = rsh - lsh
    n = np.linalg.norm(lat)
    lat = lat / n if n > 1e-6 else np.array([1.0, 0.0])
    up = hipm - neck
    nu = np.linalg.norm(up)
    up = up / nu if nu > 1e-6 else np.array([0.0, 1.0])
    tl = float(np.linalg.norm(neck - hipm))
    return lat * s, up, tl, (lsh + rsh) / 2.0


def shoulder_angle(kp):
    d = kp[R_SH] - kp[L_SH]
    return float(np.arctan2(d[1], d[0]))


# --------------------------------------------------------------- 持拍手 ----
def infer_hand(sk, times, min_ratio=1.0):
    """标注拍前后 0.3 s 内，左右腕速度中位数谁快谁是持拍手。返回 (hand, 左速, 右速)。

    `min_ratio` > 1 时是**敏感性检查**用：两只手腕的速度比不到这个数就不敢判左手，
    退回右手（人群里绝大多数是右手）。默认 1.0 = 任务单的原口径。
    """
    sp = {L_WR: [], R_WR: []}
    for j in (L_WR, R_WR):
        for t in times:
            f0 = int(round((t - WIN) * sk.fps))
            f1 = int(round((t + WIN) * sk.fps))
            for fa in range(f0, f1):
                ia, ib = sk.idx.get(fa), sk.idx.get(fa + 1)
                if ia is None or ib is None:
                    continue
                if sk.s[ia, j] < CONF or sk.s[ib, j] < CONF:
                    continue
                sp[j].append(float(np.linalg.norm(sk.k[ib, j] - sk.k[ia, j])) * sk.fps)
    sl = float(np.median(sp[L_WR])) if sp[L_WR] else 0.0
    sr = float(np.median(sp[R_WR])) if sp[R_WR] else 0.0
    if sl <= 0 and sr <= 0:
        return "unknown", sl, sr
    hand = "right" if sr >= sl else "left"
    if hand == "left" and sl < min_ratio * sr:
        hand = "right"          # 差得不够多，不判左手
    return hand, sl, sr


def db_hands():
    """库里记的持拍手：{video_id: hand}。视频 65 取 track_id=0。"""
    import sqlite3
    con = sqlite3.connect("file:E:/pingpong_data/platform/pingpong.db?mode=ro",
                          uri=True, timeout=30)
    out, detail = {}, {}
    for vid, tid, hand in con.execute(
            "SELECT video_id, track_id, racket_hand FROM subjects "
            "WHERE chosen=1 ORDER BY video_id, track_id"):
        if hand not in ("right", "left"):
            continue
        detail.setdefault(vid, []).append((tid, hand))
        if vid not in out:
            out[vid] = hand            # 先到的是 track_id 最小的
    con.close()
    return out, detail


# ------------------------------------------------------------------ 主 ----
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-ratio", type=float, default=1.0,
                    help="左腕速度至少是右腕的几倍才判左手（敏感性检查用）")
    ap.add_argument("--suffix", default="", help="输出文件后缀")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(OUT, "strokes.csv"),
                                    encoding="utf-8-sig")))
    for r in rows:
        r["t"] = float(r["t"])

    by_vid = {}
    for r in rows:
        by_vid.setdefault(int(r["video_id"]), []).append(r)

    dbh, dbdetail = db_hands()

    skels, hands, hand_rows = {}, {}, []
    for vid, rs in sorted(by_vid.items()):
        wd = rs[0]["work_dir"]
        d = load_kp(wd)
        if d is None:
            print("!! 视频 %s 没有 *_keypoints.npz：%s" % (vid, wd))
            continue
        sk = Skel(d)
        skels[vid] = sk
        times = [r["t"] for r in rs]
        inf, sl, sr = infer_hand(sk, times, a.min_ratio)
        db_v = dbh.get(vid)
        use = db_v or inf
        hands[vid] = use
        hand_rows.append({
            "video_id": vid,
            "video": rs[0]["video"],
            "group": rs[0]["group"],
            "n_strokes": len(rs),
            "fps": sk.fps,
            "n_frames": sk.n,
            "db_hand": db_v or "",
            "db_detail": ";".join("t%d=%s" % x for x in dbdetail.get(vid, [])),
            "inferred": inf,
            "wl_med_px_s": round(sl, 2),
            "wr_med_px_s": round(sr, 2),
            "hand_used": use,
            "source": "subjects" if db_v else "inferred",
            "agree": "" if not db_v else ("1" if db_v == inf else "0"),
            "sign": 1 if use == "right" else (-1 if use == "left" else 0),
        })

    with open(os.path.join(OUT, "hands%s.csv" % a.suffix), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(hand_rows[0].keys()))
        w.writeheader()
        w.writerows(hand_rows)

    # ---- 第 3 步 ----
    out, miss = [], {k: 0 for k in ("wl2", "sw2", "el2", "rot2", "shw2", "old")}
    torso_lens, view_widths = [], []
    for vid, rs in sorted(by_vid.items()):
        sk = skels.get(vid)
        if sk is None:
            continue
        s = 1 if hands[vid] == "right" else (-1 if hands[vid] == "left" else 0)
        wr, el = (R_WR, R_EL) if s >= 0 else (L_WR, L_EL)
        for r in rs:
            t = r["t"]
            rec = {k: "" for k in ("wl2", "sw2", "el2", "rot2", "shw2", "old")}
            rec.update({k: r[k] for k in ("label_id", "video_id", "video", "group",
                                          "session_key", "label_sec", "t", "t_src",
                                          "slug", "tech_cn", "cat", "y", "track_id",
                                          "skel", "work_dir", "stored_path")})
            rec["sign"] = s
            rec["hand"] = hands[vid]
            rec["frame"] = int(round(t * sk.fps))

            i_hit = sk.row_at_sec(t, [L_SH, R_SH, NECK, HIPM, wr, el])
            i_pre = sk.row_at_sec(t - WIN, [L_SH, R_SH, NECK, HIPM, wr, el])
            if i_hit is None:
                for k in ("wl2", "sw2", "el2", "rot2", "shw2", "old"):
                    miss[k] += 1
                rec["note"] = "击球帧±%d 内没有有效帧" % NEAR
                out.append(rec)
                continue

            kp = sk.k[i_hit]
            lat, up, tl, shm = torso(kp, s)
            torso_lens.append(tl)
            sw_px = float(np.linalg.norm(kp[R_SH] - kp[L_SH]))
            rec["torso_px"] = round(tl, 1)
            rec["shoulder_px"] = round(sw_px, 1)
            if tl > 1e-6:
                view_widths.append(sw_px / tl)

            def lat_of(j):
                return float((kp[j] - shm) @ lat)

            if tl > 1e-6:
                rec["wl2"] = round(lat_of(wr) / tl, 4)
                rec["el2"] = round(lat_of(el) / tl, 4)
            if sw_px > 1e-6:
                rec["old"] = round((kp[wr, 0] - shm[0]) / sw_px, 4)

            if i_pre is not None and tl > 1e-6:
                kp0 = sk.k[i_pre]
                lat0, up0, tl0, shm0 = torso(kp0, s)
                wl2_0 = float((kp0[wr] - shm0) @ lat0) / tl0 if tl0 > 1e-6 else None
                if wl2_0 is not None and rec["wl2"] != "":
                    rec["sw2"] = round(rec["wl2"] - wl2_0, 4)
                if tl0 > 1e-6:
                    vw0 = float(np.linalg.norm(kp0[R_SH] - kp0[L_SH])) / tl0
                    rec["shw2"] = round(sw_px / tl - vw0, 4)

            # 肩线转速：unwrap 后取 0.3 s 内的变化
            ia = sk.row_at_sec(t - WIN, [L_SH, R_SH])
            if ia is not None:
                fs = [f for f in range(int(round((t - WIN) * sk.fps)),
                                       int(round(t * sk.fps)) + 1)]
                ang, ok = [], True
                for f in fs:
                    j = sk.idx.get(f)
                    if j is None or sk.s[j, L_SH] < CONF or sk.s[j, R_SH] < CONF:
                        continue
                    ang.append((f, shoulder_angle(sk.k[j])))
                if len(ang) >= 2:
                    fl = np.array([a[0] for a in ang], dtype=float)
                    av = np.unwrap(np.array([a[1] for a in ang]))
                    dt = (fl[-1] - fl[0]) / sk.fps
                    if dt > 1e-6:
                        rec["rot2"] = round(float(av[-1] - av[0]) * s / dt, 4)
            for k in ("wl2", "sw2", "el2", "rot2", "shw2", "old"):
                if rec.get(k) == "":
                    miss[k] += 1
            out.append(rec)

    cols = ["label_id", "video_id", "video", "group", "session_key", "label_sec", "t",
            "t_src", "frame", "slug", "tech_cn", "cat", "y", "track_id", "skel",
            "hand", "sign", "wl2", "sw2", "el2", "rot2", "shw2", "old",
            "torso_px", "shoulder_px", "work_dir", "stored_path", "note"]
    for r in out:
        r.setdefault("note", "")
    path = os.path.join(OUT, "feat2d%s.csv" % a.suffix)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)

    # ---- 对账打印 ----
    print("=== 持拍手（逐段）===")
    print("%-4s %-26s %-22s %7s %7s %8s %8s %-8s %-9s %s"
          % ("vid", "video", "group", "L速", "R速", "库", "推", "用", "来源", "一致"))
    for h in hand_rows:
        print("%-4s %-26s %-22s %7.1f %7.1f %8s %8s %-8s %-9s %s"
              % (h["video_id"], h["video"][:26], str(h["group"])[:22],
                 h["wl_med_px_s"], h["wr_med_px_s"], h["db_hand"] or "-",
                 h["inferred"], h["hand_used"], h["source"], h["agree"] or "-"))
    print()
    print("=== 特征分布 ===")
    print("躯干长中位数 %.1f px" % float(np.median(torso_lens)))
    print("视宽÷躯干长 中位数 %.3f（目标 0.3–1.0）" % float(np.median(view_widths)))
    print("每列缺失：%s（共 %d 拍）" % (miss, len(out)))

    def q(v, name):
        a = np.array([float(x) for x in v if x != ""], dtype=float)
        if not len(a):
            print("%-6s 无数据" % name)
            return
        print("%-6s n=%3d  中位 %+.3f  25%% %+.3f  75%% %+.3f"
              % (name, len(a), np.median(a), np.percentile(a, 25), np.percentile(a, 75)))

    for k in ("wl2", "sw2", "el2", "rot2", "shw2", "old"):
        for lab, nm in ((1, "正手"), (0, "反手")):
            q([r.get(k, "") for r in out if r["y"] == str(lab)], "%s %s" % (k, nm))
    print()
    print("写出 %s（%d 行）" % (path, len(out)))


if __name__ == "__main__":
    main()
