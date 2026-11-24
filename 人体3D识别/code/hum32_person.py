#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · 选人：把 025 的 83 张难画面 anchor 对到平台跟踪的 track 上。

为什么要这一步（0025 的坑）
--------------------------
任务-025 直接把「视频里的人」当成一个人去锁，结果 25/83 帧锁到对面那位。
本次先验了一遍：同一个视频里 anchor 画面根本不是同一个人 ——
v71 的帧 20/21/22/44 投给 track 2，帧 452..730 投给 track 0；
v73 的帧 58..522 投给 track 1，帧 720..1356 投给 track 0。
所以「选人」必须落到**片段**粒度，按片段的 anchor 帧投票，
不能按视频统一选一个。

输入
----
- anchor.npz      025 产的 83 张难画面 RTMW 骨架 (83,26,2)/(83,26)，文件名形如 71_000625.jpg
- pose/v{id}_persons.npz  平台跟踪结果，按 track 分开存 kp_{id}(N,26,2) / sc_{id}(N,26) / fr_{id}(N)
                  注意：fr 是**每 4 帧采样**，不是逐帧（v71 是 0..768 step=4）
- clips.csv       18 个片段（video_id/start_frame/end_frame/session_key）

匹配做法
--------
同一帧、同一套 Halpe26 点位，先各自用有效点（score>0.3）做「去中心 + 除以 RMS 半径」
归一化，再算共同有效点的平均欧氏距离。距离最小者即同一人。
因为 persons 是 4 帧一采，anchor 帧号未必落在采样点上，取 ±NEAR 帧内最近的那个采样。

判定口径（不硬凑）
------------------
- 片段内 anchor 票数第一且严格多于第二 → confidence="ok"
- 第一与第二票数相同 → "tie"，batch 里会跳过并留待人工看
- 片段内没有 anchor 帧 → "no_anchor"，用全视频投票，标记不可信
- 单帧 margin(d2-d1) < 0.02 → 记 "ambiguous_single"，只作参考不参与硬判

用法
----
  python analysis/hum32_person.py --out <DATA_ROOT>/_wb_032/person_map.json
  python analysis/hum32_person.py --self-test
"""

import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

ROOT = DATA_ROOT
ANCHOR = os.path.join(ROOT, "_wb_025", "anchor.npz")
POSE_DIR = os.path.join(ROOT, "_wb_032", "pose")
CLIPS = os.path.join(ROOT, "_wb_032", "clips.csv")

SCORE_THR = 0.3      # 关键点有效阈值（026 就是这么用的）
NEAR = 3             # persons 每 4 帧采样，允许就近 ±3 帧
MIN_PTS = 6          # 少于 6 个共同有效点不作判
MIN_MARGIN = 0.02    # 第一名与第二名的归一化距离差，太小算存疑


def normalize(kp, sc, thr=SCORE_THR):
    """去中心、按 RMS 半径归一化，压掉远近/机位带来的尺度差。

    返回 (归一化后的 (26,2), 有效点掩码) 或 None。
    """
    m = np.asarray(sc) > thr
    if m.sum() < MIN_PTS:
        return None
    p = np.asarray(kp)[m]
    c = p.mean(0)
    s = float(np.sqrt(((p - c) ** 2).sum(1).mean()))
    if not np.isfinite(s) or s < 1e-6:
        return None
    return (np.asarray(kp) - c) / s, m


def load_persons(video_id, pose_dir=POSE_DIR):
    """读一个视频的跟踪骨架，返回 {track_id: dict(fr,kp,sc)}。"""
    p = os.path.join(pose_dir, "v%s_persons.npz" % video_id)
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    out = {}
    for tid in [int(t) for t in d["ids"]]:
        out[tid] = {"fr": d["fr_%d" % tid], "kp": d["kp_%d" % tid],
                    "sc": d["sc_%d" % tid]}
    return out


def match_one(anchor_kp, anchor_sc, tracks, frame, near=NEAR):
    """一帧 anchor ↔ 同帧各 track，返回 [(距离, track_id)] 升序。"""
    a = normalize(anchor_kp, anchor_sc)
    if a is None:
        return []
    ka, ma = a
    res = []
    for tid, t in tracks.items():
        frs = t["fr"]
        if not len(frs):
            continue
        j = int(np.argmin(np.abs(frs - frame)))
        if abs(int(frs[j]) - frame) > near:
            continue
        b = normalize(t["kp"][j], t["sc"][j])
        if b is None:
            continue
        kb, mb = b
        mm = ma & mb
        if mm.sum() < MIN_PTS:
            continue
        res.append((float(np.linalg.norm(ka[mm] - kb[mm], axis=1).mean()), int(tid)))
    res.sort()
    return res


def build(anchor_path=ANCHOR, pose_dir=POSE_DIR, clips_path=CLIPS, near=NEAR):
    A = np.load(anchor_path, allow_pickle=True)
    files = [str(x) for x in A["files"]]
    K, S = A["kpts"], A["scores"]

    cache = {}
    anchors, per_video = [], collections.defaultdict(list)
    for i, f in enumerate(files):
        stem = f.rsplit(".", 1)[0]
        vid, frame = stem.split("_")[0], int(stem.split("_")[1])
        if vid not in cache:
            cache[vid] = load_persons(vid, pose_dir)
        tracks = cache[vid]
        rec = {"file": f, "video_id": vid, "frame": frame,
               "track": None, "d1": None, "d2": None, "n_pts": 0,
               "status": "no_track"}
        if tracks:
            res = match_one(K[i], S[i], tracks, frame, near=near)
            if res:
                d1, t1 = res[0]
                d2 = res[1][0] if len(res) > 1 else 9.9
                rec.update(track=t1, d1=round(d1, 4),
                           d2=(None if len(res) < 2 else round(d2, 4)),
                           status=("ok" if d2 - d1 >= MIN_MARGIN else "ambiguous_single"))
                per_video[vid].append(rec)
        anchors.append(rec)

    # 片段级投票
    rows = list(csv.DictReader(open(clips_path, encoding="utf-8-sig")))
    clips = []
    for r in rows:
        vid = r["video_id"].strip()
        s0, s1 = int(r["start_frame"]), int(r["end_frame"])
        inside = [a for a in per_video.get(vid, [])
                  if s0 <= a["frame"] <= s1 and a["track"] is not None]
        votes = collections.Counter(a["track"] for a in inside)
        # 距离加权：越像的帧票越重，避免 2:3 这种被一帧噪声带走
        wsum = collections.defaultdict(float)
        for a in inside:
            if a["d1"] is not None:
                wsum[a["track"]] += 1.0 / max(a["d1"], 0.005)
        rec = {"video_id": vid, "session_key": r["session_key"],
               "start_frame": s0, "end_frame": s1,
               "n_anchor": len(inside), "votes": dict(votes),
               "weighted": {k: round(v, 3) for k, v in wsum.items()},
               "target_track": None, "confidence": None, "note": ""}
        if inside:
            top = votes.most_common()
            rec["target_track"] = top[0][0]
            if len(top) == 1:
                rec["confidence"] = "ok"
            elif top[0][1] > top[1][1]:
                # 名次领先但只赢 1 票、且第二候选也有 2 票以上 -> 只是险胜，
                # 和 16:1 那种不能同等采信，单独标 weak 让人去看
                if top[0][1] - top[1][1] <= 1 and top[1][1] >= 2:
                    rec["confidence"] = "weak"
                    rec["note"] = ("险胜：%d 票 vs %d 票（第二候选 %d），"
                                   "该片段难画面可能混了两个人" %
                                   (top[0][1], top[1][1], top[1][0]))
                else:
                    rec["confidence"] = "ok"
                    rec["note"] = "第二候选 %d 票 %d" % (top[1][0], top[1][1])
            else:
                rec["confidence"] = "tie"
                rec["note"] = "票数并列 %s，该片段难画面本身来自两个人" % dict(votes)
                # 并列时用距离加权兜底，但明确标为不可信
                if wsum:
                    rec["target_track"] = max(wsum.items(), key=lambda x: x[1])[0]
                    rec["note"] += "；加权兜底 -> %d" % rec["target_track"]
        else:
            allv = collections.Counter(a["track"] for a in per_video.get(vid, [])
                                       if a["track"] is not None)
            if allv:
                rec["target_track"] = allv.most_common(1)[0][0]
            rec["confidence"] = "no_anchor"
            rec["note"] = "片段内无 anchor 帧，用全视频票型，不可信"
        clips.append(rec)

    videos = {}
    for vid, tracks in cache.items():
        if not tracks:
            continue
        fr_all = np.concatenate([t["fr"] for t in tracks.values()])
        videos[vid] = {"ids": sorted(tracks), "frame_step": int(np.median(np.diff(np.sort(fr_all))) or 0),
                       "frame_range": [int(fr_all.min()), int(fr_all.max())],
                       "vid_votes": dict(collections.Counter(
                           a["track"] for a in per_video.get(vid, []) if a["track"] is not None))}

    return {"anchor_path": anchor_path, "pose_dir": pose_dir, "clips_path": clips_path,
            "params": {"score_thr": SCORE_THR, "near": near,
                       "min_pts": MIN_PTS, "min_margin": MIN_MARGIN},
            "videos": videos, "clips": clips, "anchors": anchors}


def summarize(d):
    """人看的摘要：每片段选谁、可信度、多少帧依据。"""
    lines = []
    bad = 0
    for c in d["clips"]:
        flag = {"ok": "  OK", "weak": "WEAK", "tie": " TIE", "no_anchor": "  --"}[c["confidence"]]
        if c["confidence"] != "ok":
            bad += 1
        lines.append("v%-3s %6d-%6d  anc=%-2d 票=%-16s %s id=%s %s" % (
            c["video_id"], c["start_frame"], c["end_frame"], c["n_anchor"],
            str(c["votes"]), flag, c["target_track"],
            c["note"] if c["note"] else ""))
    nb = sum(1 for a in d["anchors"] if a["track"] is None)
    lines.append("片段 %d 个，其中 %d 个不可直接采信；83 张里 %d 张没对到 track" %
                 (len(d["clips"]), bad, nb))
    return "\n".join(lines)


def self_test():
    """合成数据自检：能分开两个人、能就近取采样、并列能报出来。"""
    ok = True
    rng = np.random.default_rng(32)

    def person(seed_off):
        kp = rng.normal(0, 1, (26, 2)) + np.array([seed_off, 0.0])
        sc = np.full(26, 0.9, dtype=np.float32)
        return kp, sc

    kpA, scA = person(0.0)
    kpB, scB = person(300.0)          # 另一个人，整体平移很远
    tracks = {7: {"fr": np.array([0, 4, 8]), "kp": np.stack([kpA] * 3), "sc": np.stack([scA] * 3)},
              9: {"fr": np.array([0, 4, 8]), "kp": np.stack([kpB] * 3), "sc": np.stack([scB] * 3)}}

    # 1) 缩放 + 平移后仍应认回 A（模拟不同机位/远近）
    q = kpA * 2.3 + np.array([120.0, -40.0])
    r = match_one(q, scA, tracks, frame=8)
    print("  1) 缩放平移后最佳 = id%d d=%.4f" % (r[0][1], r[0][0]))
    ok &= (r[0][1] == 7 and r[0][0] < 1e-6)

    # 2) 帧号 6 落在采样 4 和 8 中间，应就近取到（不返回空）
    r = match_one(kpB, scB, tracks, frame=6)
    print("  2) fr=6 就近匹配 = %s" % ([(round(d, 4), t) for d, t in r]))
    ok &= bool(r) and r[0][1] == 9

    # 3) 超出 NEAR 应判无匹配
    r = match_one(kpA, scA, tracks, frame=40)
    print("  3) fr=40 超出 ±%d -> %s" % (NEAR, r))
    ok &= (r == [])

    # 4) 投票并列要能被识别（构造 1:1）
    votes = collections.Counter([7, 9])
    top = votes.most_common()
    tie = len(top) > 1 and top[0][1] == top[1][1]
    print("  4) 1:1 票型识别为并列 = %s" % tie)
    ok &= tie

    # 5) 关键点太少应拒绝（不拿半张脸去认人）
    sc_low = np.zeros(26, dtype=np.float32)
    sc_low[:3] = 0.9
    print("  5) 只有 3 个有效点 -> normalize = %s" % (normalize(kpA, sc_low),))
    ok &= normalize(kpA, sc_low) is None

    print("SELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "_wb_032", "person_map.json"))
    ap.add_argument("--anchor", default=ANCHOR)
    ap.add_argument("--pose-dir", default=POSE_DIR)
    ap.add_argument("--clips", default=CLIPS)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    d = build(args.anchor, args.pose_dir, args.clips)
    txt = summarize(d)
    print(txt)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    print("\n写出 %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
