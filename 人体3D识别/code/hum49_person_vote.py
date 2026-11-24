# -*- coding: utf-8 -*-
"""任务-049 · 把 L5（`hum32_person.py`）的"多帧投票选人"搬到公开数据。

## 为什么重写

我原来在 OpenTT 上挑击球的人是**单帧猜**：击球帧手腕离球最近 → 击球帧 90% 没球坐标 →
退回画面中心 → 挑到裁判。后来加"台面左右 + 只留最大两个人"才勉强对，那是**构图先验**，不是识别。

而平台里 L5（`analysis/hum32_person.py`）早就解决了同一类问题，靠两条：
  **① 多个 anchor 帧投票，不靠单帧；② 按片段定，不按视频定。**
2026-11-07 的日志记着根因：同一个视频里的 anchor 画面本来就不是同一个人（v71 帧 20–44 属 track 2、
452–631 属 track 0），必须按片段投票。

## 这里的 anchor 怎么来（不需要人标）

公开数据没有第二套骨架可交叉验证，但有**球**。物理上只有一个人能"手贴球"：
击球那一刻球就在拍面上，持拍腕到球心 ≈ 拍长 + 手 ≈ 0.15–0.25 m，约 0.4–0.6 个躯干长；
而对手在球台另一端，球离他远得多（台长 2.74 m）。
所以 **"球在、且离某只腕足够近"的帧 = 天然 anchor**，而且天然只指向击球者。

判据用**躯干长归一化**（不写死像素）：d = min(左腕, 右腕) 到球的距离 / 躯干长，
d < D_ANCHOR 才算这一帧给这个 track 投一票，票重 1/max(d, 0.05)。

## 和 L5 一致的地方

- 归一化用"共同有效点 + 平均距离"那套，但这里改成躯干长归一化（YOLO 只有 COCO17，没有 Halpe26 的
  颈/髋中点，用两肩中点→两髋中点当躯干，和 2026-11-05 日志里定的口径一致）
- **片段内加权投票**，输出 ok / weak / tie / no_anchor 四档可信度，不只给一个 id
- 并列/险胜不硬凑，标出来让人看

## 验证（不靠"看着像"）

1. **和 v4 的框比 IoU**：v4 那批已经逐张叠图确认过人是挑对的，所以它是个可用的参照
   （注意：这不是真值，只是"另一套独立方法"）
2. **`side` 一致性**：扩充标注给了这一拍在台面左半还是右半。**side 不作为输入**，
   只用来事后检查选出来的人是不是站在那一半 —— 这是真正的独立检验。
3. 输出票型，`weak/tie` 的片段直接剔出统计，不硬用

用法（服务器，rv48 环境，纯 CPU）：
  /gemini/code/envs/rv48/bin/python hum49_person_vote.py \
      --jobs /gemini/code/zoo/rv49/out/jobs_r4.json \
      --ball /tmp/opentt_json --m2 /gemini/code/zoo/rv49/out/gvhmr4 \
      --out /gemini/code/zoo/rv49/out/vote.json
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

OPENTT = "/gemini/data-1/openttgames"
WEIGHTS = "/gemini/code/zoo/rv48/yolov8n-pose.pt"
D_ANCHOR = 0.70          # 球到腕的距离 / 躯干长，小于这个才算"手贴球"
NEAR_SRC = 2             # 球坐标在 120fps 上，网格帧允许 ±2 源帧就近取
IOU_TRACK = 0.25         # 关联阈值
MAX_GAP = 4              # 允许断几格


def log(m):
    print("[vote] %s" % m, flush=True)


def torso_len(kp, sc, thr=0.3):
    """两肩中点→两髋中点的像素长度（2026-11-05 日志定的口径）。"""
    need = [5, 6, 11, 12]
    if any(sc[j] < thr for j in need):
        return None
    sh = (kp[5] + kp[6]) / 2.0
    hp = (kp[11] + kp[12]) / 2.0
    d = float(np.linalg.norm(sh - hp))
    return d if d > 4.0 else None


def make_tracks(res):
    """极简关联：和上一格 IoU 最大的接上，接不上就新开一条。返回 [{box,kp,sc,frames}]。"""
    tracks = []
    last = {}                       # 轨迹下标 -> 最后出现的格号
    for t, r in enumerate(res):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        bx = r.boxes.xyxy.cpu().numpy()
        xy = r.keypoints.xy.cpu().numpy()
        cf = (r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None
              else np.ones((len(bx), 17)))
        used = set()
        cand = []
        for ti, tr in enumerate(tracks):
            if t - last[ti] > MAX_GAP:
                continue
            b0 = tr["box"][-1]
            inter = (np.maximum(0, np.minimum(b0[2], bx[:, 2]) - np.maximum(b0[0], bx[:, 0])) *
                     np.maximum(0, np.minimum(b0[3], bx[:, 3]) - np.maximum(b0[1], bx[:, 1])))
            a0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
            a = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
            iou = inter / np.maximum(a0 + a - inter, 1e-6)
            j = int(np.argmax(iou))
            cand.append((float(iou[j]), ti, j))
        cand.sort(reverse=True)
        for iou, ti, j in cand:
            if iou < IOU_TRACK or j in used:
                continue
            used.add(j)
            tracks[ti]["box"].append(bx[j])
            tracks[ti]["kp"].append(xy[j])
            tracks[ti]["sc"].append(cf[j])
            tracks[ti]["frames"].append(t)
            last[ti] = t
        for j in range(len(bx)):
            if j in used:
                continue
            tracks.append({"box": [bx[j]], "kp": [xy[j]], "sc": [cf[j]], "frames": [t]})
            last[len(tracks) - 1] = t
    # 丢掉太短的碎片（转播里路人/球童常常只出现几格）
    return [tr for tr in tracks if len(tr["frames"]) >= 8]


def ball_at(ball, src_frame, near=NEAR_SRC):
    best, bd = None, 10 ** 9
    for k, q in ball.items():
        if float(q.get("x", -1)) < 0:
            continue
        d = abs(int(k) - src_frame)
        if d <= near and d < bd:
            bd, best = d, (float(q["x"]), float(q["y"]))
    return best


def vote_clip(res, tracks, ball, f0, stride, side=None, width=1920,
              imp_idx=None, anchor_half=None, sigma_t=0.15):
    """imp_idx: 击球那一格的下标；anchor_half: 只在这 ±(格数) 内投票。

    为什么要收紧：窗口给到 ±1.2 s 是为了让跟踪有上下文，但**投票**只要击球前后那一下
    —— 拉长到整窗会把对手那一板也算进来（球在对方拍上时也满足"离腕很近"）。

    为什么还要**时间衰减**：只收窄窗口不够。实测（11-16，8 张叠图）±0.5 s 里球在
    对手拍上也停留了一小段，对手照样拿满票，结果系统性选成"上一个人"。
    所以票重要乘 exp(-0.5*((t-击球)/sigma_t)^2)：离击球 0.4 s 的票几乎归零。
    """
    votes, anchors, per_track = {}, 0, {}
    idx_in_track = {ti: {f: i for i, f in enumerate(tr["frames"])} for ti, tr in enumerate(tracks)}
    lo, hi = 0, len(res)
    if imp_idx is not None and anchor_half is not None:
        lo, hi = max(0, imp_idx - anchor_half), min(len(res), imp_idx + anchor_half + 1)
    for t in range(lo, hi):
        uv = ball_at(ball, f0 + t * stride)
        if uv is None:
            continue
        for ti, tr in enumerate(tracks):
            i = idx_in_track[ti].get(t)
            if i is None:
                continue
            kp, sc = tr["kp"][i], tr["sc"][i]
            tl = torso_len(kp, sc)
            if tl is None:
                continue
            ds = [float(np.hypot(kp[j, 0] - uv[0], kp[j, 1] - uv[1]))
                  for j in (9, 10) if sc[j] >= 0.3]
            if not ds:
                continue
            dn = min(ds) / tl
            per_track.setdefault(ti, []).append(round(dn, 3))
            if dn < D_ANCHOR:
                wt = 1.0
                if imp_idx is not None:
                    sec = (t - imp_idx) * stride / 120.0
                    wt = math.exp(-0.5 * (sec / sigma_t) ** 2)
                votes[ti] = votes.get(ti, 0.0) + wt / max(dn, 0.05)
                anchors += 1
    if not votes:
        return {"track": None, "confidence": "no_anchor", "votes": {},
                "n_anchor": 0, "per_track": per_track, "side_ok": None, "note": ""}

    order = sorted(votes.items(), key=lambda x: -x[1])
    top = order[0]
    conf = "ok"
    note = ""
    if len(order) > 1:
        r = top[1] / max(order[1][1], 1e-9)
        if r < 1.35:
            # 领先不明显：要么两人都在击球（对拉），要么球在两个拍之间
            conf = "weak"
            note = "第二候选 %.0f%% 票重" % (100.0 / r)
    # 选出来的人是不是站在标注说的那一半（side 不作为输入，只做检验）
    side_ok = None
    if side in ("left", "right"):
        tr = tracks[top[0]]
        cx = float(np.median([(b[0] + b[2]) / 2 for b in tr["box"]]))
        side_ok = (cx < width / 2) if side == "left" else (cx >= width / 2)
    # 选出来那个人在击球那一格的框（叠图核对用）
    box = None
    if imp_idx is not None:
        tr = tracks[top[0]]
        kk = int(np.argmin([abs(f - imp_idx) for f in tr["frames"]]))
        box = [float(x) for x in tr["box"][kk]]
    return {"track": int(top[0]), "confidence": conf, "note": note,
            "box": box,
            "votes": {str(k): round(v, 2) for k, v in order},
            "n_anchor": int(anchors), "side_ok": side_ok,
            "per_track_median_d": {str(k): float(np.median(v)) for k, v in per_track.items()},
            "n_frames": {str(k): len(t["frames"]) for k, t in enumerate(tracks)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--ball", default="/tmp/opentt_json")
    ap.add_argument("--m2", default="", help="v4 的 M2 目录，用来比 IoU（可选）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--half", type=int, default=144)
    ap.add_argument("--sigma", type=float, default=0.15,
                    help="时间衰减尺度（秒）：离击球这么远票重降到 1/e^0.5")
    ap.add_argument("--anchor-sec", type=float, default=0.5,
                    help="只在击球前后这么多秒内投票")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    jobs = json.load(open(a.jobs, encoding="utf-8"))
    # 同一 (video, frame) 去重
    seen, uniq = set(), []
    for j in jobs:
        k = (j["video"], int(j["frame"]))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(j)
    jobs = uniq[:a.limit] if a.limit else uniq
    log("%d 个片段（已去重）" % len(jobs))

    pose = YOLO(WEIGHTS)
    out = {}
    for k, j in enumerate(jobs, 1):
        v, fimp = j["video"], int(j["frame"])
        tag = "%s_%06d" % (v, fimp)
        f0 = fimp - a.half
        cap = cv2.VideoCapture(os.path.join(OPENTT, v + ".mp4"))
        if not cap.isOpened():
            log("%s 打不开" % v)
            continue
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f0))
        frames, i = [], 0
        while i < 2 * a.half + 1:
            ok, img = cap.read()
            if not ok:
                break
            if i % a.stride == 0:
                frames.append(img)
            i += 1
        cap.release()
        res = []
        for s in range(0, len(frames), 48):
            res += pose.predict(frames[s:s + 48], verbose=False, device="cpu")
        tracks = make_tracks(res)
        ball = json.load(open(os.path.join(a.ball, "%s_ball.json" % v), encoding="utf-8"))
        grid_fps = 120.0 / a.stride
        rec = vote_clip(res, tracks, ball, f0, a.stride, side=j.get("side"), width=W,
                        imp_idx=(fimp - f0) // a.stride,
                        anchor_half=int(round(a.anchor_sec * grid_fps)),
                        sigma_t=a.sigma)
        rec.update(video=v, frame=fimp, n_tracks=len(tracks), width=W)

        # 和 v4 的框比 IoU（v4 已逐张叠图确认过）
        # ⚠ 两者的格距不同（v4 是 4 帧一格、我们是 2 帧一格），**不能直接对索引**，
        #    要比"源帧号"：v4 的第 idx 格对应源帧 d["frames"][idx]。
        rec["iou_v4"] = None
        if a.m2:
            p = os.path.join(a.m2, "M2_%s.npz" % tag)
            if os.path.exists(p):
                d = np.load(p, allow_pickle=True)
                bb = d["bbx_xyxy"]
                idx = int(np.argmin(np.abs(d["frames"] - fimp)))
                b0 = bb[idx]
                src = int(d["frames"][idx])
                if rec["track"] is not None:
                    tr = tracks[rec["track"]]
                    kk = int(np.argmin([abs(f0 + t * a.stride - src) for t in tr["frames"]]))
                    b1 = tr["box"][tr["frames"].index(tr["frames"][kk])]
                    inter = (max(0, min(b0[2], b1[2]) - max(b0[0], b1[0])) *
                             max(0, min(b0[3], b1[3]) - max(b0[1], b1[1])))
                    a0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
                    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                    rec["iou_v4"] = round(float(inter / max(a0 + a1 - inter, 1e-6)), 3)
        out[tag] = rec
        log("[%d/%d] %-18s 选 track %s (%s) 票 %s 锚 %d 侧 %s iou_v4 %s"
            % (k, len(jobs), tag, rec["track"], rec["confidence"],
               rec["votes"], rec["n_anchor"], rec["side_ok"], rec["iou_v4"]))

    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in out.values() if r["confidence"] == "ok"]
    so = [r for r in ok if r["side_ok"] is not None]
    iv = [r for r in out.values() if r["iou_v4"] is not None]
    print()
    print("片段 %d；ok %d / weak %d / no_anchor %d"
          % (len(out), len(ok),
             sum(1 for r in out.values() if r["confidence"] == "weak"),
             sum(1 for r in out.values() if r["confidence"] == "no_anchor")))
    if so:
        print("与 side 一致：%d/%d = %.1f%%" % (sum(1 for r in so if r["side_ok"]), len(so),
                                             100.0 * sum(1 for r in so if r["side_ok"]) / len(so)))
    if iv:
        print("与 v4 框 IoU≥0.5 的：%d/%d；中位 IoU %.3f"
              % (sum(1 for r in iv if r["iou_v4"] >= 0.5), len(iv),
                 float(np.median([r["iou_v4"] for r in iv]))))
    print("写出 %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
