#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-028 第 5 步：量自检数字（没有人工真值，只能用「按道理应该怎样」来查）。

用法：

    python analysis/sam28_check.py --out <sam28_run 的输出目录> \
        --video /gemini/data-1/videos/v14.mp4 [--persons ...] [--corners-csv ...] [--video-id 14]

读 `<out>/masks.jsonl.gz`、`per_frame.csv`、`meta.json`，另读 persons.npz 和四角，
写出 `<out>/check.json`。所有数字都是**代理指标**，最终以用户看核对网页为准。

量的东西（对应任务单第 5 步的 1–5 条）：

1. 人的掩码面积稳不稳：和前后 1 秒的滚动中位数比，超出 0.5–1.5 倍算异常帧；
2. 关键点落在自己掩码里的比例（只算置信度 ≥0.5 的点，掩码外扩 3 px），
   按部位分开报；同时报落进**对方**掩码的比例（>0.2 记「编号可能对调」）；
3. 跟丢率：骨架说人在（≥10 个点置信度>0.5）但掩码面积是 0 的帧占多少；
4. 球台：覆盖率（recall）、精度（prec）、交并比；掩码中心点相对开头的漂移曲线；
5. 交叉、遮挡：两人骨架框交并比>0.05 的时段、髋以下一半落在球台里的时段，
   报这些时段两人掩码互相重叠的面积，以及交叉后 1 秒内「落在自己掩码里」的比例
   和交叉前比变了多少。
"""

import argparse
import csv
import gzip
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from video_io import open_video   # noqa: E402

FOOT_IDX = [15, 16, 20, 21, 22, 23, 24, 25]
PARTS = {
    "head": [0, 1, 2, 3, 4, 17],
    "torso": [5, 6, 11, 12, 18, 19],
    "elbow": [7, 8],
    "wrist": [9, 10],
    "knee_ankle": [13, 14, 15, 16, 20, 21, 22, 23, 24, 25],
}


def load_meta(out):
    with open(os.path.join(out, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def load_masks(out):
    """返回逐帧记录 {frame: {obj: {"area","bbox","rle"}}} 与帧顺序。"""
    per = {}
    with gzip.open(os.path.join(out, "masks.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            per.setdefault(int(r["frame"]), {})[r["obj"]] = r
    return per


def decode(rle):
    from pycocotools import mask as mask_utils
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    m = mask_utils.decode({"size": rle["size"], "counts": counts})
    return m.astype(np.uint8)


def bbox_iou(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah; bx1, by1 = bx0 + bw, by0 + bh
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax1, bx1), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / max(1e-9, aw * ah + bw * bh - inter)


def kp_rate(mask, kp, sc, idxs=None, thr=0.5, dilate=3):
    sel = sc >= thr
    if idxs is not None:
        sel = sel & np.isin(np.arange(len(sc)), idxs)
    if sel.sum() == 0 or mask is None:
        return None
    m = cv2.dilate(mask, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    p = np.round(kp[sel]).astype(int)
    h, w = m.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if ok.sum() == 0:
        return None
    return float(np.mean([m[p[i, 1], p[i, 0]] > 0 for i in range(len(p)) if ok[i]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--persons", default="")
    ap.add_argument("--corners-csv", default="")
    ap.add_argument("--video-id", type=int, default=None)
    args = ap.parse_args()

    meta = load_meta(args.out)
    fps = meta["fps"]
    per = load_masks(args.out)
    frames = sorted(per)
    if not frames:
        raise SystemExit("masks.jsonl.gz 是空的")

    # ---- 骨架
    persons_path = args.persons
    vid = args.video_id or meta.get("video_id")
    if not persons_path and vid is not None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(args.video)))
        p = os.path.join(root, "pose", "v%s_persons.npz" % vid)
        if os.path.isfile(p):
            persons_path = p
    tracks, track_by_id = {}, {}
    if persons_path and os.path.isfile(persons_path):
        d = np.load(persons_path)
        for i in [int(x) for x in d["ids"]]:
            tracks[i] = {"kp": d["kp_%d" % i], "sc": d["sc_%d" % i],
                         "fr": d["fr_%d" % i].astype(np.int64)}
        pm = meta.get("person_prompt", {})
        pids = pm.get("player_ids") or []
        for k, name in zip(pids, ("P0", "P1")):
            if k in tracks:
                track_by_id[name] = k

    # ---- 四角
    corners = None
    if args.corners_csv and vid is not None:
        sys.path.insert(0, HERE)
        import sam28_run as R
        corners, _ = R.corners_from_csv(args.corners_csv, vid)
    quad = None
    if corners is not None:
        quad = np.ascontiguousarray(corners.astype(np.float32)).reshape(-1, 1, 2)

    H, W = meta["height"], meta["width"]

    # ---- 输出格式硬校验（任务单第 3 步「对的样子」）
    n_obj = len({o for f in per for o in per[f]})
    fmt = {"rows": sum(len(per[f]) for f in per),
           "expected_rows": len(frames) * n_obj,
           "objects": sorted({o for f in per for o in per[f]}),
           "rle_bad": 0, "area_mismatch": 0}
    for f in frames[::max(1, len(frames) // 40)]:      # 抽样 40 帧校验，省时间
        for o, rec in per[f].items():
            m = decode(rec["rle"])
            if m.shape != (H, W):
                fmt["rle_bad"] += 1
            if int(m.sum()) != int(rec["area"]):
                fmt["area_mismatch"] += 1

    # ---- 逐帧解码，算面积/中心/重叠/关键点
    area = {"P0": [], "P1": [], "table": []}
    tsec = []
    centroid = {"table": [], "P0": [], "P1": []}
    kp_in = {"P0": [], "P1": []}           # 每项 (frame, part->rate, own_rate)
    cross = {"P0": [], "P1": []}
    overlap = []                            # (frame, overlap_px) 两人掩码重叠
    boxiou = []                             # (frame, iou) 骨架框交并比
    hip_in_table = []                       # (frame, 比例)
    table_sc = []                           # (frame, iou, recall, prec)

    track_frame_index = {}
    for name, tid in track_by_id.items():
        t = tracks[tid]
        track_frame_index[name] = {int(f): j for j, f in enumerate(t["fr"])}

    for f in frames:
        tsec.append(f / fps)
        objs = per[f]
        masks = {}
        for name in ("P0", "P1", "table"):
            if name in objs:
                area[name].append(objs[name]["area"])
                masks[name] = decode(objs[name]["rle"])
                if name == "table":
                    m = masks[name]
                    ys, xs = np.where(m > 0)
                    centroid[name].append((float(xs.mean()), float(ys.mean()))
                                          if len(xs) else (np.nan, np.nan))
            else:
                area[name].append(0)
                if name == "table":
                    centroid[name].append((np.nan, np.nan))
        # 两人掩码重叠
        if "P0" in masks and "P1" in masks:
            overlap.append((f, int(((masks["P0"] > 0) & (masks["P1"] > 0)).sum())))
        # 球台三个数
        if quad is not None and "table" in masks:
            q = np.zeros((H, W), np.uint8)
            cv2.fillPoly(q, [quad.astype(np.int32)], 1)
            m = masks["table"] > 0
            inter = int((m & (q > 0)).sum()); ma = int(m.sum()); qa = int((q > 0).sum())
            table_sc.append((f, inter / max(1, ma + qa - inter),
                             inter / max(1, qa), inter / max(1, ma)))
        # 关键点
        for name, tid in track_by_id.items():
            j = track_frame_index[name].get(f)
            if j is None:
                continue
            kp, sc = tracks[tid]["kp"][j], tracks[tid]["sc"][j]
            own = kp_rate(masks.get(name), kp, sc)
            parts = {k: kp_rate(masks.get(name), kp, sc, idxs=v) for k, v in PARTS.items()}
            other = "P1" if name == "P0" else "P0"
            cr = kp_rate(masks.get(other), kp, sc)
            kp_in[name].append((f, own, parts))
            cross[name].append((f, cr))
            # 人框（骨架外接框）
        # 骨架框交并比（采样帧）
        if len(track_by_id) == 2 and all(n in track_frame_index for n in ("P0", "P1")):
            j0 = track_frame_index["P0"].get(f); j1 = track_frame_index["P1"].get(f)
            if j0 is not None and j1 is not None:
                b0 = _bbox(tracks[track_by_id["P0"]]["kp"][j0], tracks[track_by_id["P0"]]["sc"][j0])
                b1 = _bbox(tracks[track_by_id["P1"]]["kp"][j1], tracks[track_by_id["P1"]]["sc"][j1])
                if b0 is not None and b1 is not None:
                    boxiou.append((f, bbox_iou(b0, b1)))
        # 髋以下一半落在球台里
        if quad is not None and len(track_by_id) == 2:
            for name, tid in track_by_id.items():
                j = track_frame_index[name].get(f)
                if j is None:
                    continue
                kp, sc = tracks[tid]["kp"][j], tracks[tid]["sc"][j]
                idxs = [11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24, 25]
                pts = [kp[i] for i in idxs if sc[i] >= 0.3]
                if not pts:
                    continue
                inside = sum(1 for p in pts
                             if cv2.pointPolygonTest(quad, (float(p[0]), float(p[1])), False) >= 0)
                hip_in_table.append((f, inside / len(pts), name))

    # ---- 1. 面积稳不稳
    def roll_abnormal(series, win):
        s = np.array(series, np.float64)
        ab = np.zeros(len(s), bool)
        for i in range(len(s)):
            a = max(0, i - win); b = min(len(s), i + win + 1)
            med = np.median(s[a:b])
            if med <= 0:
                ab[i] = s[i] > 0
            else:
                ab[i] = (s[i] < 0.5 * med) or (s[i] > 1.5 * med)
        return ab

    win = int(round(fps))
    area_stats = {}
    for name in ("P0", "P1", "table"):
        ab = roll_abnormal(area[name], win)
        area_stats[name] = {
            "median": int(np.median(area[name])) if area[name] else 0,
            "abnormal_frac": round(float(ab.mean()), 4) if len(ab) else None,
            "_ab": ab,
        }
    zero = {n: int((np.array(area[n]) == 0).sum()) for n in area}

    # 交叉、遮挡时段
    cross_segs = _segments([f for f, v in boxiou if v > 0.05], fps)
    occ_segs = _segments([f for f, v, _ in hip_in_table if v >= 0.5], fps)
    excl = set()
    for segs in (cross_segs, occ_segs):
        for t0, t1 in segs:
            excl.update(range(int(t0 * fps), int(t1 * fps) + 1))
    area_stats2 = {}
    for name in ("P0", "P1"):
        ab = area_stats[name]["_ab"]
        keep = [i for i, f in enumerate(frames) if f not in excl]
        area_stats2[name] = round(float(ab[keep].mean()), 4) if keep else None

    # ---- 2. 关键点
    kp_sum = {}
    for name in ("P0", "P1"):
        vals = [v for _, v, _ in kp_in[name] if v is not None]
        parts = {}
        for k in PARTS:
            pv = [p[k] for _, _, p in kp_in[name] if p.get(k) is not None]
            parts[k] = round(float(np.median(pv)), 4) if pv else None
        cr = [v for _, v in cross[name] if v is not None]
        kp_sum[name] = {
            "kp_in_median": round(float(np.median(vals)), 4) if vals else None,
            "kp_in_by_part": parts,
            "cross_mask_median": round(float(np.median(cr)), 4) if cr else None,
            "cross_mask_gt02_frames": [int(f) for f, v in cross[name]
                                      if v is not None and v > 0.2][:50],
            "n_sampled_frames": len(vals),
        }

    # ---- 3. 跟丢率
    lost = {}
    for name in ("P0", "P1"):
        tid = track_by_id.get(name)
        if tid is None:
            lost[name] = None
            continue
        t = tracks[tid]
        idx_area = {f: i for i, f in enumerate(frames)}
        n_present = n_lost = 0
        for j, f in enumerate(t["fr"]):
            if int((t["sc"][j] > 0.5).sum()) < 10:
                continue
            i = idx_area.get(int(f))
            if i is None:
                continue
            n_present += 1
            if area[name][i] == 0:
                n_lost += 1
        lost[name] = round(n_lost / n_present, 4) if n_present else None

    # ---- 4. 球台
    table_stat = {"frames_with_mask": int(sum(1 for a in area["table"] if a > 0)),
                  "zero_area_frames": zero["table"]}
    if table_sc:
        arr = np.array([[s[1], s[2], s[3]] for s in table_sc], np.float64)
        first = [s for s in table_sc if s[0] <= fps]
        table_stat.update({
            "iou_median": round(float(np.median(arr[:, 0])), 4),
            "recall_median": round(float(np.median(arr[:, 1])), 4),
            "prec_median": round(float(np.median(arr[:, 2])), 4),
            "recall_first1s_median": round(float(np.median(
                [s[2] for s in first])), 4) if first else None,
        })
    # 漂移
    c0 = None
    drifts = []
    for f, (x, y) in zip(frames, centroid["table"]):
        if np.isnan(x):
            continue
        if c0 is None:
            c0 = (x, y)
        drifts.append((f, float(np.hypot(x - c0[0], y - c0[1]))))
    if drifts:
        d = np.array([v for _, v in drifts])
        n1 = max(1, int(fps))
        table_stat.update({
            "drift_median_px": round(float(np.median(d)), 2),
            "drift_end_px": round(float(np.median(d[-n1:])), 2),
            "drift_max_px": round(float(d.max()), 2),
        })

    # ---- 5. 交叉/遮挡表现
    cross_rep = {"segments": [[round(a, 2), round(b, 2)] for a, b in cross_segs],
                 "n_segments": len(cross_segs)}
    if cross_segs:
        ov = [v for f, v in overlap
              if any(a * fps <= f <= b * fps for a, b in cross_segs)]
        cross_rep["mask_overlap_median_px"] = int(np.median(ov)) if ov else 0
        # 交叉前后 1 秒的 kp_in
        def med_in(f0, f1):
            vs = []
            for name in ("P0", "P1"):
                vs += [v for f, v, _ in kp_in[name] if v is not None and f0 <= f <= f1]
            return round(float(np.median(vs)), 4) if vs else None
        befores, afters = [], []
        for a, b in cross_segs:
            befores.append(med_in(a * fps - fps, a * fps - 1))
            afters.append(med_in(b * fps, b * fps + fps))
        befores = [v for v in befores if v is not None]
        afters = [v for v in afters if v is not None]
        cross_rep["kp_in_before"] = round(float(np.mean(befores)), 4) if befores else None
        cross_rep["kp_in_after"] = round(float(np.mean(afters)), 4) if afters else None
    else:
        cross_rep["note"] = "没遇到两人框交并比>0.05 的帧"

    occ_rep = {"segments": [[round(a, 2), round(b, 2)] for a, b in occ_segs],
               "n_segments": len(occ_segs)}

    res = {
        "out": os.path.abspath(args.out),
        "video": meta.get("video"), "video_id": meta.get("video_id"),
        "model": meta.get("model", {}).get("model"),
        "reprompt_sec": meta.get("reprompt_sec"),
        "frames": [int(frames[0]), int(frames[-1])], "n_frames": len(frames),
        "format": fmt,
        "area": {n: {k: v for k, v in area_stats[n].items() if k != "_ab"}
                 for n in area_stats},
        "area_abnormal_frac_excl_cross_occl": area_stats2,
        "zero_area_frames": zero,
        "kp": kp_sum,
        "lost_rate": lost,
        "table": table_stat,
        "crossing": cross_rep,
        "occlusion_by_table": occ_rep,
        "note": "代理指标，最终以用户看核对网页为准",
    }
    with open(os.path.join(args.out, "check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("frames", "n_frames", "format", "lost_rate",
                                          "area_abnormal_frac_excl_cross_occl",
                                          "table")}, ensure_ascii=False))
    return 0


def _bbox(kp, sc, thr=0.3):
    pts = kp[sc >= thr]
    if len(pts) == 0:
        return None
    return [pts[:, 0].min(), pts[:, 1].min(),
            pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()]


def _segments(frames_list, fps, gap=1):
    """帧列表 -> 连续时段（秒）。相邻采样帧（间隔 4）算同一段。"""
    if not frames_list:
        return []
    fs = sorted(frames_list)
    segs = []
    s = p = fs[0]
    for f in fs[1:]:
        if f - p <= gap * 4:      # 采样间隔 4 帧；只有相邻采样才算连续
            p = f
        else:
            segs.append((s / fps, p / fps))
            s = p = f
    segs.append((s / fps, p / fps))
    return segs


if __name__ == "__main__":
    sys.exit(main())
