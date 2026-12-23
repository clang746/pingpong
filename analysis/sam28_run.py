#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-028 SAM 2 统一入口：给两名球员和球台抠图，并沿视频往下跟。

## 命令格式（任务单钉死）

    python analysis/sam28_run.py --video <视频路径> --out <输出目录> \
        [--frames f0:f1] [--model large|base_plus|small|tiny] \
        [--persons <persons.npz>] [--corners-csv <table_corners.csv> | --db-ro] \
        [--video-id N] [--chunk 300] [--reprompt-sec 0] [--device cuda] \
        [--players ID1,ID2] [--player-points x1,y1;x2,y2] \
        [--players-file players.json] [--prompt-frame 0]

- 不给 `--persons` 时：视频是 `<根>/videos/v<id>.mp4` 就找 `<根>/pose/v<id>_persons.npz`，
  否则找视频同目录的 `*_persons.npz`。都没有就不抠人（meta.json 里
  `"person_prompt": "none"`），**不报错退出**。
- **显式指定分析对象（2026-11-06 用户批注后加）**：`--players-file` 按视频 id 查
  `players / points / frame`，`--players` 与 `--player-points` 也可单独传；给了就不再
  用 `pick_two_players()` 猜轨迹。带 `points` 时**只在提示帧给一个正样本点、不给框**
  （SAM2 官方支持 `box=None`），这正是「点一个点就把整体抠出来」的做法。
  没指定任何显式参数时行为与旧版完全一致。
- 不给四角时不抠球台。
- `--frames f0:f1` 只跑这一段（帧号含 f0、不含 f1，从 0 开始）。
- `--reprompt-sec N`（N>0）：每 N 秒在有骨架的采样帧上补一次人的提示；0 = 只在开头给一次。

## 输出格式（方向四以后照这个读）

    <out>/meta.json        视频路径、video_id、fps、n_frames、W/H（转正后）、模型名、
                           权重 sha256、sam2 提交号、每次提示（frame、t_sec、对象、框、点、
                           来源 track_id）、chunk、耗时、峰值显存、开跑时空闲显存
    <out>/masks.jsonl.gz   每帧每对象一行：
                           {"frame":i,"t_sec":..,"obj":"P0"|"P1"|"table","track_id":..,
                            "area":像素数,"bbox":[x,y,w,h],
                            "rle":{"size":[H,W],"counts":"..."}}
                           rle 是 pycocotools.mask.encode(np.asfortranarray(m.astype(np.uint8)))
                           的结果、counts 转成字符串；空掩码也写一行（area=0）
    <out>/per_frame.csv    frame,t_sec,obj,area,bbox_x,bbox_y,bbox_w,bbox_h,
                           kp_in_rate,table_iou,table_recall,table_prec

坐标都是**转正后画面的像素坐标**，和骨架 npz、`table_corners.csv` 同一套坐标系。

## 分块的由来（任务单第 3 步）

SAM 2 会把每帧放大成 1024×1024 浮点图放进内存（约 12.6 MB/帧），1300 帧约 16 GB。
所以用 `video_io.open_video` 顺序读帧 → 存 JPEG（质量 95，`00000.jpg` 往后排）→ 分块
喂给 `init_state`，每块跑完立刻删。块间重叠 1 帧：上一块最后一帧的掩码在新块第 0 帧用
`add_new_mask` 接着跟，重叠帧只输出一次。**全程顺序读，不用跳帧读。**
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from video_io import open_video   # noqa: E402

from pycocotools import mask as mask_utils   # noqa: E402

# 26 点编号（Halpe26）：0 鼻 … 5/6 肩，9/10 腕，11/12 髋，13/14 膝，15/16 踝，
# 20-25 脚趾/脚跟。左右指人自己的左右。
FOOT_IDX = [15, 16, 20, 21, 22, 23, 24, 25]
SHOULDER_IDX = [5, 6]
HIP_IDX = [11, 12]

MODEL_FILES = {
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
}
WEIGHTS_DIR = os.environ.get("SAM28_WEIGHTS", "/gemini/code/zoo/sam28/weights")
TMP_ROOT = os.environ.get("SAM28_TMP", "/gemini/code/zoo/sam28/tmp")


# ---------------------------------------------------------------- 数据查找

def find_persons(video_path, video_id):
    """按任务单的规矩找多人骨架 npz；找不到返回 None。"""
    video_path = os.path.abspath(video_path)
    if video_id is None:
        base = os.path.basename(video_path)
        if base.startswith("v") and base[1:].split(".")[0].isdigit():
            video_id = int(base[1:].split(".")[0])
    if video_id is not None:
        root = os.path.dirname(os.path.dirname(video_path))
        p = os.path.join(root, "pose", "v%d_persons.npz" % video_id)
        if os.path.isfile(p):
            return p, video_id
    d = os.path.dirname(video_path)
    cands = [f for f in os.listdir(d) if f.endswith("_persons.npz")]
    if len(cands) == 1:
        return os.path.join(d, cands[0]), video_id
    return None, video_id


def corners_from_csv(csv_path, video_id):
    """服务器：用视频号在 清单.csv 查场次，再用场次查 table_corners.csv。"""
    if video_id is None:
        return None, {"why": "没给 --video-id"}
    root = os.path.dirname(os.path.abspath(csv_path))
    session = None
    manifest = os.path.join(root, "清单.csv")
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if str(r.get("video_id", "")).strip() == str(video_id):
                    session = r.get("session_key")
                    break
    if not session:
        return None, {"why": "清单.csv 里没有 v%s" % video_id}
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("session_key") != session:
                continue
            raw = (r.get("corners") or "").strip()
            if not raw:
                return None, {"session_key": session,
                              "why": "该场次标了标不了：%s" % (r.get("unusable_reason") or "")}
            return (np.array(json.loads(raw), np.float64),
                    {"session_key": session, "flip": int(r.get("flip") or 0),
                     "ref_video_id": r.get("ref_video_id")})
    return None, {"session_key": session, "why": "table_corners.csv 里没有这个场次"}


def corners_from_db(video_id):
    """本机：只读打开真库，videos.session_key -> table_calib(src='human')。"""
    if video_id is None:
        return None, {"why": "没给 --video-id"}
    db = os.environ.get("PINGPONG_DB", "E:/pingpong_data/platform/pingpong.db")
    con = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try:
        row = con.execute("select session_key from videos where id=?",
                          (int(video_id),)).fetchone()
        if not row or not row[0]:
            return None, {"why": "库里 v%s 没有 session_key" % video_id}
        sk = row[0]
        rows = con.execute(
            "select corners, flip from table_calib where session_key=? and src='human'",
            (sk,)).fetchall()
        if not rows:
            return None, {"session_key": sk, "why": "table_calib 里没有 human 的四角"}
        return (np.array(json.loads(rows[0][0]), np.float64),
                {"session_key": sk, "flip": int(rows[0][1] or 0)})
    finally:
        con.close()


# ---------------------------------------------------------------- 骨架挑选

def _foot_point(kp, sc, thr=0.3):
    pts = [kp[i] for i in FOOT_IDX if sc[i] >= thr]
    if not pts:
        return None
    return np.mean(np.array(pts, np.float64), axis=0)


def _bbox_of(kp, sc, thr=0.3):
    """关键点外接框 (x0,y0,x1,y1)；没有可信点返回 None。"""
    pts = kp[sc >= thr]
    if len(pts) == 0:
        return None
    return np.array([pts[:, 0].min(), pts[:, 1].min(),
                     pts[:, 0].max(), pts[:, 1].max()], np.float64)


def _iou(b1, b2):
    x0 = max(b1[0], b2[0]); y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2]); y1 = min(b1[3], b2[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    a1 = max(0.0, (b1[2] - b1[0])) * max(0.0, (b1[3] - b1[1]))
    a2 = max(0.0, (b2[2] - b2[0])) * max(0.0, (b2[3] - b2[1]))
    return float(inter / max(1e-9, a1 + a2 - inter))


def load_persons(npz_path, n_frames):
    """读 persons.npz，返回 {track_id: {"kp","sc","fr"}} 与采样帧总数。"""
    d = np.load(npz_path)
    ids = [int(i) for i in d["ids"]]
    tracks = {}
    for i in ids:
        tracks[i] = {"kp": d["kp_%d" % i], "sc": d["sc_%d" % i],
                     "fr": d["fr_%d" % i].astype(np.int64)}
    n_samp = int(n_frames // 4) + 1          # 每 4 帧采一次
    return tracks, n_samp


def pick_two_players(tracks, n_samp, corners, w, h):
    """挑两名球员：出现≥50% 的轨迹里，脚点离球台四边形最近的两条。

    返回 (两个 track_id 按 P0/P1 排好, 说明 dict)。
    """
    keep = {}
    for tid, t in tracks.items():
        if len(t["fr"]) / max(1, n_samp) >= 0.5:
            keep[tid] = t
    note = {"tracks_total": len(tracks), "tracks_ge50pct": len(keep)}
    if len(keep) < 2:                        # 兜底：按轨迹长度取前两
        order = sorted(tracks.items(), key=lambda kv: -len(kv[1]["fr"]))
        keep = dict(order[:2])
        note["fallback"] = "出现≥50% 的轨迹不足 2 条，按轨迹长度取前两"
    if len(keep) < 2:
        return None, note

    poly = None
    if corners is not None:
        poly = np.ascontiguousarray(corners.astype(np.float32)).reshape(-1, 1, 2)

    stat = {}
    for tid, t in keep.items():
        ds = []
        for j in range(len(t["fr"])):
            fp = _foot_point(t["kp"][j], t["sc"][j])
            if fp is None:
                continue
            if poly is not None:
                dd = cv2.pointPolygonTest(poly, (float(fp[0]), float(fp[1])), True)
                ds.append(abs(float(dd)))          # 到四边形边界的距离（台内也按到边算）
            else:
                ds.append(float(fp[1]))            # 没四角：按脚的高度（越下越近）
        if ds:
            stat[tid] = (float(np.median(ds)), -len(t["fr"]))   # 平手时轨迹长的优先
    if len(stat) < 2:
        order = sorted(keep.items(), key=lambda kv: -len(kv[1]["fr"]))
        tids = [o[0] for o in order[:2]]
        note["fallback"] = note.get("fallback", "") + " 脚点不足，按轨迹长度取前两"
    else:
        tids = [k for k, _ in sorted(stat.items(), key=lambda kv: kv[1])[:2]]

    # 脚中点：取整段中位数
    mids = {}
    for tid in tids:
        t = tracks[tid]
        pts = [p for p in (_foot_point(t["kp"][j], t["sc"][j]) for j in range(len(t["fr"])))
               if p is not None]
        mids[tid] = np.median(np.array(pts), axis=0) if pts else np.array([w / 2, h / 2])
    a, b = tids
    dx = abs(mids[a][0] - mids[b][0]); dy = abs(mids[a][1] - mids[b][1])
    if dx > dy:
        p0, p1 = (a, b) if mids[a][0] < mids[b][0] else (b, a)
        rule = "横向距离大：左边 P0、右边 P1"
    else:
        p0, p1 = (a, b) if mids[a][1] < mids[b][1] else (b, a)
        rule = "纵向距离大：上面（远）P0、下面（近）P1"
    note.update({"player_ids": [int(p0), int(p1)], "rule": rule,
                 "foot_median": {str(k): [round(float(v[0]), 1), round(float(v[1]), 1)]
                                 for k, v in mids.items()}})
    return [p0, p1], note


def resolve_players(args, vid, tracks):
    """显式指定「分析对象」，返回 dict 或 None（None = 退回启发式 pick_two_players）。

    优先级：--players-file > --players > --player-points > 自动猜。
    用户 2026-11-06 批注：SAM2 只要在正确的人身上给一个正点，就能把整体抠出来；
    所以显式对象 + 单点提示是首选，猜轨迹只是没人指定时的兜底。
    """
    cfg = {}
    src = []
    if args.players_file and os.path.isfile(args.players_file):
        with open(args.players_file, encoding="utf-8") as f:
            allc = json.load(f)
        cfg = dict(allc.get(str(vid)) or {})
        src.append("players-file=%s" % os.path.basename(args.players_file))
    if args.players:
        cfg["players"] = [int(x) for x in args.players.split(",") if x.strip()]
        src.append("--players")
    if args.player_points:
        cfg["points"] = [[float(v) for v in p.split(",")]
                        for p in args.player_points.split(";") if p.strip()]
        src.append("--player-points")
    if args.prompt_frame is not None:
        cfg["frame"] = int(args.prompt_frame)
        src.append("--prompt-frame")
    pl = cfg.get("players")
    if not pl or len(pl) != 2:
        return None
    for tid in pl:
        if int(tid) not in tracks:
            raise SystemExit("显式指定的 track_id %s 不在 persons.npz 里（该段 ids=%s）"
                             % (tid, sorted(tracks)))
    pts = cfg.get("points")
    if pts is not None and len(pts) != 2:
        raise SystemExit("--player-points 必须正好两个点，格式 x1,y1;x2,y2")
    return {"players": [int(pl[0]), int(pl[1])], "points": pts,
            "frame": cfg.get("frame"), "source": "+".join(src) or "players-file"}


def frame_boxes(tracks, tid, frame):
    """某轨迹在某帧的 (kp, sc, bbox)；该帧没有这条轨迹返回 None。"""
    t = tracks[tid]
    idx = np.where(t["fr"] == frame)[0]
    if len(idx) == 0:
        return None
    j = int(idx[0])
    kp, sc = t["kp"][j], t["sc"][j]
    return kp, sc, _bbox_of(kp, sc)


def person_prompt(kp, sc, bbox):
    """人的提示：关键点外接框 + 肩中点、髋中点两个正点。

    框上边往上扩 15% 人高（头顶不在关键点里），左右和下边各扩 5%。
    """
    x0, y0, x1, y1 = bbox
    hh = max(1.0, y1 - y0); ww = max(1.0, x1 - x0)
    box = [x0 - 0.05 * ww, y0 - 0.15 * hh, x1 + 0.05 * ww, y1 + 0.05 * hh]
    pts = []
    sh = [kp[i] for i in SHOULDER_IDX if sc[i] >= 0.3]
    hp = [kp[i] for i in HIP_IDX if sc[i] >= 0.3]
    if sh:
        pts.append(np.mean(np.array(sh), axis=0))
    if hp:
        pts.append(np.mean(np.array(hp), axis=0))
    return [float(v) for v in box], [[float(p[0]), float(p[1])] for p in pts]


def table_prompt(corners):
    """球台的提示：四角外接框 + 中心与四角各往中心收 20% 的五个正点。"""
    c = np.asarray(corners, np.float64)
    box = [float(c[:, 0].min()), float(c[:, 1].min()),
           float(c[:, 0].max()), float(c[:, 1].max())]
    ctr = c.mean(axis=0)
    pts = [[float(ctr[0]), float(ctr[1])]]
    for p in c:
        q = p + 0.2 * (ctr - p)
        pts.append([float(q[0]), float(q[1])])
    return box, pts


def find_prompt_frame(tracks, p0, p1, frames_sorted):
    """第一个两人都有 ≥18 个点置信度>0.3、且两框 IoU<0.05 的采样帧（限制在给定帧集内）。"""
    best, best_key = None, None
    for f in frames_sorted:
        r0 = frame_boxes(tracks, p0, f); r1 = frame_boxes(tracks, p1, f)
        if r0 is None or r1 is None:
            continue
        c0 = int((r0[1] > 0.3).sum()); c1 = int((r1[1] > 0.3).sum())
        if c0 >= 18 and c1 >= 18 and _iou(r0[2], r1[2]) < 0.05:
            return int(f), "first_good", {"n0": c0, "n1": c1, "iou": round(_iou(r0[2], r1[2]), 3)}
        key = (min(c0, c1), -_iou(r0[2], r1[2]))
        if best_key is None or key > best_key:
            best_key, best = key, (int(f), {"n0": c0, "n1": c1,
                                            "iou": round(_iou(r0[2], r1[2]), 3)})
    if best is None:
        return None, "none", {}
    # 兜底：本块里没有完全合格的帧，取「两人点数最少的那人最多、框重叠最小」的
    return best[0], "fallback_best_in_chunk", best[1]


# ---------------------------------------------------------------- SAM 2

def load_sam2(model, device):
    from sam2.build_sam import build_sam2_video_predictor
    cfg, fname = MODEL_FILES[model]
    ckpt = os.path.join(WEIGHTS_DIR, fname)
    if not os.path.isfile(ckpt):
        raise SystemExit("缺权重：%s" % ckpt)
    sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    predictor = build_sam2_video_predictor(cfg, ckpt, device=device)
    return predictor, {"model": model, "ckpt": ckpt, "ckpt_bytes": os.path.getsize(ckpt),
                       "ckpt_sha256": sha}


def sam2_commit():
    try:
        import subprocess
        out = subprocess.run(
            ["git", "-C", os.path.dirname(os.path.dirname(
                os.path.abspath(__import__("sam2").__file__))), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def masks_to_records(frame, obj_name, tid, logits, h, w):
    """一条掩码 -> 记录 dict（含 RLE）。logits 是 (1,H,W) 的 tensor/ndarray。"""
    m = (logits > 0.0)
    if hasattr(m, "detach"):
        m = m.detach().float().cpu().numpy()
    m = np.ascontiguousarray(m.reshape(h, w).astype(np.uint8))
    area = int(m.sum())
    if area > 0:
        ys, xs = np.where(m > 0)
        bbox = [int(xs.min()), int(ys.min()),
                int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    else:
        bbox = [0, 0, 0, 0]
    rle = mask_utils.encode(np.asfortranarray(m))
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"frame": int(frame), "obj": obj_name, "track_id": tid,
            "area": area, "bbox": bbox,
            "rle": {"size": [int(h), int(w)], "counts": counts}}, m


def main():
    ap = argparse.ArgumentParser(description="SAM 2 抠人与球台（任务-028）")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="", help="f0:f1，帧号含 f0 不含 f1")
    ap.add_argument("--model", default="large",
                    choices=["large", "base_plus", "small", "tiny"])
    ap.add_argument("--persons", default="")
    # 2026-11-06 用户批注：人不准是因为「没有选定分析对象」，靠 pick_two_players 猜轨迹。
    # 下面三个参数让调用方显式指定对象 / 直接给一个正点，优先级高于启发式。
    ap.add_argument("--players", default="",
                    help="显式指定两个分析对象的 track_id，逗号分隔，如 1,3；替代自动挑人")
    ap.add_argument("--player-points", default="",
                    help="两个正点 x1,y1;x2,y2（提示帧像素坐标）；只给点不给框，配合 --players")
    ap.add_argument("--players-file", default="",
                    help="JSON：{视频id: {players:[a,b], points:[[x,y],[x,y]], frame:0}}")
    ap.add_argument("--prompt-frame", type=int, default=None,
                    help="显式提示帧号（默认让脚本自己找两人同时出现的帧）")
    ap.add_argument("--corners-csv", default="")
    ap.add_argument("--db-ro", action="store_true")
    ap.add_argument("--video-id", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--reprompt-sec", type=float, default=0.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t_all = time.time()
    os.makedirs(args.out, exist_ok=True)

    # ---- 视频基本信息（转正后尺寸以第一帧为准）
    cap = open_video(args.video)
    if not cap.isOpened():
        raise SystemExit("打不开视频：%s" % args.video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # ---- 找骨架与四角
    persons_path, vid = find_persons(args.video, args.video_id)
    if args.persons:
        persons_path = args.persons
    corners, corner_note = None, {"why": "没给 --corners-csv / --db-ro"}
    if args.corners_csv:
        corners, corner_note = corners_from_csv(args.corners_csv, vid)
    elif args.db_ro:
        corners, corner_note = corners_from_db(vid)

    tracks, n_samp = ({}, 0)
    person_note = {"person_prompt": "none", "why": "没找到 persons.npz"}
    p0 = p1 = None
    if persons_path and os.path.isfile(persons_path):
        tracks, n_samp = load_persons(persons_path, n_total)
        person_note = {"person_prompt": "skeleton", "persons": persons_path,
                       "n_tracks": len(tracks), "n_samp": n_samp}

    # ---- 帧范围
    f0, f1 = 0, n_total
    if args.frames:
        a, b = args.frames.split(":")
        f0 = int(a or 0); f1 = int(b) if b else n_total
    f1 = min(f1, n_total) if n_total else f1
    n_out = max(0, f1 - f0)

    tmp_dir = os.path.join(TMP_ROOT, "sam28_%d_%d" % (os.getpid(), int(time.time())))
    os.makedirs(tmp_dir, exist_ok=True)

    # ---- 模型
    import torch
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    free_at_start = None
    total_b = 0
    if args.device.startswith("cuda") and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()      # 开跑前（加载模型前）的空闲显存
        free_at_start = int(free_b)
    predictor, mnote = load_sam2(args.model, args.device)

    # ---- 第一帧读出来，定 W/H（读完立刻重开，否则帧号会整体错位 1）
    ok, first = cap.read()
    if not ok:
        raise SystemExit("读不到第一帧")
    H, W = first.shape[:2]
    cap.release()
    cap = open_video(args.video)
    if corners is not None:
        cx = corners[:, 0]; cy = corners[:, 1]
        if cx.max() > W + 2 or cy.max() > H + 2:
            corner_note = dict(corner_note or {})
            corner_note["warn"] = ("四角坐标超出画面（W=%d H=%d），可能不是同一坐标系" % (W, H))
            corners = None

    # ---- 挑两名球员：优先用显式指定的「分析对象」，没指定才退回启发式
    explicit = resolve_players(args, vid, tracks)
    user_points = None
    user_frame = None
    players = None
    if explicit:
        p0, p1 = explicit["players"]
        user_points = explicit.get("points")
        user_frame = explicit.get("frame")
        person_note.update({"source": explicit["source"],
                            "player_ids": [int(p0), int(p1)]})
        if user_points:
            person_note["point_prompt"] = "单点正样本（不给框）"
        print("显式分析对象：P0=%s P1=%s 来源=%s 点=%s"
              % (p0, p1, explicit["source"], user_points))
    elif len(tracks) >= 2:
        players, pick_note = pick_two_players(tracks, n_samp, corners, W, H)
        person_note.update(pick_note)
        if players:
            p0, p1 = players

    prompts = []
    t_read = 0.0
    t_init = 0.0
    t_prop = 0.0

    # ---- 顺序读帧 + 分块
    mj = gzip.open(os.path.join(args.out, "masks.jsonl.gz"), "wt", encoding="utf-8")
    csv_f = open(os.path.join(args.out, "per_frame.csv"), "w", newline="", encoding="utf-8")
    cw = csv.writer(csv_f)
    cw.writerow(["frame", "t_sec", "obj", "area", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
                 "kp_in_rate", "table_iou", "table_recall", "table_prec"])

    quad = None
    if corners is not None:
        quad = np.ascontiguousarray(corners.astype(np.float32)).reshape(-1, 1, 2)

    prev_tail_frame = None      # 上一块输出的最后一帧（全局帧号）
    prev_masks = None           # {obj_id: uint8 掩码}，用于下一块第 0 帧接着跟
    cur = f0
    chunk_i = 0
    written_frames = set()
    n_masks = 0
    vram_peak = 0

    # 先把视频读到 f0
    for _ in range(f0):
        if not cap.read()[0]:
            break

    while cur < f1:
        chunk_end = min(cur + args.chunk, f1)
        cdir = os.path.join(tmp_dir, "c%03d" % chunk_i)
        os.makedirs(cdir, exist_ok=True)
        tr = time.time()

        local_frames = []       # [(global_frame, array)]
        if prev_masks is not None:
            # 重叠 1 帧：上一块最后一帧写成本块第 0 张
            cv2.imencode(".jpg", prev_tail_arr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
                os.path.join(cdir, "00000.jpg"))
            local_frames.append((cur - 1, prev_tail_arr))
            n_read = 0
        else:
            n_read = 0
        while cur + n_read < chunk_end:
            ok, fr = cap.read()
            if not ok:
                break
            cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
                os.path.join(cdir, "%05d.jpg" % len(local_frames)))
            local_frames.append((cur + n_read, fr))
            n_read += 1
        t_read += time.time() - tr
        if not local_frames:
            break
        last_global = local_frames[-1][0]

        ti = time.time()
        state = predictor.init_state(video_path=cdir,
                                     offload_video_to_cpu=True,
                                     offload_state_to_cpu=(args.device == "cpu"))
        t_init += time.time() - ti

        frame_to_local = {g: i for i, (g, _) in enumerate(local_frames)}
        prompt_local = 0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16,
                                                    enabled=args.device.startswith("cuda")):
            # ---- 给提示（三个对象都在同一帧给，正反两向传播都以这帧为起点）
            if chunk_i == 0:
                prompt_local = 0
                # 人的提示：第一块里挑一个好的提示帧
                if p0 is not None:
                    cand = sorted(frame_to_local.keys())
                    if user_frame is not None:
                        pf = int(user_frame) if int(user_frame) in frame_to_local else cand[0]
                        rule, det = "显式提示帧", {"requested": int(user_frame), "used": pf}
                    else:
                        pf, rule, det = find_prompt_frame(tracks, p0, p1, cand[:args.chunk])
                    if pf is None:
                        person_note["prompt"] = "none（第一块里没有两人同时出现的采样帧）"
                        prompt_local = 0
                    else:
                        prompt_local = frame_to_local[pf]
                        for oid, tid, name in ((1, p0, "P0"), (2, p1, "P1")):
                            if user_points:
                                # 用户批注的做法：在正确的人身上只给一个正点，不给框
                                pts = [list(map(float, user_points[oid - 1]))]
                                box = None
                                src = "user_single_point"
                            else:
                                r = frame_boxes(tracks, tid, pf)
                                box, pts = person_prompt(r[0], r[1], r[2])
                                src = "person_prompt_box+2pts"
                            predictor.add_new_points_or_box(
                                state, frame_idx=prompt_local, obj_id=oid, box=box,
                                points=pts, labels=[1] * len(pts), clear_old_points=True)
                            prompts.append({"frame": pf, "t_sec": round(pf / fps, 3),
                                            "obj": name,
                                            "box": [round(v, 1) for v in box] if box else None,
                                            "points": [[round(v, 1) for v in p] for p in pts],
                                            "track_id": int(tid), "rule": rule,
                                            "prompt_source": src, "det": det})
                        person_note["prompt_frame"] = pf
                        person_note["prompt_rule"] = rule
                # 球台的提示：和人的提示同帧（没有人的提示就用第 0 帧）
                if corners is not None:
                    box, pts = table_prompt(corners)
                    predictor.add_new_points_or_box(
                        state, frame_idx=prompt_local, obj_id=3, box=box,
                        points=pts, labels=[1] * len(pts), clear_old_points=True)
                    prompts.append({"frame": local_frames[prompt_local][0],
                                    "t_sec": round(local_frames[prompt_local][0] / fps, 3),
                                    "obj": "table", "box": [round(v, 1) for v in box],
                                    "points": [[round(v, 1) for v in p] for p in pts],
                                    "track_id": None, "source": corner_note})
            else:
                # 上一块最后一帧的掩码接着跟
                for oid, name in ((1, "P0"), (2, "P1"), (3, "table")):
                    if oid in prev_masks:
                        predictor.add_new_mask(state, frame_idx=0, obj_id=oid,
                                               mask=prev_masks[oid].astype(bool))

            # ---- 每 N 秒补一次人的提示
            if args.reprompt_sec and args.reprompt_sec > 0 and p0 is not None:
                step = args.reprompt_sec * fps
                k = 1
                while k * step < (chunk_end - cur):
                    target = int(round(k * step))
                    gf = cur + target
                    cands = sorted(frame_to_local.keys())
                    near = [g for g in cands if abs(g - gf) <= max(2, int(step / 2))]
                    bestg = None
                    for g in near:
                        r0 = frame_boxes(tracks, p0, g); r1 = frame_boxes(tracks, p1, g)
                        if r0 is None or r1 is None:
                            continue
                        if int((r0[1] > 0.3).sum()) >= 18 and int((r1[1] > 0.3).sum()) >= 18:
                            bestg = g
                            break
                    if bestg is not None:
                        li = frame_to_local[bestg]
                        for oid, tid, name in ((1, p0, "P0"), (2, p1, "P1")):
                            r = frame_boxes(tracks, tid, bestg)
                            box, pts = person_prompt(r[0], r[1], r[2])
                            predictor.add_new_points_or_box(
                                state, frame_idx=li, obj_id=oid, box=box,
                                points=pts, labels=[1] * len(pts), clear_old_points=True)
                            prompts.append({"frame": int(bestg),
                                            "t_sec": round(bestg / fps, 3),
                                            "obj": name, "box": [round(v, 1) for v in box],
                                            "points": [[round(v, 1) for v in p] for p in pts],
                                            "track_id": int(tid), "source": "reprompt"})
                    k += 1

            # ---- 往下跟
            tp = time.time()
            out_masks = {}      # local_idx -> {oid: mask}
            first_local = 0 if chunk_i == 0 else 1     # 重叠帧不重复输出

            def consume(gen):
                for fidx, obj_ids, logits in gen:
                    mm = (logits > 0.0)
                    if hasattr(mm, "detach"):
                        mm = mm.detach().float().cpu().numpy()
                    d = out_masks.setdefault(fidx, {})
                    for j, oid in enumerate(obj_ids):
                        d[int(oid)] = np.ascontiguousarray(
                            mm[j].reshape(H, W).astype(np.uint8))

            if chunk_i == 0 and prompt_local is not None and prompt_local > 0:
                consume(predictor.propagate_in_video(state, start_frame_idx=prompt_local))
                consume(predictor.propagate_in_video(
                    state, start_frame_idx=prompt_local, reverse=True))
            else:
                consume(predictor.propagate_in_video(state, start_frame_idx=0))
            t_prop += time.time() - tp
            vram_peak = max(vram_peak, int(torch.cuda.max_memory_allocated())
                            if args.device.startswith("cuda") else 0)

            # ---- 写输出
            names = {1: "P0", 2: "P1", 3: "table"}
            for li in sorted(out_masks):
                if li < first_local:
                    continue
                gf = local_frames[li][0]
                if gf in written_frames:
                    continue
                written_frames.add(gf)
                d = out_masks[li]
                kp_in = {}
                if tracks:
                    for tid, name in ((p0, "P0"), (p1, "P1")):
                        if tid is None:
                            continue
                        r = frame_boxes(tracks, tid, gf) if (gf % 4 == 0) else None
                        if r is None or name not in [names[k] for k in d]:
                            kp_in[name] = ""
                            continue
                        oid = 1 if name == "P0" else 2
                        m = d.get(oid)
                        kp_in[name] = "" if m is None else round(
                            _kp_in_rate(m, r[0], r[1]), 4)
                for oid in sorted(d):
                    name = names.get(oid)
                    if name is None:
                        continue
                    rec, m = masks_to_records(gf, name, int(p0) if oid == 1 else
                                              (int(p1) if oid == 2 else None),
                                              d[oid], H, W)
                    rec["t_sec"] = round(gf / fps, 4)
                    mj.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_masks += 1
                    row = [gf, round(gf / fps, 4), name, rec["area"]] + rec["bbox"]
                    if name == "table":
                        ti_, tr_, tp_ = _table_scores(m, quad, W, H)
                        row += ["", ti_, tr_, tp_]
                    else:
                        row += [kp_in.get(name, ""), "", "", ""]
                    cw.writerow(row)

            # 保存本块最后一帧的掩码，供下一块接着跟
            if out_masks:
                lastli = max(out_masks)
                prev_masks = out_masks[lastli]
                prev_tail_frame = local_frames[lastli][0]
                prev_tail_arr = local_frames[lastli][1]

        predictor.reset_state(state)
        shutil.rmtree(cdir, ignore_errors=True)
        cur = chunk_end
        chunk_i += 1

    mj.close(); csv_f.close()
    cap.release()
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    # 视频总帧数、时长
    meta = {
        "video": os.path.abspath(args.video), "video_id": vid,
        "fps": round(fps, 4), "n_frames": n_total,
        "width": int(W), "height": int(H),
        "frames_processed": [int(f0), int(f1)],
        "model": mnote, "sam2_commit": sam2_commit(),
        "chunk": args.chunk, "reprompt_sec": args.reprompt_sec,
        "person_prompt": person_note,
        "table_prompt": ("corners" if corners is not None else "none"),
        "table_source": corner_note,
        "table_corners": (corners.tolist() if corners is not None else None),
        "prompts": prompts,
        "elapsed": {"read_jpeg_s": round(t_read, 2), "init_state_s": round(t_init, 2),
                    "propagate_s": round(t_prop, 2),
                    "total_s": round(time.time() - t_all, 2)},
        "vram": {"peak_alloc_bytes": vram_peak, "free_at_start_bytes": free_at_start,
                 "device_total_bytes": int(total_b)},
        "n_mask_rows": n_masks,
        "frames_written": ([min(written_frames), max(written_frames)]
                           if written_frames else None),
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps({"out": args.out, "rows": n_masks,
                      "elapsed": meta["elapsed"], "vram_peak_gb":
                      round(vram_peak / 1e9, 2), "free_at_start_gb":
                      round((free_at_start or 0) / 1e9, 2)}, ensure_ascii=False))
    return 0


def _kp_in_rate(mask, kp, sc, thr=0.5, dilate=3):
    """关键点落在（外扩 3 px 的）自己掩码里的比例。"""
    if mask is None:
        return 0.0
    m = cv2.dilate(mask, np.ones((dilate * 2 + 1, dilate * 2 + 1), np.uint8))
    sel = sc >= thr
    if sel.sum() == 0:
        return 0.0
    p = np.round(kp[sel]).astype(int)
    h, w = m.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if ok.sum() == 0:
        return 0.0
    hit = [m[p[i, 1], p[i, 0]] > 0 for i in range(len(p)) if ok[i]]
    return float(np.mean(hit)) if hit else 0.0


def _table_scores(mask, quad, w, h):
    """球台：交并比、覆盖率（四边形被盖住多少）、精度（掩码有多少落在四边形里）。"""
    if quad is None or mask is None:
        return "", "", ""
    q = np.zeros((h, w), np.uint8)
    cv2.fillPoly(q, [quad.astype(np.int32)], 1)
    inter = int(((mask > 0) & (q > 0)).sum())
    ma = int((mask > 0).sum()); qa = int((q > 0).sum())
    if ma == 0 or qa == 0:
        return 0.0, 0.0, 0.0
    return (round(inter / max(1, ma + qa - inter), 4),
            round(inter / qa, 4), round(inter / ma, 4))


if __name__ == "__main__":
    sys.exit(main())
