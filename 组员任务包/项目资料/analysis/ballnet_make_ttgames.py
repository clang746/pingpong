#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016 第 5 步：把 OpenTTGames 转成 TrackNetV3 能直接训练的格式。

## 为什么要转

TrackNetV3 要的是「rally 目录 + `Frame,Visibility,X,Y` CSV + 每场一张中位背景图」，
而 OpenTTGames 给的是一整个 mp4 + `ball_markup.json`（帧号 → x,y）+ `events_markup.json`。

## 两个关键取舍（任务单定的）

1. **每 4 帧取 1 帧。** OpenTTGames 是 120 帧/秒，我们是 30 帧/秒；
   不抽帧的话，球每帧只飞 1/4 的距离，模型学到的运动尺度和我们的视频对不上。
2. **seq_len 改成 3。** 每个事件只标了前 4 帧、后 12 帧（16 帧），
   按步长 4 抽下来只剩 4 帧；4 帧最多切出两个 3 帧窗口。

## 帧存多大

存成 512×288（就是模型输入尺寸），标签坐标也一并换算到这个尺度。
理由：1080p PNG 一张 3–6 MB，4271 个事件 × 4 帧 ≈ 20 GB；
存 512×288 每张约 0.3 MB，总共 5 GB 左右，而且训练时不用再缩放。
代价是丢掉高分辨率细节 —— 但模型输入本来就只有 288×512。

## 目录结构（照 `utils/general.get_rally_dirs` 的要求）

    <out>/train/match1/frame/rally_00000/{0,1,2,3}.png
    <out>/train/match1/csv/rally_00000_ball.csv
    <out>/train/match1/median.npz          key='median'，RGB HWC uint8
    ...
    <out>/val/match5/...

**match 目录必须叫 `match1`、`match2`…** —— `get_rally_dirs` 用
`s.split('match')[-1]` 转 int 排序，叫 `game_1` 会直接抛异常。

## 用法（服务器上）

    python ballnet_make_ttgames.py --root /gemini/data-1/openttgames \
        --out /gemini/code/ballnet_016/data --stride 4
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import zipfile

import cv2
import numpy as np

PRE, POST = 4, 12          # 每个事件：前 4 帧、后 12 帧带球坐标
W, H = 512, 288


def unzip_json(zip_path, name, work_dir, tag=""):
    """从 zip 里取一个 json（只解这一个文件，别把 900 张掩码都解开）。

    ⚠ `tag` 必须带场次名：5 个场次并行跑时会共用同一个 `ann_cache`，
    不带 tag 的话 5 个进程互相覆盖 `ball_markup.json`，最后**全部读成同一场**的标注
    （踩过：5 场都变成 game_1 的 604 个事件）。
    """
    out = os.path.join(work_dir, ("%s_%s" % (tag, name)) if tag else name)
    if os.path.exists(out):
        return out
    with zipfile.ZipFile(zip_path) as z:
        with z.open(name) as f, open(out, "wb") as g:
            g.write(f.read())
    return out


def load_marks(root, game, work_dir):
    zp = os.path.join(root, game + ".zip")
    ball = json.load(open(unzip_json(zp, "ball_markup.json", work_dir, game),
                          encoding="utf-8"))
    ev = json.load(open(unzip_json(zp, "events_markup.json", work_dir, game),
                        encoding="utf-8"))
    ball = {int(k): v for k, v in ball.items()}
    ev = {int(k): v for k, v in ev.items()}
    return ball, ev


def median_from_video(path, n=120):
    """均匀抽 n 帧，在 512×288 上取中位（RGB）。"""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, max(0, total - 1), n).astype(int)
    imgs = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        imgs.append(cv2.cvtColor(cv2.resize(fr, (W, H)), cv2.COLOR_BGR2RGB))
    cap.release()
    if not imgs:
        return None
    return np.median(np.stack(imgs, 0), axis=0).astype(np.uint8)


def convert_game(root, game, out_split, match_name, stride, work_dir,
                 mode="seek", shard=0, nshard=1):
    """把一场比赛转成 TrackNetV3 的 rally 目录。

    ## 两种模式，实测差 20 倍

    - `seq`：从头到尾顺序解码整段视频，路过需要的帧才写盘。
      game_1 实测 **9.6 帧/秒**（NFS 上 5 个进程抢读），8.86 万帧要 2.5 小时；
      而整场真正需要的帧只有 3.5%。
    - `seek`：每个 rally `cap.set(POS_FRAMES)` 到窗口开头，只读 17 帧。
      0.7 秒/rally 左右，**与视频长度无关**。默认走这条。

    `shard`/`nshard` 把 rally 按 `rally_序号 % nshard == shard` 分给多个进程，
    互不重叠、也不用管窗口重叠（每个 rally 自己写自己的 5 张图）。
    """
    ball, ev = load_marks(root, game, work_dir)
    video = os.path.join(root, game + ".mp4")
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 120.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rallies = []       # (name, event_frame, [keep frames])
    for e in sorted(ev):
        frames = list(range(e - PRE, e + POST + 1))
        keep = frames[::stride]
        if len(keep) < 3:
            continue
        if len(rallies) % nshard != shard:
            rallies.append(None)          # 占位，保证名称与全局序号一致
            continue
        rallies.append(("rally_%05d" % (len(rallies)), e, keep))

    todo = [r for r in rallies if r is not None]
    match_dir = os.path.join(out_split, match_name)
    os.makedirs(os.path.join(match_dir, "csv"), exist_ok=True)
    for name, _, _ in todo:
        os.makedirs(os.path.join(match_dir, "frame", name), exist_ok=True)

    saved = 0
    if mode == "seek":
        for name, e, keep in todo:
            if keep[0] < 0 or keep[-1] >= total:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(keep[0]))
            got = {}
            for f in range(keep[0], keep[-1] + 1):
                ok, fr = cap.read()
                if not ok:
                    break
                if f in keep:
                    got[f] = cv2.resize(fr, (W, H))
            for k, f in enumerate(keep):
                if f in got:
                    cv2.imwrite(os.path.join(match_dir, "frame", name,
                                             "%d.png" % k), got[f])
                    saved += 1
    else:
        want = {}
        for name, e, keep in todo:
            for k, f in enumerate(keep):
                if 0 <= f < total:
                    want.setdefault(f, []).append((name, k))
        fi = 0
        while True:
            ok, fr = cap.read()
            if not ok or fi >= total:
                break
            hit = want.get(fi)
            if hit is not None:
                small = cv2.resize(fr, (W, H))
                for name, k in hit:
                    cv2.imwrite(os.path.join(match_dir, "frame", name,
                                             "%d.png" % k), small)
                    saved += 1
            fi += 1
    cap.release()
    cap = None

    rows, skipped = 0, 0
    for name, e, keep in todo:
        fr_list = [f for f in keep if 0 <= f < total]
        if len(fr_list) != len(keep):
            skipped += 1
            continue
        with open(os.path.join(match_dir, "csv", name + "_ball.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Frame", "Visibility", "X", "Y"])
            for k, f in enumerate(keep):
                p = ball.get(f)
                if p is None or p["x"] < 0 or p["y"] < 0:
                    w.writerow([k, 0, 0, 0])
                else:
                    w.writerow([k, 1, round(p["x"] * W / 1920.0, 2),
                                round(p["y"] * H / 1080.0, 2)])
                rows += 1

    # 背景图只让 0 号分片做，别的分片会读到同一份
    if shard == 0:
        med = median_from_video(video)
        if med is not None:
            np.savez(os.path.join(match_dir, "median.npz"), median=med)

    return {"game": game, "match": match_name, "mode": mode,
            "shard": "%d/%d" % (shard, nshard),
            "fps": round(fps, 3),
            "total_frames": total, "events": len(ev),
            "rallies": len(todo), "frames_saved": saved, "label_rows": rows,
            "rallies_skipped": skipped,
            # 自检：事件帧应该落在本场 ball_markup 的时间范围内。
            # 并行跑时如果 ann_cache 串了场次，这个数会接近 0（踩过一次，5 场都读成 game_1）。
            "events_in_range": sum(1 for e in ev if e in ball)}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/gemini/data-1/openttgames")
    ap.add_argument("--out", default="/gemini/code/ballnet_016/data")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--games", nargs="*",
                    default=["game_1", "game_2", "game_3", "game_4", "game_5"])
    ap.add_argument("--info", default="_make_info.json",
                    help="每场一个进程并行跑时，各写各的，别互相覆盖")
    ap.add_argument("--mode", default="seek", choices=["seek", "seq"],
                    help="seek=每个 rally 定位读取（默认，快）；seq=顺序解码整段")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    args = ap.parse_args()

    work = os.path.join(os.path.dirname(args.out), "ann_cache")
    os.makedirs(work, exist_ok=True)
    info = []
    for game in args.games:
        # match 号必须跟场次绑定：并行跑时 --games 只传一个，用序号 1 会全部撞成 match1
        split = "val" if game == "game_5" else "train"
        match = "match%s" % game.split("_")[-1]
        out_split = os.path.join(args.out, split)
        os.makedirs(out_split, exist_ok=True)
        print("[%s] %s -> %s/%s  mode=%s shard=%d/%d ..." % (
            game, game, split, match, args.mode, args.shard, args.nshard),
            flush=True)
        st = convert_game(args.root, game, out_split, match, args.stride, work,
                          mode=args.mode, shard=args.shard, nshard=args.nshard)
        info.append(st)
        print("   ", st, flush=True)

    with open(os.path.join(args.out, args.info), "w",
              encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print("done:", os.path.join(args.out, args.info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
