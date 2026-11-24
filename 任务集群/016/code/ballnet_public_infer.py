#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016：服务器上跑 TrackNet 推理（零样本 / 微调后都走这一个脚本）。

## 为什么不直接用 predict.py

三个坑，都是实测出来的：

1. `--large_video` 用的是 `Video_IterableDataset`，而 `predict.py` 里
   `num_workers = batch_size` —— IterableDataset 在 num_workers>0 时
   **每个 worker 各从头读一遍视频**，实测 1.5 秒/帧（1.68 万帧要 7 小时）。
2. 就算 worker 改成 0，数据集里逐帧 `Image.fromarray` / `PIL.resize`
   在这台机器上是 **154 ms / 8 帧/秒**（cv2 是 1178 帧/秒），整条流水线 0.5 帧/秒。
3. GPU 是**共享**的（实测同时有别人的 4.9 GB + 9.3 GB 进程），
   A40 上 batch 16 只要 0.409 秒/批，batch 32 直接 OOM。

所以这里用 cv2 解码 + torch 直接前向，窗口拼装、时序集成权重
（`get_ensemble_weight(seq,'weight')`）、阈值取最大连通域质心，全部照
TrackNetV3 的 `dataset.py` / `predict.py` 口径，只换了"缩放的库""读视频的方式"
和"拼 batch 的地方"（在 GPU 上拼，省掉 0.6 秒/批 的主机内存拷贝）。

## `--only_blocks`：只算标注窗口

OpenTTGames 的 `ball_markup.json` 只在事件附近标了球（每个事件 17 帧）。
16800 帧里真正有标注的只有 800 多帧，其余帧算了也用不上。
`--only_blocks` 会按 `ball_markup.json` 圈出这些窗口（左右各留 `seq-1` 帧
让时序集成权重凑齐），只推这些窗口，**其余帧一律输出 Visibility=0**。

实测 test_1：全片 16793 个窗口 -> 约 1000 个，快 14 倍。
注意：开了这个开关，`pred_on_unmarked` 那栏就没有意义了（按构造为 0）。

## 输出

`Frame,Visibility,X,Y`，坐标是**原分辨率像素**（predict.py 的口径）。
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "/gemini/code/ballnet_016/TrackNetV3")
from utils.general import get_model, HEIGHT, WIDTH   # noqa: E402
from test import get_ensemble_weight                # noqa: E402

CH = 256          # 每块读多少帧（重叠 seq-1 帧）


def build_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    seq_len = ckpt["param_dict"]["seq_len"]
    bg_mode = ckpt["param_dict"]["bg_mode"]
    m = get_model("TrackNet", seq_len, bg_mode).cuda().eval()
    m.load_state_dict(ckpt["model"])
    return m, seq_len, bg_mode


def median_bg(cap, n_frames, n=60):
    """均匀抽 n 帧取中位（RGB）。

    这里**故意用 seek**：实测 `cap.set(POS_FRAMES)` 一次要 0.68 秒
    （H.264 得退回关键帧重解），60 次约 40 秒；但顺序读到底在 game_2 那种
    17 万帧的视频上要 11 分钟。两害相权，只在 60 个点上 seek 更划算。
    """
    idx = np.linspace(0, max(0, n_frames - 1), n).astype(int)
    imgs = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        imgs.append(cv2.cvtColor(cv2.resize(fr, (WIDTH, HEIGHT)), cv2.COLOR_BGR2RGB))
    return np.median(np.stack(imgs, 0), axis=0).astype(np.uint8)


def largest_centroid(hm, thresh=0.5):
    mask = (hm > thresh).astype(np.uint8)
    if mask.sum() == 0:
        return None
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return float(cent[k][0]), float(cent[k][1])


def blocks_from_markup(path, pad=0, n_frames=None):
    """ball_markup.json → [(首帧, 末帧), ...]，闭区间"""
    b = json.load(open(path, encoding="utf-8"))
    ks = sorted(int(k) for k in b)
    if not ks:
        return []
    out, cur = [], [ks[0], ks[0]]
    for k in ks[1:]:
        if k == cur[1] + 1:
            cur[1] = k
        else:
            out.append((cur[0], cur[1]))
            cur = [k, k]
    out.append((cur[0], cur[1]))
    if n_frames:
        out = [(max(0, a - pad), min(n_frames - 1, z + pad)) for a, z in out]
    else:
        out = [(max(0, a - pad), z + pad) for a, z in out]
    return out


def run(video, ckpt, out_csv, batch=8, max_frames=0, only_blocks=None,
        pad_ctx=True, verbose=True):
    model, seq, bg_mode = build_model(ckpt)
    assert bg_mode == "concat", "只支持 bg_mode=concat（原版权重的设置）"
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 120.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_read = total if (not max_frames or max_frames >= total) else max_frames
    w0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    ws, hs = w0 / WIDTH, h0 / HEIGHT

    t0 = time.time()
    if verbose:
        print("  %s: %d 帧, %dx%d @ %.0f fps" % (os.path.basename(video), n_read,
                                                w0, h0, fps), flush=True)
        print("  算中位背景（60 次 seek，约 40 秒）...", flush=True)
    bg = median_bg(cap, n_read)
    bgf = torch.from_numpy(bg).permute(2, 0, 1).contiguous().float().div_(255).cuda()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if verbose:
        print("  背景图好了（%.0f 秒）" % (time.time() - t0), flush=True)

    # 哪些窗口要算：窗口**末帧**落在 need_end 里
    need_end = None
    if only_blocks:
        need_end = np.zeros(n_read, bool)
        for a, z in only_blocks:
            lo = max(0, a)
            hi = min(n_read - 1, z + (seq - 1 if pad_ctx else 0))
            need_end[lo:hi + 1] = True
        if verbose:
            print("  只算标注窗口：%d 个窗口末帧 / %d 帧" % (
                int(need_end.sum()), n_read), flush=True)

    weight = get_ensemble_weight(seq, "weight").numpy()
    wtorch = torch.from_numpy(weight).float().cuda()

    acc, wsum, points = {}, {}, {}
    buf, base, idx = [], 0, 0
    n_run = 0

    def finalize(f):
        a = acc.pop(f, None)
        if a is None:
            return
        hm = a / max(wsum.pop(f, 0.0), 1e-6)
        c = largest_centroid(hm)
        if c is not None:
            points[f] = (c[0] * ws, c[1] * hs)

    while idx < n_read:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        buf.append(cv2.resize(fr, (WIDTH, HEIGHT)))      # BGR uint8
        if len(buf) < CH and idx < n_read:
            continue

        n_win = len(buf) - seq + 1
        if need_end is None:
            starts = list(range(n_win))
        else:
            starts = [s for s in range(n_win) if need_end[base + s + seq - 1]]

        if starts:
            # 整块搬到 GPU，窗口在显存里拼（主机内存拼一次要 0.6 秒，比前向还慢）。
            # 只在 GPU 上留 uint8（256 帧 113 MB），转 float 放到每批里做，省一半显存。
            chunk = torch.from_numpy(np.stack(buf)).cuda().permute(0, 3, 1, 2)
            for i in range(0, len(starts), batch):
                ss = starts[i:i + batch]
                bs = len(ss)
                off = (torch.tensor(ss, device="cuda").unsqueeze(1)
                       + torch.arange(seq, device="cuda"))
                frames = chunk[off].reshape(bs, 3 * seq, HEIGHT, WIDTH)
                frames = frames.float().div_(255)
                x = torch.cat([bgf.expand(bs, 3, HEIGHT, WIDTH), frames], 1)
                with torch.no_grad():
                    y = model(x)
                n_run += bs
                for b in range(bs):
                    for k in range(seq):
                        f = base + ss[b] + k
                        add = (y[b, k] * wtorch[k]).cpu().numpy()
                        if f in acc:
                            acc[f] += add
                            wsum[f] += float(weight[k])
                        else:
                            acc[f] = add
                            wsum[f] = float(weight[k])
            del chunk

        last = base + len(buf) - seq
        for f in [g for g in list(acc) if g <= last]:
            finalize(f)
        keep = seq - 1
        base += len(buf) - keep
        buf = buf[-keep:]

        if verbose and (idx % 4096 < CH):
            el = time.time() - t0
            print("  %d/%d 帧  已推 %d 窗  %.0f 帧/秒  有球 %d" % (
                idx, n_read, n_run, idx / max(el, 1e-6), len(points)), flush=True)

    cap.release()
    for f in list(acc):
        finalize(f)

    el = time.time() - t0
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Frame", "Visibility", "X", "Y"])
        for i in range(n_read):
            p = points.get(i)
            if p is None:
                w.writerow([i, 0, 0, 0])
            else:
                w.writerow([i, 1, round(p[0], 1), round(p[1], 1)])
    st = {"video": os.path.basename(video), "frames": n_read,
          "windows_run": n_run,
          "detected": len(points),
          "det_rate": round(100.0 * len(points) / max(1, n_read), 1),
          "seconds": round(el, 1),
          "fps": round(n_read / el, 1) if el else 0,
          "size": [w0, h0], "seq_len": seq, "batch": batch,
          "csv": out_csv}
    if verbose:
        print(json.dumps(st, ensure_ascii=False), flush=True)
    return st


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--blocks", default="",
                    help="ball_markup.json 路径；给了就只算标注窗口（快 10 倍以上）")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    blocks = None
    if args.blocks:
        blocks = blocks_from_markup(args.blocks)
    st = run(args.video, args.ckpt, args.out, args.batch, args.max_frames, blocks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
