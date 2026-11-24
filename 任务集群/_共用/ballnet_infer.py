#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-016：本机用 ONNX 跑学过的找球模型（TrackNetV3 的 TrackNet 头）。

## 为什么是 ONNX

本机所有 conda 环境都没有**能用显卡的 torch**（`Pose2Sim`/`math` 是 CPU 版，
`Pose2SimGPU` 里干脆没有 torch）。而 `Pose2SimGPU` 有 `onnxruntime-gpu 1.23.2`，
带 CUDA。所以路线是：**服务器训练 → 导出 ONNX → 本机 onnxruntime 推理**。

## 输入怎么拼（照 TrackNetV3 的 dataset.py）

`bg_mode='concat'` 时，输入通道 = `3 + 3*seq_len`，**中位背景图拼在最前面**：

    [bg, frame_t, frame_{t+1}, ..., frame_{t+seq_len-1}]   每帧 3 通道
    全部 /255，RGB 顺序（TrackNetV3 训练时把 BGR 反成了 RGB）

背景图：从视频里均匀抽 60 帧取中位数 —— 球和人会动，取中位后会被抹掉。

## 输出怎么取（任务单第 4 步写死的口径）

热力图 > 0.5 → 取**最大的那块连通域** → 算质心 → 按 512×288 → 原分辨率的
比例换回去。没有连通域就是"这帧没看见球"，CSV 里留空。

帧与帧之间用 TrackNetV3 自己的时序集成权重（`get_ensemble_weight(seq,'weight')`，
两端低中间高），不是我自己发明的 —— 滑动步长 1，一帧会被 8 个窗口各判一次。

## 显卡

必须包在 `with gpu_lock.hold("任务016")` 里（本机显卡还有别的任务在排队）。
拿不到锁就排队等，不绕过。

## 用法

    python analysis/ballnet_infer.py --onnx <DATA_ROOT>/_wb_016\\models\\tracknet_zero.onnx \
        --out <DATA_ROOT>/_wb_016\\zeroshot --ids 21 22 14
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from paths import DATA_ROOT


def _add_cuda_dlls():
    """把 Pose2SimGPU 里现成的 CUDA 运行库目录挂上。

    onnxruntime-gpu 找不到 `cublasLt64_12.dll` 就整个 CUDA provider 退回 CPU
    （实测 3 帧/秒，比显卡慢一个数量级，而且不报错、只在 stderr 里唠叨）。
    这些 DLL 本来就在这个环境的 `lib/site-packages/nvidia/*/bin` 下 ——
    只是不在搜索路径上。**不往环境里装任何包**，只把已有目录加进来、预加载一次。
    """
    import ctypes
    import glob
    base = os.path.join(os.path.dirname(sys.executable), "lib",
                        "site-packages", "nvidia")
    for sub in ("cuda_runtime", "cuda_nvrtc", "nvjitlink", "cublas", "cufft",
                "cudnn"):
        d = os.path.join(base, sub, "bin")
        if not os.path.isdir(d):
            continue
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
        for f in sorted(glob.glob(os.path.join(d, "*.dll"))):
            try:
                ctypes.WinDLL(f)      # 先载进来，provider 再找同名 DLL 就命中
            except Exception:
                pass


_add_cuda_dlls()
import onnxruntime as ort        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "backend"))

from video_io import open_video        # noqa: E402
import gpu_lock                        # noqa: E402

HEIGHT, WIDTH = 288, 512
BG_SAMPLES = 60
CHUNK = 256            # 每块读多少帧（串流，内存只占一块）
BATCH = 1              # 一次推几个窗口。实测 batch 8 会撑爆 6GB 显存（2 窗口/秒），
                       # batch 1~2 反而最快（~25 窗口/秒，见结果文件的速度一节）


def db_video(vid):
    import sqlite3
    con = sqlite3.connect("file:" + DATA_ROOT + "/platform/pingpong.db?mode=ro",
                          uri=True)
    con.row_factory = sqlite3.Row
    r = con.execute("select id, orig_name, stored_path, width, height, fps "
                    "from videos where id=?", (vid,)).fetchone()
    con.close()
    return dict(r) if r else None


def ensemble_weight(seq):
    """TrackNetV3 `get_ensemble_weight(seq, 'weight')`：两端 1，中间 seq/2。"""
    w = np.ones(seq, np.float32)
    for i in range(int(np.ceil(seq / 2))):
        w[i] = i + 1
        w[seq - i - 1] = i + 1
    return w / w.sum()


def median_bg(cap, n_frames, seq):
    """均匀抽 60 帧取中位。→ (3,288,512) uint8 RGB"""
    idx = np.linspace(0, max(0, n_frames - 1), BG_SAMPLES).astype(int)
    samples = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        fr = cv2.resize(fr, (WIDTH, HEIGHT))
        samples.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    if not samples:
        return None
    med = np.median(np.stack(samples, 0), axis=0).astype(np.uint8)
    return np.moveaxis(med, -1, 0)          # (3,H,W)


def largest_blob_centroid(hm, thresh=0.5):
    """热力图 → 最大连通域质心（288×512 坐标系）。没有就 None。"""
    mask = (hm > thresh).astype(np.uint8)
    if mask.sum() == 0:
        return None
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    k = 1 + int(np.argmax(areas))
    return float(cent[k][0]), float(cent[k][1])


class VramWatch(threading.Thread):
    """后台采样 nvidia-smi，拿显存峰值（本机没有 pynvml）。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5).stdout
                v = int(out.strip().splitlines()[0])
                self.peak = max(self.peak, v)
            except Exception:
                pass

    def halt(self):
        self.stop = True


def infer_video(path, sess, in_name, seq, out_csv, max_seconds, w0, h0):
    w_scaler, h_scaler = w0 / WIDTH, h0 / HEIGHT
    cap = open_video(path)
    if not cap.isOpened():
        return {"why": "打不开视频"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    n_read = min(total, int(round(max_seconds * fps))) if total else 0

    bg = median_bg(cap, n_read, seq)
    if bg is None:
        return {"why": "抽不出背景帧"}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    weight = ensemble_weight(seq)
    acc, wsum = {}, {}
    points = {}
    t0 = time.time()
    n_infer = 0

    def finalize(f):
        a = acc.pop(f, None)
        if a is None:
            return
        s = float(wsum.pop(f, 0.0))
        hm = a / max(s, 1e-6)
        c = largest_blob_centroid(hm)
        if c is not None:
            points[f] = (c[0] * w_scaler, c[1] * h_scaler)

    buf, base, idx = [], 0, 0
    while idx < n_read:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        fr = cv2.resize(fr, (WIDTH, HEIGHT))
        buf.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if len(buf) < CHUNK and idx < n_read:
            continue

        # 这一块里所有完整的窗口
        n_win = len(buf) - seq + 1
        s = 0
        while s < n_win:
            bs = min(BATCH, n_win - s)
            x = np.empty((bs, 3 + 3 * seq, HEIGHT, WIDTH), np.float32)
            for b in range(bs):
                x[b, :3] = bg
                for k in range(seq):
                    x[b, 3 + 3 * k:6 + 3 * k] = buf[s + b + k].transpose(2, 0, 1)
            x /= 255.0
            y = sess.run(None, {in_name: x})[0]      # (bs, seq, H, W)
            n_infer += bs
            for b in range(bs):
                for k in range(seq):
                    f = base + s + b + k
                    if f not in acc:
                        acc[f] = y[b, k] * weight[k]
                        wsum[f] = float(weight[k])
                    else:
                        acc[f] += y[b, k] * weight[k]
                        wsum[f] += float(weight[k])
            s += bs
        # 窗口 start ≤ base+len(buf)-seq 的帧都已经吃满所有窗口了
        last_final = base + len(buf) - seq
        for f in [f for f in list(acc) if f <= last_final]:
            finalize(f)
        keep = seq - 1
        base += len(buf) - keep
        buf = buf[-keep:]
    cap.release()
    for f in list(acc):
        finalize(f)

    el = time.time() - t0
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["frame", "time_s", "x_px", "y_px"])
        for i in range(n_read):
            p = points.get(i)
            if p is None:
                wtr.writerow([i, round(i / fps, 4), "", ""])
            else:
                wtr.writerow([i, round(i / fps, 4), round(p[0], 1),
                              round(p[1], 1)])
    return {"n_read": n_read, "n_det": len(points),
            "det_rate": round(100.0 * len(points) / max(1, n_read), 1),
            "fps_proc": round(n_read / el, 1) if el > 0 else 0,
            "seconds": round(el, 1), "n_windows": n_infer,
            "frame_wh": [w0, h0], "csv": out_csv}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", type=int,
                    default=[21, 22, 14, 17, 8, 12, 71, 73, 95])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.onnx, sess_options=so,
                                providers=["CUDAExecutionProvider",
                                           "CPUExecutionProvider"])
    print("providers:", sess.get_providers())
    inp = sess.get_inputs()[0]
    in_name = inp.name
    shape = inp.shape
    seq = (shape[1] - 3) // 3 if isinstance(shape[1], int) else 8
    print("input:", in_name, shape, "-> seq_len", seq)

    summary = {}
    print("%-5s %-26s %7s %7s %7s %8s %s"
          % ("id", "视频", "读帧", "检出", "检出率", "帧/秒", "说明"))
    watch = VramWatch()
    with gpu_lock.hold("任务016"):
        watch.start()
        for vid in args.ids:
            r = db_video(vid)
            if not r:
                print("%-5d [库里没有]" % vid)
                continue
            name = os.path.basename(r["stored_path"] or "")
            out_csv = os.path.join(args.out, "%d_ball.csv" % vid)
            st = infer_video(r["stored_path"], sess, in_name, seq, out_csv,
                             args.seconds, r["width"], r["height"])
            st["name"] = name
            st["onnx"] = os.path.basename(args.onnx)
            summary[vid] = st
            print("%-5d %-26s %7s %7s %7s %8s %s"
                  % (vid, name[:26], st.get("n_read", "-"),
                     st.get("n_det", "-"),
                     (str(st.get("det_rate")) + "%") if "det_rate" in st else "-",
                     st.get("fps_proc", "-"), st.get("why", "")))
            with open(os.path.join(args.out, "_infer_summary.json"), "w",
                      encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=1)
        watch.halt()
    print("显存峰值(MiB):", watch.peak)
    with open(os.path.join(args.out, "_infer_summary.json"), "w",
              encoding="utf-8") as f:
        summary["_vram_peak_mib"] = watch.peak
        summary["_onnx"] = os.path.basename(args.onnx)
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
