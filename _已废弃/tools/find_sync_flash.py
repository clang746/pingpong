#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多机位同步信号(闪光)查找脚本。

原理(见 项目方案.md 第 2 节 Tier 0):
    所有相机开始录制后,制造一次全场可见的闪光。
    本脚本逐帧计算画面平均亮度,定位亮度骤增的那一帧,
    作为各路视频的"时间零点",从而对齐多台相机。

用法:
    python find_sync_flash.py 视频1.mp4 [视频2.mp4 ...] [选项]

选项:
    --max-seconds N   只扫描视频前 N 秒(闪光一般在开头,默认扫全片)
    --plot            保存亮度曲线图 <视频名>_brightness.png(标出检测到的闪光帧)
    --csv             保存逐帧亮度数据 <视频名>_brightness.csv
    --min-z N         判定闪光的最低置信度(稳健 z 分数,默认 8.0)

输出:
    每个视频: 闪光帧号、时间戳、置信度
    多个视频时: 相互之间的帧偏移表(以第一个视频为基准)

注意:
    Windows 下 OpenCV 无法打开含中文的路径,视频请放在纯英文路径下
    (例如 E:\\pingpong_data\\)。脚本会检测并明确提示。
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np


def check_path_openable(path: str) -> None:
    """针对 Windows + OpenCV 的中文路径问题给出明确提示。"""
    if not os.path.exists(path):
        sys.exit(f"[错误] 文件不存在: {path}")
    if not path.isascii():
        print(f"[警告] 路径含非英文字符: {path}")
        print("        Windows 下 OpenCV 很可能打不开,若下面报错请把视频移到纯英文路径。")


def frame_brightness_curve(path: str, max_seconds: float | None = None):
    """逐帧计算平均亮度(缩小到 160x90 灰度图求均值,速度快且足够灵敏)。

    返回 (brightness 数组, fps, 总帧数)。
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(
            f"[错误] OpenCV 无法打开视频: {path}\n"
            "       若路径含中文,请移到纯英文路径后重试;"
            "否则检查文件是否损坏、编码是否被支持。"
        )
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(max_seconds * fps) if max_seconds else total or 10**9

    values = []
    while len(values) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        values.append(float(gray.mean()))
    cap.release()

    if len(values) < 10:
        sys.exit(f"[错误] 视频过短或读取失败(只读到 {len(values)} 帧): {path}")
    return np.array(values), fps, len(values)


def find_flash(brightness: np.ndarray, min_z: float = 8.0):
    """在亮度曲线中找亮度骤增帧。

    方法: 对相邻帧亮度差做稳健 z 分数(中位数 + MAD,不受闪光本身影响),
    取最大正向跳变。返回 (闪光帧号, z 分数, 是否可信, 前5候选)。
    闪光帧号 = 亮度跳变后的那一帧(第一帧看到光)。
    """
    diff = np.diff(brightness)
    med = np.median(diff)
    mad = np.median(np.abs(diff - med))
    scale = 1.4826 * mad + 1e-9
    z = (diff - med) / scale

    order = np.argsort(z)[::-1]
    top5 = [(int(i) + 1, float(z[i])) for i in order[:5]]
    best_frame, best_z = top5[0]
    return best_frame, best_z, best_z >= min_z, top5


def save_plot(brightness: np.ndarray, flash_frame: int, out_png: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 4))
    plt.plot(brightness, linewidth=0.8)
    plt.axvline(flash_frame, color="red", linestyle="--",
                label=f"flash frame = {flash_frame}")
    plt.xlabel("frame")
    plt.ylabel("mean brightness")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description="多机位同步闪光查找")
    ap.add_argument("videos", nargs="+", help="一个或多个视频文件")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--min-z", type=float, default=8.0)
    args = ap.parse_args()

    results = []
    for path in args.videos:
        check_path_openable(path)
        brightness, fps, n = frame_brightness_curve(path, args.max_seconds)
        frame, zscore, ok, top5 = find_flash(brightness, args.min_z)

        name = os.path.splitext(os.path.basename(path))[0]
        status = "OK" if ok else "不可信!"
        print(f"\n=== {os.path.basename(path)} ===")
        print(f"  扫描帧数 : {n}  (fps={fps:.2f})")
        print(f"  闪光帧号 : {frame}  (第 {frame / fps:.3f} 秒)")
        print(f"  置信度 z : {zscore:.1f}  [{status}]")
        if not ok:
            print(f"  [警告] 最大亮度跳变 z={zscore:.1f} 低于阈值 {args.min_z},")
            print("         可能视频里根本没有闪光,或闪光太弱/太远。前 5 个候选:")
            for f, s in top5:
                print(f"           帧 {f:6d}   z={s:.1f}")

        base = os.path.join(os.path.dirname(path) or ".", name)
        if args.plot:
            save_plot(brightness, frame, base + "_brightness.png",
                      f"{name}  flash@{frame} z={zscore:.1f}")
            print(f"  曲线图   : {base}_brightness.png")
        if args.csv:
            with open(base + "_brightness.csv", "w", newline="",
                      encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["frame", "mean_brightness"])
                w.writerows(enumerate(brightness.tolist()))
            print(f"  亮度数据 : {base}_brightness.csv")

        results.append((os.path.basename(path), frame, fps, ok))

    if len(results) > 1:
        print("\n=== 多机位帧偏移表(以第一个视频为基准) ===")
        ref_name, ref_frame, ref_fps, _ = results[0]
        print(f"  基准: {ref_name} 闪光帧 {ref_frame}")
        for name, frame, fps, ok in results[1:]:
            offset = frame - ref_frame
            note = "" if ok else "   <-- 该视频闪光检测不可信,偏移无效!"
            print(f"  {name}: 闪光帧 {frame}, 偏移 {offset:+d} 帧 "
                  f"(约 {offset / fps:+.3f} 秒){note}")
        if any(abs(r[2] - ref_fps) > 0.01 for r in results[1:]):
            print("  [注意] 各视频 fps 不一致,对齐时须按时间(秒)而不是帧号换算。")


if __name__ == "__main__":
    main()
