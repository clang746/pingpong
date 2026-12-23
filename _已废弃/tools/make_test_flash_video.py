#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成"已知闪光帧号"的合成测试视频,用来验证 find_sync_flash.py 检测是否正确。

模拟真实拍摄条件:
    - 背景有缓慢光照波动(模拟环境光变化)
    - 画面里有一个来回移动的亮色块(模拟运动员走动)
    - 在指定帧插入一次闪光,可控制闪光强度和覆盖画面的面积比例
      (面积比例小 = 模拟手电筒离得远、只照亮画面一小块的苛刻情况)

用法:
    python make_test_flash_video.py 输出.mp4 --flash-frame 137
    python make_test_flash_video.py 输出.mp4 --flash-frame 90 --area 0.05 --strength 180

生成后脚本会打印真实闪光帧号,拿去和 find_sync_flash.py 的检测结果对比。
"""

import argparse
import os
import sys

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description="生成已知闪光帧的合成测试视频")
    ap.add_argument("output", help="输出视频路径(建议 .mp4,放纯英文路径)")
    ap.add_argument("--frames", type=int, default=300, help="总帧数(默认300)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--flash-frame", type=int, default=137,
                    help="闪光出现的帧号(真值,默认137)")
    ap.add_argument("--flash-duration", type=int, default=3,
                    help="闪光持续帧数(默认3)")
    ap.add_argument("--strength", type=int, default=200,
                    help="闪光亮度增量 0-255(默认200)")
    ap.add_argument("--area", type=float, default=1.0,
                    help="闪光覆盖画面的面积比例 0-1(默认1=全屏,0.05=远处小光斑)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.output.isascii():
        print("[警告] 输出路径含非英文字符,OpenCV 可能写入失败。")
    if not (0 <= args.flash_frame < args.frames):
        sys.exit("[错误] --flash-frame 必须在 0 到 --frames 之间")

    rng = np.random.default_rng(args.seed)
    w, h = args.width, args.height

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, args.fps, (w, h))
    if not writer.isOpened():
        sys.exit(f"[错误] 无法创建输出视频: {args.output}")

    # 静态背景:柔和渐变,模拟球馆墙面/地面
    yy, xx = np.mgrid[0:h, 0:w]
    background = (60 + 40 * yy / h + 20 * xx / w).astype(np.float32)

    for i in range(args.frames):
        # 缓慢环境光波动(±6 亮度,周期约 8 秒)
        ambient = 6.0 * np.sin(2 * np.pi * i / (8 * args.fps))
        frame = background + ambient

        # 移动的"运动员"色块(亮度 150 的椭圆,左右往返)
        cx = int(w * (0.5 + 0.35 * np.sin(2 * np.pi * i / (4 * args.fps))))
        cy = int(h * 0.6)
        cv2.ellipse(frame, (cx, cy), (40, 90), 0, 0, 360, 150, -1)

        # 传感器噪声
        frame += rng.normal(0, 3, (h, w)).astype(np.float32)

        # 闪光
        if args.flash_frame <= i < args.flash_frame + args.flash_duration:
            if args.area >= 1.0:
                frame += args.strength
            else:
                # 面积比例 -> 等效半径的圆形光斑,放在画面右上区域
                radius = int(np.sqrt(args.area * w * h / np.pi))
                mask = np.zeros((h, w), np.float32)
                cv2.circle(mask, (int(w * 0.75), int(h * 0.25)),
                           radius, float(args.strength), -1)
                frame += mask

        frame = np.clip(frame, 0, 255).astype(np.uint8)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))

    writer.release()
    print(f"已生成: {args.output}")
    print(f"  总帧数       : {args.frames} @ {args.fps}fps")
    print(f"  真实闪光帧号 : {args.flash_frame} (持续{args.flash_duration}帧)")
    print(f"  闪光强度/面积: {args.strength} / {args.area}")
    print("用 find_sync_flash.py 检测后,对比检测帧号是否等于真实帧号。")


if __name__ == "__main__":
    main()
