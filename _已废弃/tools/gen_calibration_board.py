#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成相机标定用棋盘格打印文件(PNG 300DPI + 同尺寸 PDF)。

标定板是什么、为什么需要: 见 项目方案.md 第 6 节。
Pose2Sim 的相机标定(内参+外参)用经典黑白棋盘格。

用法:
    python gen_calibration_board.py                     # 默认: A4, 10x7格, 25mm
    python gen_calibration_board.py --paper A3          # A3 更大更好用
    python gen_calibration_board.py --cols 12 --rows 9 --square-mm 30

打印须知(脚本运行后也会打印这段):
    1. 打印时选"实际大小/100%缩放",绝不能选"适应页面"!
    2. 打印后用尺子量一个方格的实际边长,以量出来的为准填进标定配置。
    3. 平整裱在硬板上(泡沫板/画板/硬纸板),不能有弯曲褶皱。
"""

import argparse

import numpy as np

# 纸张可打印区域(留 10mm 边距后), 单位 mm
PAPERS = {
    "A4": (210, 297),
    "A3": (297, 420),
    "A2": (420, 594),
}
DPI = 300
MM_PER_INCH = 25.4


def main():
    ap = argparse.ArgumentParser(description="生成棋盘格标定板")
    ap.add_argument("--paper", choices=PAPERS, default="A4")
    ap.add_argument("--cols", type=int, default=10, help="横向方格数(默认10)")
    ap.add_argument("--rows", type=int, default=7, help="纵向方格数(默认7)")
    ap.add_argument("--square-mm", type=float, default=25.0,
                    help="方格边长 mm(默认25)")
    ap.add_argument("--out", default=None, help="输出文件名前缀")
    args = ap.parse_args()

    short, long_ = PAPERS[args.paper]
    # 横放纸张
    paper_w, paper_h = long_, short
    board_w = args.cols * args.square_mm
    board_h = args.rows * args.square_mm
    if board_w > paper_w - 20 or board_h > paper_h - 20:
        raise SystemExit(
            f"[错误] 棋盘 {board_w:.0f}x{board_h:.0f}mm 放不进 {args.paper} 横放"
            f"({paper_w}x{paper_h}mm, 留20mm边距)。减小 --square-mm 或格数,"
            f"或换更大纸张 --paper A3/A2。")

    px_per_mm = DPI / MM_PER_INCH
    sq_px = round(args.square_mm * px_per_mm)
    img_w = round(paper_w * px_per_mm)
    img_h = round(paper_h * px_per_mm)

    # 白底,居中画棋盘
    img = np.full((img_h, img_w), 255, np.uint8)
    x0 = (img_w - args.cols * sq_px) // 2
    y0 = (img_h - args.rows * sq_px) // 2
    for r in range(args.rows):
        for c in range(args.cols):
            if (r + c) % 2 == 0:
                y, x = y0 + r * sq_px, x0 + c * sq_px
                img[y:y + sq_px, x:x + sq_px] = 0

    inner_cols, inner_rows = args.cols - 1, args.rows - 1
    name = args.out or (f"chessboard_{args.paper}_{args.cols}x{args.rows}"
                        f"_{args.square_mm:.0f}mm")

    from PIL import Image
    pil = Image.fromarray(img)
    pil.save(name + ".png", dpi=(DPI, DPI))
    pil.save(name + ".pdf", resolution=DPI)

    print(f"已生成: {name}.png / {name}.pdf ({args.paper} 横放, {DPI}DPI)")
    print(f"  方格边长(设计值) : {args.square_mm} mm")
    print(f"  方格数           : {args.cols} x {args.rows}")
    print(f"  内角点数(标定用) : {inner_cols} x {inner_rows}  <-- 填进标定配置的是这个")
    print()
    print("打印须知:")
    print("  1. 打印时选'实际大小/100%缩放',绝不能选'适应页面'!")
    print("  2. 打印后用尺子量一格实际边长,以量出的值为准(可能与设计值差零点几毫米)。")
    print("  3. 平整裱在硬板上,不能弯曲褶皱。")


if __name__ == "__main__":
    main()
