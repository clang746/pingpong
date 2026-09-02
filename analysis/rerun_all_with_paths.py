#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全量重跑姿态分析,给所有视频补上挥拍轨迹坐标列。

为什么要重跑:
    手腕/肩/髋的画面坐标本来就算出来了,但 2026-08-29 之前在**写盘那一步
    被丢掉**,CSV 里只留了 4 条关节角度曲线 + 腕速。结果是挥拍轨迹形状
    无从计算,而正手攻球与弧圈的区别恰恰在轨迹方向上(向前压 vs 向上摩擦)。
    诊断显示分类器训练集自测 99.7%、跨视频只有 58.2%,学习曲线早已压平 ——
    瓶颈是特征不是标注量,所以值得付这次重跑的代价。

耗时:
    多数视频 1280p/30fps 约 1100 帧 ≈ 3 分钟;
    王老师那批 1080p/100fps 约 1700 帧 ≈ 10 分钟。
    全部 110 段合计**大约 10 小时**,建议挂着过夜。
    中途断了可以直接再跑一遍:已经带轨迹列的会自动跳过(不加 --force-all)。

用法:
    python rerun_all_with_paths.py --dry-run    # 先看要跑哪些、预计多久
    python rerun_all_with_paths.py              # 真跑(可随时 Ctrl+C,进度不丢)
"""

import argparse
import csv
import glob
import os
import sys
import time
from video_io import open_video

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P  # noqa: E402

RA = P.under("reference_analysis")
NEW_COL = "wrist_x"


def needs_rerun(vd):
    """该视频目录的角度CSV缺轨迹列吗?"""
    ac = glob.glob(os.path.join(vd, "*_angles.csv"))
    if not ac:
        return False
    try:
        with open(ac[0], encoding="utf-8-sig") as f:
            return NEW_COL not in (f.readline() or "")
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description="全量补跑轨迹坐标")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--limit", type=int, default=None,
                    help="本次最多跑几个(分批跑时用)")
    args = ap.parse_args()

    import make_scoring_package as msp
    from video_dedup import canonical_id

    pending = []       # (子集, 视频目录名, 源视频路径)
    done = 0
    for sub in sorted(os.listdir(RA)):
        sub_dir = os.path.join(RA, sub)
        if not os.path.isdir(sub_dir):
            continue
        for name in sorted(os.listdir(sub_dir)):
            vd = os.path.join(sub_dir, name)
            if not os.path.isdir(vd):
                continue
            if not glob.glob(os.path.join(vd, "*_angles.csv")):
                continue
            if not needs_rerun(vd):
                done += 1
                continue
            src = msp.resolve_source(sub, name)
            if src:
                pending.append((sub, name, src))

    # 同一段素材可能出现在多个技术目录里(还有内容相同但文件名不同的副本)。
    # 姿态只跑一次,算完把角度CSV复制给同内容的其它目录 —— 141 个目录
    # 实际只需算约 99 次,省掉三成机时。
    by_content = {}
    for sub, name, src in pending:
        by_content.setdefault(canonical_id(name), []).append((sub, name, src))
    todo = [(v[0][0], v[0][1], v[0][2], v[1:]) for v in by_content.values()]
    n_copies = sum(len(t[3]) for t in todo)

    print("=" * 74)
    print("全量补跑挥拍轨迹坐标")
    print("=" * 74)
    print(f"已有轨迹列: {done} 个视频目录")
    print(f"待补跑目录: {len(pending)} 个")
    print(f"实际需要算: {len(todo)} 段(其余 {n_copies} 个是同内容,直接复制结果)")
    if args.limit:
        todo = todo[:args.limit]
        print(f"本次只跑前 {len(todo)} 个(--limit)")
    if not todo:
        print("\n全部完成,无需重跑。")
        return

    # 估时(按帧数与分辨率,系数来自实测: 1680帧@1080p ≈ 10 分钟)
    import cv2
    total_min = 0.0
    for sub, name, src, _sib in todo:
        cap = open_video(src)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
        cap.release()
        total_min += n * 0.35 * (w / 1920.0) ** 2 / 60
    print(f"预计耗时: 约 {total_min/60:.1f} 小时")
    if args.dry_run:
        print("\n(--dry-run,未执行)前 10 个:")
        for sub, name, _s, sib in todo[:10]:
            extra = f"   (+{len(sib)} 个同内容目录复制)" if sib else ""
            print(f"    {sub}/{name}{extra}")
        return

    from rtmlib import BodyWithFeet
    import batch_reference as br
    import types
    print(f"\n加载姿态模型(balanced, {args.device})...")
    model = BodyWithFeet(mode="balanced", backend="onnxruntime",
                         device=args.device)
    fargs = types.SimpleNamespace(hand="right", stride=1, top_peaks=3)

    t0 = time.time()
    n_ok = n_fail = n_copied = 0
    for i, (sub, name, src, sibs) in enumerate(todo, 1):
        out_sub = os.path.join(RA, sub, name)
        el = time.time() - t0
        eta = (el / max(1, i - 1)) * (len(todo) - i + 1) / 60 if i > 1 else 0
        print(f"\n[{i}/{len(todo)}] {sub}/{name}"
              + (f"   (已用 {el/60:.0f} 分钟, 预计还需 {eta:.0f} 分钟)"
                 if i > 1 else ""))
        try:
            src2 = msp.ascii_video(src, name)   # 中文路径 OpenCV 打不开
            br.analyze_one(model, src2, out_sub, name, fargs)
            n_ok += 1
            # 同内容的其它目录直接复制角度CSV,不重复算姿态
            import shutil
            made = os.path.join(out_sub, f"{name}_angles.csv")
            for s2, n2, _src2 in sibs:
                dst_dir = os.path.join(RA, s2, n2)
                os.makedirs(dst_dir, exist_ok=True)
                try:
                    shutil.copy2(made, os.path.join(dst_dir, f"{n2}_angles.csv"))
                    n_copied += 1
                except OSError as e:
                    print(f"    [复制失败] {s2}/{n2}: {e}")
        except Exception as e:
            print(f"    [失败] {e}")
            n_fail += 1

    print(f"\n=== 算了 {n_ok} 段, 复制 {n_copied} 份, 失败 {n_fail} 个, "
          f"共用时 {(time.time()-t0)/60:.0f} 分钟 ===")
    if n_fail:
        print("失败的可以直接再跑一遍本脚本(成功的会自动跳过)。")
    print("\n下一步: python test_path_features.py  看轨迹特征带来多少提升")


if __name__ == "__main__":
    main()
