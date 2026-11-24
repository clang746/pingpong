#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把骨架画到整段视频上,导出带标注的 mp4 —— 不再只有几张关键帧截图。

为什么现在做得起来:
    2026-08-29 起 batch_reference 会把每帧 26 个关键点存进
    <名字>_keypoints.npz。所以画骨架只是读缓存 + 画线,
    **不需要重跑姿态识别**(那要十分钟一段),几十秒就能出一段片子。

画面上会标:
    - 绿色骨架 + 红点关键点(与关键帧截图同一套画法)
    - 左上角:时间、当前帧是否检出人体
    - 检出的每一次挥拍(腕速峰)在其前后 0.3s 内高亮,并标 "STROKE #n"
      —— 用来肉眼核对"系统认为的挥拍"是不是真的挥拍
    - 底部进度条,挥拍位置用刻度标出

用法:
    python render_skeleton_video.py <视频分析目录> [--out 输出.mp4]
        [--max-seconds 30] [--no-stroke-marks]
    例:
    python render_skeleton_video.py \
        <DATA_ROOT>/reference_analysis/forehand_loop/school_team__wide__002_3de882
"""
import argparse, glob, os, sys
import numpy as np
import cv2
from paths import DATA_ROOT
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_reference_video as arv                     # noqa: E402
from skeleton_sequence import load_keypoints              # noqa: E402
from compare_to_reference import (read_angle_csv, find_contacts,  # noqa: E402
                                  infer_fps)
import make_scoring_package as msp                        # noqa: E402
from video_io import open_video

CONTACT_LEAD_S = 0.12   # 双路印证标定: 真触球 ≈ 腕速峰 - 0.12s


def resolve_video(video_dir):
    """分析目录 -> 源视频路径。找不到返回 None。"""
    name = os.path.basename(video_dir.rstrip("\/"))
    sub = os.path.basename(os.path.dirname(video_dir.rstrip("\/")))
    p = msp.resolve_source(sub, name)
    return msp.ascii_video(p, name) if p else None


def main():
    ap = argparse.ArgumentParser(description="导出带骨架标注的视频")
    ap.add_argument("video_dir", nargs="?", default=None)
    ap.add_argument("--batch", action="store_true",
                    help="给所有已存关键点的视频批量生成骨架视频")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--no-stroke-marks", action="store_true")
    args = ap.parse_args()

    if args.batch:
        RA = DATA_ROOT + "/reference_analysis"
        done, skip = 0, 0
        for npz in sorted(glob.glob(os.path.join(RA, "*", "*",
                                                 "*_keypoints.npz"))):
            d = os.path.dirname(npz)
            nm = os.path.basename(d)
            outp = os.path.join(d, nm + "_skeleton.mp4")
            if os.path.exists(outp):
                skip += 1
                continue
            print("=" * 60)
            print(nm)
            try:
                render(d)
                done += 1
            except SystemExit as e:
                print("  跳过:", e)
            except Exception as e:
                print("  出错:", e)
        # 汇总到一个文件夹,方便集中看(硬链接,不占额外磁盘)
        HUB = DATA_ROOT + "/骨架视频"
        os.makedirs(HUB, exist_ok=True)
        n_hub = 0
        for src in sorted(glob.glob(os.path.join(RA, "*", "*",
                                                 "*_skeleton.mp4"))):
            dd = os.path.dirname(src)
            dst = os.path.join(HUB, "%s__%s.mp4" % (
                os.path.basename(os.path.dirname(dd)), os.path.basename(dd)))
            if not os.path.exists(dst):
                try:
                    os.link(src, dst)
                    n_hub += 1
                except OSError:
                    pass
        print("已汇总到 %s (新增 %d 个)" % (HUB, n_hub))
        print("批量完成: 新生成 %d 段, 已存在跳过 %d 段" % (done, skip))
        return
    if not args.video_dir:
        ap.error("给一个视频分析目录,或用 --batch 批量生成")

    render(args.video_dir, args.out, args.max_seconds,
           args.no_stroke_marks)


def render(video_dir, out=None, max_seconds=None, no_marks=False):
    """渲染一段。批量模式直接调它,避免 os.system 过不了中文路径。"""
    vd = video_dir.rstrip("\/")
    name = os.path.basename(vd)
    got = load_keypoints(vd, name)
    if got is None:
        sys.exit("[缺关键点] 该视频还没存关键点序列。先跑:\n"
                 "  python batch_reference.py <源视频目录> --out <分析目录> --force\n"
                 "(2026-08-29 之前分析的视频都没有,需要重跑一次)")
    kpts, scores, frames, fps_npz = got
    idx_of = {int(f): i for i, f in enumerate(frames)}

    src = resolve_video(vd)
    if not src:
        sys.exit(f"[找不到源视频] {name} —— 源文件可能已删除或改名")

    # 挥拍时刻(与现有管线同一套定义:腕速峰)
    contacts = []
    ac = glob.glob(os.path.join(vd, "*_angles.csv"))
    if ac and not no_marks:
        cols = read_angle_csv(ac[0])
        f2 = infer_fps(cols)
        contacts = [c / f2 for c in find_contacts(cols["wrist_speed_px_s"], f2)]

    cap = open_video(src)
    if not cap.isOpened():
        sys.exit(f"[打不开] {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_npz or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(max_seconds * fps) if max_seconds else total

    out_path = out or os.path.join(vd, f"{name}_skeleton.mp4")
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not vw.isOpened():
        sys.exit(f"[写不了] {out_path}")

    print(f"源视频: {os.path.basename(src)}  {W}x{H} {fps:.0f}fps {total}帧")
    print(f"关键点缓存: {len(frames)} 帧(不需要重跑姿态识别)")
    print(f"检出挥拍: {len(contacts)} 次")
    print("渲染中...")

    ct = np.array(contacts) if contacts else np.array([])
    n_drawn = 0
    fi = -1
    while True:
        ok, frame = cap.read()
        fi += 1
        if not ok or fi >= limit:
            break
        t = fi / fps
        i = idx_of.get(fi)
        if i is not None:
            frame = arv.draw_skeleton(frame, kpts[i], scores[i])
            n_drawn += 1
            tag, color = f"t={t:5.1f}s", (0, 255, 255)
        else:
            tag, color = f"t={t:5.1f}s  (未检出人体)", (0, 165, 255)
        cv2.putText(frame, tag, (16, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, color, 2)
        # 挥拍高亮
        if ct.size:
            d = np.abs(ct - t)
            k = int(np.argmin(d))
            if d[k] <= 0.3:
                cv2.putText(frame, f"STROKE #{k+1}", (16, 82),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                cv2.rectangle(frame, (4, 4), (W - 5, H - 5), (0, 0, 255), 4)
        # 底部进度条 + 挥拍刻度
        y0 = H - 18
        cv2.line(frame, (20, y0), (W - 20, y0), (80, 80, 80), 3)
        if total > 0:
            x = int(20 + (W - 40) * min(1.0, fi / total))
            cv2.circle(frame, (x, y0), 7, (0, 255, 255), -1)
        for c in ct:
            cx = int(20 + (W - 40) * min(1.0, (c * fps) / max(1, total)))
            cv2.line(frame, (cx, y0 - 9), (cx, y0 + 9), (0, 0, 255), 2)
        vw.write(frame)
    cap.release()
    vw.release()
    print(f"\n完成: {out_path}")
    print(f"  画出骨架 {n_drawn}/{fi} 帧"
          f"({n_drawn/max(1,fi)*100:.0f}% 的帧检出了人体)")
    print("  红框+STROKE#n = 系统认为的一次挥拍,可用来核对挥拍检测对不对")




if __name__ == "__main__":
    main()
