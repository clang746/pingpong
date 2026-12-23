# -*- coding: utf-8 -*-
"""人工抽查剪辑结果:抽帧拼图 + 每个时间点的判据数值。

## 这个工具解决什么

剪辑判据(挥拍 + 球运动)只能靠**看结果**来验证。但"看视频"这件事没法自动化,
所以退一步:把剪好的片子按固定间隔抽帧,拼成一张带时间戳的联系表,
**同时**把每一帧所在窗口的判据数值印在旁边。

这样一眼就能对上:第 42 秒那格明显是俩人在说话 → 查表发现那段
「板/秒 0.62、球斑中位 1.0」→ 知道是哪个判据放行的 → 才谈得上改。
光看视频只能说"这里不对",光看数值只能说"这里数值不高",
**两个对齐才能定位原因。**

## 用法

    python analysis/inspect_condensed.py 某个.mp4
    python analysis/inspect_condensed.py 某个.mp4 --cols 6 --every 4
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from video_io import open_video          # noqa: E402


def sample_frames(path, n=24, width=300):
    """→ [(秒, 缩略图BGR)]。均匀铺开取样,不是只取开头。"""
    cap = open_video(path)
    if not cap.isOpened():
        return [], 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return [], 0.0
    idx = np.linspace(0, max(0, total - 2), n).astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        thumb = cv2.resize(fr, (width, max(1, int(h * width / w))))
        out.append((i / fps, thumb))
    cap.release()
    return out, total / fps


def contact_sheet(frames, cols, out_png, title=""):
    """拼成联系表,每格左上角标秒数。"""
    if not frames:
        return None
    tw, th = frames[0][1].shape[1], frames[0][1].shape[0]
    rows = (len(frames) + cols - 1) // cols
    pad, top = 4, 26
    W = cols * (tw + pad) + pad
    H = top + rows * (th + pad + 18) + pad
    sheet = np.full((H, W, 3), 24, np.uint8)
    cv2.putText(sheet, title[:110], (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (210, 210, 210), 1, cv2.LINE_AA)
    for k, (t, img) in enumerate(frames):
        r, c = k // cols, k % cols
        x = pad + c * (tw + pad)
        y = top + r * (th + pad + 18)
        sheet[y:y + th, x:x + tw] = img
        cv2.putText(sheet, "%5.1fs" % t, (x + 3, y + th + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 220, 120), 1,
                    cv2.LINE_AA)
    cv2.imwrite(out_png, sheet)
    return out_png


def window_metrics(path, device="cpu", win=5.0):
    """把片子按 win 秒切窗,每窗算挥拍和球的数值。

    **和剪辑时用的是同一套函数**(`swing_stats` / `ball_activity`),
    不另写一份 —— 否则查出来的数值和实际放行时用的对不上,白查。
    """
    import shot_split as S
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = total / fps
    model = S._make_model(device)
    rows = []
    t = 0.0
    while t < dur - 1.0:
        t1 = min(dur, t + win)
        a, b = int(t * fps), int(t1 * fps)
        st = S.swing_stats(path, a, b, model)
        ba = S.ball_activity(path, t, t1)
        rows.append({
            "t0": t, "t1": t1,
            "pk": st["peaks_per_s"] if st else 0.0,
            "sp": st["speed_med"] if st else 0.0,
            "bm": ba["每帧球斑中位"] if ba else -1.0,
        })
        t = t1
    return rows, dur


def main():
    ap = argparse.ArgumentParser(description="抽查剪辑结果")
    ap.add_argument("video")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--n", type=int, default=24, help="抽多少帧")
    ap.add_argument("--win", type=float, default=5.0, help="判据窗口(秒)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-metrics", action="store_true", help="只出图,不算判据")
    a = ap.parse_args()

    if not os.path.exists(a.video):
        print("找不到:%s" % a.video)
        return 1
    name = os.path.splitext(os.path.basename(a.video))[0]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.video)),
                                "_check_%s.png" % name)
    frames, dur = sample_frames(a.video, a.n)
    if not frames:
        print("读不出帧")
        return 1
    # 标题只能用 ASCII:cv2.putText 画不了中文,会变成一串 ???
    contact_sheet(frames, a.cols, out, "%s   %.0fs" % (name, dur))
    print("联系表:%s" % out)
    print("时长 %.1fs,抽了 %d 帧" % (dur, len(frames)))
    if a.no_metrics:
        return 0
    print()
    import shot_split as S
    rows, _ = window_metrics(a.video, a.device, a.win)
    print("每 %.0f 秒窗口的判据数值(门槛:板/秒>=%.2f 腕速>=%.2f 球斑中位>=%.1f):"
          % (a.win, S.SWING_PEAKS_PER_S, S.SWING_SPEED_MIN,
             S.BALL_MEDIAN_MIN))
    print("%8s %7s %7s %8s   %s" % ("时间", "板/秒", "腕速", "球斑中位", "按判据"))
    for r in rows:
        swing_ok = (r["pk"] >= S.SWING_PEAKS_PER_S
                    and r["sp"] >= S.SWING_SPEED_MIN)
        ball_ok = r["bm"] >= S.BALL_MEDIAN_MIN
        verdict = "留" if (swing_ok and ball_ok) else "丢"
        why = ""
        if not swing_ok and not ball_ok:
            why = "(挥拍和球都不够)"
        elif not swing_ok:
            why = "(挥拍不够)"
        elif not ball_ok:
            why = "(没球)"
        print("%3.0f~%3.0fs %7.2f %7.2f %8.1f   %s %s"
              % (r["t0"], r["t1"], r["pk"], r["sp"], r["bm"],
                 verdict, why))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    sys.exit(main())
