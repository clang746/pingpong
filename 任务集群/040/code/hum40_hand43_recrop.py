# -*- coding: utf-8 -*-
"""任务-043 第 5 步：手部「居中」重裁（对照现有以腕为中心的裁法）。

现有裁法（hum40_hamer.py）：ROI 中心 = **腕点**，边长 = 2.0 × 0.7 × 前臂像素长。
本脚本：ROI 中心 = **手部 21 点的重心**（RTMW 独立 2D 点），边长 = 2.2 × 手部包围盒长边，
        出界用边缘像素补（保证手完整且居中）。命名/尺寸口径与旧裁法一致，只有"居中"这一项不同。

用法：
  python analysis/hum40_hand43_recrop.py --out <DATA_ROOT>/_wb_040/h43_center/crops \
      --segs H_hum40_v66_0_274 H_hum40_v71_0_89 H_hum40_v74_1034_1103
"""
import argparse
import json
import os
import sys

import numpy as np
from paths import DATA_ROOT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r"E:\乒乓球动作识别\analysis")     # hum40_hand（只读 import）
import hum40_hand as H                                  # noqa: E402
import hum40_hamer as HM                                # noqa: E402

NPZ_DIR = DATA_ROOT + "/_wb_040\npz"
RTMW_DIR = DATA_ROOT + "/_wb_040\h43"


def crop_pad(img, cx, cy, side):
    """以 (cx,cy) 为中心、边长 side 的正方形裁剪，出界用边缘像素反射补齐。"""
    h, w = img.shape[:2]
    half = side / 2.0
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x1 - w), max(0, y1 - h)
    if pl or pt or pr or pb:
        img = __import__("cv2").copyMakeBorder(img, pt, pb, pl, pr, __import__("cv2").BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pl, y0 + pt, x1 + pl, y1 + pt
    return img[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--segs", nargs="*", default=None)
    ap.add_argument("--side-factor", type=float, default=2.2)
    ap.add_argument("--min-side", type=float, default=48.0)
    ap.add_argument("--max-side", type=float, default=420.0)
    ap.add_argument("--conf", type=float, default=0.3)
    a = ap.parse_args()

    import cv2
    names = a.segs or sorted(os.path.basename(p)[:-4]
                             for p in __import__("glob").glob(os.path.join(NPZ_DIR, "H_hum40_*.npz")))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name in names:
        d = np.load(os.path.join(NPZ_DIR, name + ".npz"), allow_pickle=True)
        st = json.loads(str(d["settings"]))
        hw = (int(st["height"]), int(st["width"]))
        focal = float(st.get("focal") or (0.5 * hw[0] / np.tan(np.radians(30))))
        Xc = np.asarray(d["joints_cam"], np.float64)
        uv = H.project_cam(Xc, focal, hw)
        frames = np.asarray(d["frames"])
        fa = np.linalg.norm(uv[:, H.ELBOWS, :] - uv[:, H.WRISTS, :], axis=-1)
        hand_px = fa * 0.7
        rp = os.path.join(RTMW_DIR, "rtmw_%s.npz" % name)
        pts = conf = None
        if os.path.exists(rp):
            r = np.load(rp, allow_pickle=True)
            pts, conf = np.asarray(r["pts"], float), np.asarray(r["conf"], float)
        video = HM.source_video(int(st.get("video_id")))
        cap = cv2.VideoCapture(video)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        seg_dir = os.path.join(a.out, name)
        os.makedirs(seg_dir, exist_ok=True)
        n = 0
        for t, af in enumerate(frames):
            af = int(af)
            if af < 0 or af >= nf:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, af)
            ok, frame = cap.read()
            if not ok:
                continue
            for k in range(2):
                cx = cy = None
                side = None
                if pts is not None and t < len(pts):
                    p = pts[t, k]
                    c = conf[t, k]
                    m = np.isfinite(p).all(axis=-1) & (c > a.conf)
                    if m.sum() >= 6:
                        P = p[m]
                        cx, cy = float(P[:, 0].mean()), float(P[:, 1].mean())
                        span = float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1])))
                        side = span * a.side_factor
                if cx is None:                       # 兜底：仍用骨架腕 + 前臂尺度
                    cx, cy = float(uv[t, H.WRISTS[k], 0]), float(uv[t, H.WRISTS[k], 1])
                    side = float(hand_px[t, k]) * 2.0
                side = float(np.clip(side, a.min_side, a.max_side))
                crop = crop_pad(frame, cx, cy, side)
                if crop.size == 0:
                    continue
                fn = "%s_f%04d_k%d.jpg" % (name, t, k)
                cv2.imwrite(os.path.join(seg_dir, fn), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"seg": name, "f": fn, "i": int(t), "k": int(k), "abs": af,
                             "cx": round(cx, 1), "cy": round(cy, 1), "side": round(side, 1)})
                n += 1
        cap.release()
        print("  %-28s %d 帧 → %d 张居中裁剪" % (name, len(frames), n), flush=True)
    json.dump(rows, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"))
    print("RECROP_OK 共 %d 张，输出 %s" % (len(rows), a.out))


if __name__ == "__main__":
    main()
