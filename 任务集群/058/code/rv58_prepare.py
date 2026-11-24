# -*- coding: utf-8 -*-
"""任务-058 · HaMeR 第一步：在 ks2 本地裁手部 ROI（省掉上传几十 GB jpg）。

与生产 `hum40_hamer.stage_prepare` 同一套投影/ROI 逻辑（复用 hum40_hand 的函数），
区别只是：H 目录参数化、视频取 `/gemini/data-1/videos/v{vid}.mp4`（ks2 本地，cv2 能读）。

用法：
  python rv58_prepare.py --h-dir /gemini/data-1/wb058/f --out /gemini/data-1/wb058/crops \
      [--only v65] [--skip 0 --limit 12]
产物：<out>/<段名>/<段名>_f%04d_k%d.jpg + manifest.jsonl（逐段一个目录）
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

CODE = "/gemini/code/zoo/rv58/code"
sys.path.insert(0, CODE)
import hum40_hand as H  # noqa: E402

VIDEO_DIR = "/gemini/data-1/videos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import cv2

    os.makedirs(a.out, exist_ok=True)
    segs = sorted(glob.glob(os.path.join(a.h_dir, "H_hum40_*.npz")))
    if a.only:
        segs = [p for p in segs if a.only in os.path.basename(p)]
    if a.skip:
        segs = segs[a.skip:]
    if a.limit:
        segs = segs[:a.limit]
    print("待裁 %d 段" % len(segs), flush=True)
    for si, p in enumerate(segs, 1):
        name = os.path.basename(p).replace(".npz", "")          # H_hum40_v113_0_5551
        out_seg = os.path.join(a.out, name)
        flag = os.path.join(out_seg, "_done.json")
        if os.path.exists(flag):
            print("[%d/%d] %-28s 已裁过" % (si, len(segs), name), flush=True)
            continue
        d = np.load(p, allow_pickle=True)
        st = json.loads(str(d["settings"]))
        Xc = np.asarray(d["joints_cam"], np.float64)
        hw = (int(st["height"]), int(st["width"]))
        focal = float(st.get("focal") or (0.5 * hw[0] / np.tan(np.radians(30))))
        frames = np.asarray(d["frames"])
        uv = H.project_cam(Xc, focal, hw)
        fa = np.linalg.norm(uv[:, H.ELBOWS, :] - uv[:, H.WRISTS, :], axis=-1)
        hand_px = fa * 0.7
        vid = int(st.get("video_id"))
        video = os.path.join(VIDEO_DIR, "v%d.mp4" % vid)
        if not os.path.exists(video):
            print("[%d/%d] %-28s !! 视频缺失 %s" % (si, len(segs), name, video), flush=True)
            continue
        cap = cv2.VideoCapture(video)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        os.makedirs(out_seg, exist_ok=True)
        man, n = [], 0
        for i, af in enumerate(frames):
            af = int(af)
            if af < 0 or af >= nf:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, af)
            ok, fr = cap.read()
            if not ok:
                continue
            for k in range(2):
                roi = H.roi_of(uv[i, H.WRISTS[k]], hand_px[i, k], hw, pad=2.0)
                if roi is None:
                    continue
                x0, y0, x1, y1 = roi
                crop = fr[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                fn = "%s_f%04d_k%d.jpg" % (name, i, k)
                cv2.imwrite(os.path.join(out_seg, fn), crop)
                man.append({"file": fn, "frame": int(af), "i": i, "k": k,
                            "uv": [float(uv[i, H.WRISTS[k], 0]), float(uv[i, H.WRISTS[k], 1])],
                            "hand_px": float(hand_px[i, k]), "size": [int(crop.shape[1]), int(crop.shape[0])]})
                n += 1
        cap.release()
        with open(os.path.join(out_seg, "manifest.jsonl"), "w", encoding="utf-8") as f:
            for m in man:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        json.dump({"n": n, "frames": int(len(frames)), "video": video, "focal": focal},
                  open(flag, "w", encoding="utf-8"), ensure_ascii=False)
        print("[%d/%d] %-28s %d 张（%d 帧）" % (si, len(segs), name, n, len(frames)), flush=True)


if __name__ == "__main__":
    main()
