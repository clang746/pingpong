#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-036 第二轮 路线 B：学长论文（Uplifting Table Tennis, WACV 2026）配套的
球台 13 关键点模型，调用侧。

- 仓库：/gemini/code/zoo/tbl36/repos/UpliftingTableTennis（从 spin31 只读复制，
  GPL-3.0；权重许可未写明，按**非商用科研**对待，只出提议不进产品）。
- 模型：segformerpp_b2（主）+ hrnet（辅，可略）；输入单帧，输出 (13,3)=[x,y,visibility]。
- 13 点里哪 4 个是台面四角：用仓库自带示例图（公开画面）标定一次，下标写死进
  CORNER_IDX（核实过程见结果文件）。

本文件只写**我们的调用代码**，不拷 GPL 源码进仓库。不读库、不读真值。

用法（服务器）：
  /gemini/code/envs/tbl36_ut/bin/python tbl36_utt.py --mode calib      # 示例图定下标
  /gemini/code/envs/tbl36_ut/bin/python tbl36_utt.py --mode run \
      --sessions-json .../sessions.json --bg-dir .../bg --out .../utt
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = "/gemini/code/zoo/tbl36/repos/UpliftingTableTennis"
# 台面四角在 13 点里的下标（0 基）——用示例图标定后填，见 --mode calib
# 用示例图（WTT Incheon 转播机位）标定：0=近右, 1=远右, 4=近左, 5=远左
# （2/3=中线与近/远边交点, 6-10=球网底/顶各点, 11/12=左右边中点）
CORNER_IDX = [0, 1, 4, 5]
CORNER_NAMES = ["近右", "远右", "近左", "远左"]


def _load_model(name="segformerpp_b2"):
    sys.path.insert(0, REPO)
    import torch                      # noqa
    from interface import TableDetector
    return TableDetector(model_name=name)


def mode_calib(out_dir):
    """在仓库自带示例图上跑一遍，把 13 点画出来（公开画面，允许看）。"""
    os.makedirs(out_dir, exist_ok=True)
    import cv2
    ex = os.path.join(REPO, "example_images")
    if not os.path.isdir(ex) or not os.listdir(ex):
        import torch
        folder = torch.hub.load(REPO, "download_example_images",
                                local_folder=ex, trust_repo=True, source="local")
        ex = folder
    files = sorted(f for f in os.listdir(ex) if f.endswith(".png"))[:3]
    model = _load_model()
    imgs = [cv2.imread(os.path.join(ex, f)) for f in files]
    kps, _ = model.predict(imgs)
    for i, (f, kp) in enumerate(zip(files, kps)):
        vis = imgs[i].copy()
        for j, (x, y, v) in enumerate(kp):
            cv2.circle(vis, (int(x), int(y)), 8, (0, 255, 0), -1)
            cv2.putText(vis, str(j), (int(x) + 6, int(y) - 6), 0, 0.8,
                        (255, 255, 255), 2)
        out = os.path.join(out_dir, "calib_%s" % f.replace(".png", ".jpg"))
        cv2.imwrite(out, vis)
        print("示例图 %s -> %s" % (f, out))
        print("  13 点：", [[int(x), int(y), int(v)] for x, y, v in kp])


def mode_run(sessions_json, bg_dir, out_dir, model_name="segformerpp_b2"):
    """对每个场次的背景帧跑 13 点。→ <out>/B_<场次>.json"""
    os.makedirs(out_dir, exist_ok=True)
    import cv2
    S = json.load(open(sessions_json, encoding="utf-8"))
    model = _load_model(model_name)
    n_ok = 0
    for sk, d in S.items():
        vid = d.get("video_id")
        bgp = os.path.join(bg_dir, "%s.jpg" % vid)
        if not vid or not os.path.exists(bgp):
            continue
        img = cv2.imread(bgp)
        if img is None:
            continue
        try:
            kps, _ = model.predict([img])
            kp = kps[0]
        except Exception as e:
            print("%-30s 推理失败：%s" % (sk, str(e)[:120]))
            continue
        res = {"session_key": sk, "video_id": vid, "model": model_name,
               "kpts13": [[float(x), float(y), float(v)] for x, y, v in kp],
               "corners": {"idx": CORNER_IDX,
                           "names": CORNER_NAMES,
                           "pts": [[float(kp[i][0]), float(kp[i][1]),
                                    float(kp[i][2])] for i in CORNER_IDX]}}
        with open(os.path.join(out_dir, "B_%s.json" % sk), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        n_ok += 1
        print("%-30s ok（可见点 %d/13）" %
              (sk, sum(1 for x, y, v in kp if v > 0)))
    print("写出 %d 个" % n_ok)


def mode_run_video(sessions_json, video_dir, out_dir, model_name="segformerpp_b2"):
    """每个场次：背景帧 + 视频里 5 张备用帧都跑 13 点，逐角取中位数。

    坐标映射：predict() 的输出硬乘了 1920/1600=1.2（作者假设 1080p 输入），
    对 (W,H) 的输入要再乘 (W/1920, H/1080) 才是原图坐标 —— 用 1280/1920
    对照实验定出来的，见结果文件。
    """
    os.makedirs(out_dir, exist_ok=True)
    import cv2
    S = json.load(open(sessions_json, encoding="utf-8"))
    model = _load_model(model_name)
    alt_at = [0.10, 0.28, 0.46, 0.64, 0.82]
    n_ok = 0
    for sk, d in S.items():
        vid = d.get("video_id")
        if not vid:
            continue
        vp = os.path.join(video_dir, "v%d.mp4" % vid)
        bgp = os.path.join(bg_dir_, "%s.jpg" % vid) if (bg_dir_ := None) else None
        imgs = []
        bgp = os.path.join(BG_DIR, "%s.jpg" % vid)
        if os.path.exists(bgp):
            im = cv2.imread(bgp)
            if im is not None:
                imgs.append(("背景", im))
        if os.path.exists(vp):
            cap = cv2.VideoCapture(vp)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            for i, fr in enumerate(alt_at, 1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(fr * (total - 1))))
                ok, im = cap.read()
                if ok:
                    imgs.append(("备用%d" % i, im))
            cap.release()
        if len(imgs) < 3:
            print("%-30s 图不够（%d）" % (sk, len(imgs)))
            continue
        H, W = imgs[0][1].shape[:2]
        allk = []
        for name, im in imgs:
            try:
                kps, _ = model.predict([im])
                allk.append(kps[0])
            except Exception as e:
                print("%-30s %s 推理失败 %s" % (sk, name, str(e)[:80]))
        if len(allk) < 3:
            continue
        arr = np.stack(allk)                      # (n,13,3)
        med = np.median(arr[:, :, :2], axis=0)    # 逐角中位数
        vis = np.median(arr[:, :, 2], axis=0)
        kps = [[float(med[j][0] * W / 1920.0), float(med[j][1] * H / 1080.0),
                float(vis[j])] for j in range(13)]
        res = {"session_key": sk, "video_id": vid, "model": model_name,
               "n_frames": len(allk), "map": "x*(W/1920), y*(H/1080)",
               "kpts13": kps,
               "corners": {"idx": CORNER_IDX, "names": CORNER_NAMES,
                           "pts": [[kps[i][0], kps[i][1], kps[i][2]]
                                   for i in CORNER_IDX]}}
        with open(os.path.join(out_dir, "B_%s.json" % sk), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        n_ok += 1
        print("%-30s ok（%d 帧，可见 %d/13）" %
              (sk, len(allk), sum(1 for x, y, v in kps if v > 0)))
    print("写出 %d 个" % n_ok)


def mode_unseen(sessions_json, video_dir, out_dir, model_name="segformerpp_b2"):
    """没见过的时刻：每场取 3 个新时刻（避开 0.10/0.28/0.46/0.64/0.82 和背景帧），
    同样逐角中位数。→ <out>/B2_<场次>.json"""
    os.makedirs(out_dir, exist_ok=True)
    import cv2
    S = json.load(open(sessions_json, encoding="utf-8"))
    model = _load_model(model_name)
    unseen_at = [0.19, 0.55, 0.91]
    n_ok = 0
    for sk, d in S.items():
        vid = d.get("video_id")
        if not vid:
            continue
        vp = os.path.join(video_dir, "v%d.mp4" % vid)
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        allk = []
        for fr in unseen_at:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(fr * (total - 1))))
            ok, im = cap.read()
            if not ok:
                continue
            try:
                kps, _ = model.predict([im])
                allk.append(kps[0])
            except Exception as e:
                print("%-30s t=%.2f 失败 %s" % (sk, fr, str(e)[:80]))
        cap.release()
        if len(allk) < 2:
            print("%-30s 帧不够" % sk)
            continue
        H, W = im.shape[:2]
        arr = np.stack(allk)
        med = np.median(arr[:, :, :2], axis=0)
        vis = np.median(arr[:, :, 2], axis=0)
        kps = [[float(med[j][0] * W / 1920.0), float(med[j][1] * H / 1080.0),
                float(vis[j])] for j in range(13)]
        res = {"session_key": sk, "video_id": vid, "model": model_name,
               "kind": "unseen", "times": unseen_at, "n_frames": len(allk),
               "kpts13": kps}
        with open(os.path.join(out_dir, "B2_%s.json" % sk), "w",
                  encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        n_ok += 1
        print("%-30s ok（%d 帧）" % (sk, len(allk)))
    print("写出 %d 个" % n_ok)


BG_DIR = "/gemini/code/zoo/tbl36/r2/bg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["calib", "run", "run_video", "unseen"],
                    required=True)
    ap.add_argument("--sessions-json", default="sessions.json")
    ap.add_argument("--bg-dir", default=BG_DIR)
    ap.add_argument("--video-dir", default="/gemini/data-1/videos")
    ap.add_argument("--out", default="utt")
    ap.add_argument("--model", default="segformerpp_b2")
    a = ap.parse_args()
    if a.mode == "calib":
        mode_calib(a.out)
    elif a.mode == "run":
        mode_run(a.sessions_json, a.bg_dir, a.out, a.model)
    elif a.mode == "run_video":
        mode_run_video(a.sessions_json, a.video_dir, a.out, a.model)
    else:
        mode_unseen(a.sessions_json, a.video_dir, a.out, a.model)


if __name__ == "__main__":
    main()
