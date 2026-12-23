#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-034 第 4 步第 2 小步：在公开画面上出图，用来调提示词。

只读 OpenTTGames（公开数据，CC BY-NC-SA 4.0），不碰我们自己的画面。
用 rtmlib 的 Body（COCO 17）出骨架，按第 3 步的画法渲染成
raw / 原骨架 / 错题 ×0.25 / 错题 ×0.10 / 手臂放大 几套图，
产出目录结构和 render_index.json 与第 3 步一致，好让 judge34_vlm.py 直接复用。

命令：
    python judge34_pubcal.py --video /gemini/data-1/openttgames/test_1.mp4 \
        --ann /gemini/code/zoo/judge34/ann/test_1/ball_markup.json \
        --out /gemini/code/zoo/judge34/out/pub --n 20
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def pick_frames(ann_path, total, n):
    """从标注里均匀挑 n 个「确定有人在打」的帧号。

    优先用 ball_markup（带球坐标）；没有就退到 events_markup（击球/落点帧）。
    """
    with open(ann_path, encoding="utf-8") as f:
        marks = json.load(f)
    if ann_path.endswith("ball_markup.json"):
        ok = sorted(int(k) for k, v in marks.items()
                    if isinstance(v, dict) and v.get("x", -1) >= 0
                    and 0 <= int(k) < total)
    else:
        ok = sorted(int(k) for k in marks if 0 <= int(k) < total)
    if len(ok) <= n:
        return ok
    idx = np.linspace(0, len(ok) - 1, n).astype(int)
    return [ok[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tag", default="pub")
    args = ap.parse_args()

    import judge34_render as R
    from rtmlib import Body

    os.makedirs(args.out, exist_ok=True)
    from video_io import open_video
    cap = open_video(args.video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_want = pick_frames(args.ann, total, args.n)
    print("挑 %d 帧：%s" % (len(frames_want), frames_want[:5]), flush=True)

    body = Body(mode="performance", device="cpu", backend="onnxruntime")
    index = []
    n_ok = 0
    for fno in frames_want:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ok, img = cap.read()
        if not ok:
            print("读不到 %d" % fno); continue
        kps, scs = body(img)
        if len(kps) == 0:
            print("%d 没人" % fno); continue
        # 取面积最大的那个人
        areas = [(k[:, 0].max() - k[:, 0].min()) * (k[:, 1].max() - k[:, 1].min())
                 for k in kps]
        j = int(np.argmax(areas))
        kp = np.array(kps[j], dtype=float)
        sc = np.array(scs[j], dtype=float)
        if (sc > 0.3).sum() < 6:
            print("%d 有效点太少" % fno); continue
        stem = "%s_f%06d" % (args.tag, fno)
        cands = {"wholebody": {"files": [stem + ".jpg"], "k": kp[None], "s": sc[None]}}
        anchor = {"files": [stem + ".jpg"], "k": kp[None], "s": sc[None]}
        box = R.crop_box(kp, sc, img.shape[1], img.shape[0], margin=0.12)
        if box is None:
            print("%d 框不出来" % fno); continue
        imgs, meta = R.render_one(img, box, cands, anchor, stem + ".jpg")
        for name, im in imgs.items():
            p = os.path.join(args.out, "%s__%s.jpg" % (stem, name))
            cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1].tofile(p)
        index.append({"stem": stem, "category": "公开画面", "video_id": args.tag,
                      "frame": fno, "n_person": len(kps),
                      "n_valid_kp": int((sc > 0.3).sum())})
        n_ok += 1
        if n_ok % 5 == 0:
            print("已出 %d 帧" % n_ok, flush=True)
    cap.release()

    with open(os.path.join(args.out, "render_index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    print(json.dumps({"frames": n_ok, "out": args.out,
                      "files": len(os.listdir(args.out))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
