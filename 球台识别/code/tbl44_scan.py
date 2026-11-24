# -*- coding: utf-8 -*-
"""全视频扫描：找"球台真的出现在画面里"的片段。

背景：students__012/013/014/017 的"最清晰帧"是人物特写，球台不在画面里——
不是算法错，是取景问题。本脚本用 LATTE-MV 的 YOLO（球台分割）对整段视频
每隔 N 帧扫一遍，报告球台可见的帧段；找到就用那些帧重建该场标注。

用法：python analysis/tbl44_scan.py [场次 ...]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from paths import DATA_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
LATTE = os.path.normpath(os.path.join(HERE, "..", "_repos", "LATTE-MV", "TableTracker"))
sys.path.insert(0, LATTE)
sys.path.insert(0, HERE)

OUT = DATA_ROOT + "/_wb_044"
STEP = 30          # 每 30 帧扫一帧
MIN_AREA = 0.05    # 台面至少占画面 5%


def main():
    os.chdir(LATTE)
    from ultralytics import YOLO
    from process import get_corners, extend_mask

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    yolo = YOLO("models_yolo/yolov8n-seg-finetuned1.pt").to(device)

    idx = json.load(open(os.path.join(OUT, "tbl44_index.json"), encoding="utf-8"))
    sessions = sys.argv[1:] or ["students__012_360902", "students__013_318c14",
                                "students__014_5339ba", "students__017_376c93"]
    for sk in sessions:
        vp = (idx.get(sk) or {}).get("video_path")
        if not vp or not os.path.exists(vp):
            print("%-26s 无视频" % sk)
            continue
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        hits = []
        fi = 0
        while fi < n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, im = cap.read()
            fi += STEP
            if not ok or im is None:
                continue
            r = yolo(im, verbose=False, conf=0.2)[0]
            cls = r.boxes.cls
            ti = torch.where(cls == 0)[0]
            best_a, best_q = 0, None
            for i in ti:
                m = r.masks.data[i].squeeze().cpu().detach().numpy()
                a = int((m > 0.5).sum()) / (m.shape[0] * m.shape[1])
                if a > best_a:
                    best_a = a
                    fy = im.shape[0] / m.shape[0]
                    fx = im.shape[1] / m.shape[1]
                    mm = extend_mask(m, 0, int(m.sum() / 4500))
                    mm = cv2.resize(mm, None, fx=fx, fy=fy,
                                    interpolation=cv2.INTER_LINEAR)
                    best_q = get_corners(mm).astype(float)
            if best_a >= MIN_AREA and best_q is not None and np.all(best_q > 0):
                hits.append((fi - STEP, round(best_a, 3)))
        cap.release()
        segs = []
        for fno, a in hits:
            if segs and fno - segs[-1][1] <= STEP * 2:
                segs[-1][1] = fno
            else:
                segs.append([fno, fno])
        segs = [[a, b] for a, b in segs if b - a >= STEP * 3]
        print("%-26s 总帧 %5d  台面可见帧 %3d  片段 %s"
              % (sk, n, len(hits), segs[:8] if segs else "无"))


if __name__ == "__main__":
    main()
