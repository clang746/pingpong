# -*- coding: utf-8 -*-
"""任务-050 第八轮 第 0 步：**自检** —— 拿训练集里 GT 已知的一帧跑推理，看框到底落在哪。

为什么必须做这一步
------------------
用户看了联系表直接说「框和球台都没什么关系」。这说明之前所有数字（val 2.97px、
帧间抖动 5px）都没反映真实质量，必须先把「推理管线本身对不对」和「模型在我们场馆失效」
这两件事分开。分不开就永远在瞎调。

做法：用 OpenTT（**公开数据，可以直接看图**）已知标定四角的一帧：
  GT  = opentt_calib 的四角（换算到 960 宽）
  预测 = kprun.predict 的输出
画在一张图上（绿=GT，红=预测），并把坐标打出来。一眼就能看出是换算错位还是模型错。

用法：
  python tbl50_selfcheck.py --model /gemini/code/zoo/tbl50/out_kp2/tbl50_kp_best.pt
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tbl50_net import UNet34           # noqa: E402
from tbl50_kptrain import canon        # noqa: E402
from tbl50_kprun import predict        # noqa: E402

CALIB = "/gemini/code/zoo/rv49/out/opentt_calib.json"
DATA = "/gemini/data-1/tbl50_data"
OUT = "/gemini/data-1/tbl50_kp"
SELF = "/gemini/data-1/tbl50_self/set3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/gemini/code/zoo/tbl50/out_kp2/tbl50_kp_best.pt")
    ap.add_argument("--games", nargs="*", default=["game_1", "game_3", "test_4"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(a.model, map_location=dev, weights_only=True)
    model = UNet34(attn=True, out_ch=4).to(dev).eval()
    model.load_state_dict(sd)
    calib = json.load(open(CALIB, encoding="utf-8"))
    os.makedirs(OUT, exist_ok=True)
    print("=" * 78)
    for g in a.games:
        d = os.path.join(DATA, g)
        fs = sorted([f for f in os.listdir(d) if f.endswith(".jpg")])
        if not fs:
            continue
        for frac in (0.25, 0.6):
            fn = fs[int(len(fs) * frac)]
            im = cv2.imread(os.path.join(d, fn))
            if im is None:
                continue
            H, W = im.shape[:2]
            # GT：标定四角（1920 空间）→ 960 空间
            q_gt = np.asarray(calib[g]["corners"], float)
            if q_gt[:, 0].max() > 960 * 1.02:
                q_gt = q_gt * (960.0 / 1920.0)
            q_gt = canon(q_gt)
            q_pr, conf = predict(model, im, dev)
            if q_pr is None:
                print("%-8s %-14s 预测为空" % (g, fn))
                continue
            # 用循环移位做最优配对的平均角点距离
            best = 1e9
            for bb in (q_pr, q_pr[::-1]):
                for k in range(4):
                    best = min(best, float(np.mean(np.linalg.norm(
                        q_gt - np.roll(bb, k, axis=0), axis=1))))
            # 画图（960 宽空间 → 原图）
            sc = W / 960.0
            vis = im.copy()
            cv2.polylines(vis, [np.round(q_gt * sc).astype(np.int32)], True, (0, 255, 0), 3)
            cv2.polylines(vis, [np.round(q_pr * sc).astype(np.int32)], True, (0, 0, 255), 3)
            for p in q_gt * sc:
                cv2.circle(vis, tuple(np.round(p).astype(int)), 5, (0, 255, 0), -1)
            for p in q_pr * sc:
                cv2.circle(vis, tuple(np.round(p).astype(int)), 5, (0, 0, 255), -1)
            cv2.putText(vis, "GT(green) vs PRED(red)  err %.1fpx  conf %.2f"
                        % (best, conf), (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
            dst = os.path.join(OUT, "selfcheck_%s_%s" % (g, fn.replace(".jpg", ".jpg")))
            cv2.imwrite(dst, vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print("%-8s %-14s 角点误差 %6.1f px  置信 %.2f  GT %s  PRED %s"
                  % (g, fn, best, conf,
                     [[round(p[0]), round(p[1])] for p in q_gt],
                     [[round(p[0]), round(p[1])] for p in q_pr]), flush=True)
            print("         图 → %s" % dst)
    print("=" * 78)


if __name__ == "__main__":
    main()
