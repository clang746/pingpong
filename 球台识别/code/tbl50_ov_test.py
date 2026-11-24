# -*- coding: utf-8 -*-
"""公开数据上的开放词汇检测冒烟测试（服务器版）：Grounding DINO 能不能零训练框住乒乓球台。

公开帧（OpenTT，服务器上现成），对比 049 标定四角算 bbox IoU——回答「开源开放词汇模型
值不值得接进 050 链路（bbox → SAM2 → 044 配准）」。
用法（服务器，拿 gpu_big.lock）：
  HF_ENDPOINT=https://hf-mirror.com flock -x /gemini/code/zoo/gpu_big.lock \
    /gemini/code/envs/tbl36/bin/python tbl50_ov_test.py
"""
import json
import os

import cv2
import numpy as np
import torch

calib = json.load(open("/gemini/code/zoo/rv49/out/opentt_calib.json", encoding="utf-8"))
DATA = "/gemini/data-1/tbl50_data"
TESTS = [("game_1", "g1"), ("test_4", "t4"), ("game_5", "g5"), ("test_1", "t1")]


def quad_iou(qa, qb):
    qa, qb = np.asarray(qa, np.float32), np.asarray(qb, np.float32)
    x0, y0 = max(qa[:, 0].min(), qb[:, 0].min()), max(qa[:, 1].min(), qb[:, 1].min())
    x1, y1 = min(qa[:, 0].max(), qb[:, 0].max()), min(qa[:, 1].max(), qb[:, 1].max())
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    a = (qa[:, 0].max() - qa[:, 0].min()) * (qa[:, 1].max() - qa[:, 1].min())
    b = (qb[:, 0].max() - qb[:, 0].min()) * (qb[:, 1].max() - qb[:, 1].min())
    return inter / max(a + b - inter, 1.0)


from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection  # noqa: E402

mid = "IDEA-Research/grounding-dino-tiny"
proc = AutoProcessor.from_pretrained(mid)
model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to("cuda").eval()
print("grounding-dino-tiny loaded", flush=True)

from PIL import Image  # noqa: E402

for game, name in TESTS:
    p = os.path.join(DATA, game, "f0000014.jpg")
    if not os.path.exists(p):
        p = os.path.join(DATA, game, "f0000822.jpg")
    if not os.path.exists(p):
        print("== %s 无帧，跳过" % game, flush=True)
        continue
    img = cv2.imread(p)
    H, W = img.shape[:2]
    s = 960.0 / W
    img_s = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    Hs, Ws = img_s.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(img_s, cv2.COLOR_BGR2RGB))
    for text in ["table tennis table", "table"]:
        inputs = proc(images=pil, text=text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inputs)
        res = proc.post_process_grounded_object_detection(
            out, input_ids=inputs["input_ids"], threshold=0.20,
            text_threshold=0.25, target_sizes=[(Hs, Ws)])[0]
        print("== %s  '%s'" % (name, text), flush=True)
        qt = np.array(calib[game]["corners"]) * np.array([Ws / W, Hs / H])
        if len(res["boxes"]) == 0:
            print("   无检出", flush=True)
            continue
        bs = res["boxes"].cpu().numpy()
        ss = res["scores"].cpu().numpy()
        lbs = [str(x) for x in res["labels"]]
        for b, s2, lb in zip(bs, ss, lbs):
            quad = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]],
                            np.float32)
            print("   %s conf %.2f bbox %s (%dx%d) 框vs标定四角 IoU %.2f" % (
                lb, float(s2), [round(float(x)) for x in b],
                round(float(b[2] - b[0])), round(float(b[3] - b[1])), quad_iou(quad, qt)),
                flush=True)
print("OV_TEST_OK", flush=True)
