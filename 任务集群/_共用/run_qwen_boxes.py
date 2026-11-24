# -*- coding: utf-8 -*-
"""服务器端：千问出框（只做这一件事，GPU 活）。

输入：manifest.json = {场次: [帧路径, ...]}（帧已缩到 960 宽，与本机 retry 口径一致）
输出：boxes.json = {场次: {帧路径: {box:[x1,y1,x2,y2], txt:...}}}

用法（ks2）：
  /gemini/code/envs/judge34/bin/python run_qwen_boxes.py <工作目录>
"""
import json
import os
import sys

import cv2
import torch

WORK = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, WORK)

from tbl44_qwen import PROMPTS, parse_box, ask  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

P = "/gemini/code/zoo/judge34/weights/qwen3vl2b"
proc = AutoProcessor.from_pretrained(P, trust_remote_code=True)
model = Qwen3VLForConditionalGeneration.from_pretrained(
    P, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True).eval()
print("模型就绪", flush=True)

man = json.load(open(os.path.join(WORK, "manifest.json"), encoding="utf-8"))
out = {}
for sk, frames in man.items():
    out[sk] = {}
    for fp in frames:
        bgr = cv2.imread(fp)
        if bgr is None:
            print("  读取失败", fp, flush=True)
            continue
        txt = ask(proc, model, bgr, PROMPTS["box"])
        box = parse_box(txt, bgr.shape[1], bgr.shape[0])
        out[sk][fp] = dict(box=box, txt=txt)
        print("%-24s %-16s box=%s" % (sk, os.path.basename(fp), box), flush=True)

json.dump(out, open(os.path.join(WORK, "boxes.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("boxes.json 完成", flush=True)
