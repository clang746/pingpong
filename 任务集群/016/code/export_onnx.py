#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 TrackNetV3 的 TrackNet 导出成 ONNX，并在服务器上用 onnxruntime 对一次。

任务-016 定下的路线：**服务器上训练，导出 ONNX，本机用 Pose2SimGPU 的
onnxruntime-gpu 推理**（本机所有 conda 环境都没有能用显卡的 torch）。

用法（服务器上，ballnet016 环境）：

    python export_onnx.py <ckpt.pt> <out.onnx>

导出后会：
  1. 打印输入输出名和形状（本机的 ballnet_infer.py 按这个来）；
  2. 用 onnxruntime 跑同一个随机输入，和 torch 的输出比最大绝对差，
     要求 < 1e-3（任务单的验收线）。
"""

import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, "/gemini/code/ballnet_016/TrackNetV3")
from utils.general import get_model, HEIGHT, WIDTH   # noqa: E402


def main():
    ckpt_path, out_path = sys.argv[1], sys.argv[2]
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    seq_len = ckpt["param_dict"]["seq_len"]
    bg_mode = ckpt["param_dict"]["bg_mode"]
    print("ckpt param_dict:", json.dumps(
        {k: v for k, v in ckpt["param_dict"].items() if not isinstance(v, dict)},
        ensure_ascii=False, default=str))

    model = get_model("TrackNet", seq_len, bg_mode).cpu().eval()
    model.load_state_dict(ckpt["model"])

    # bg_mode == 'concat' 时输入通道 = (seq_len + 1) * 3（中位背景图拼在最前面）
    in_ch = (seq_len + 1) * 3 if bg_mode == "concat" else seq_len * 3
    dummy = torch.rand(1, in_ch, HEIGHT, WIDTH, dtype=torch.float32)

    with torch.no_grad():
        ref = model(dummy).numpy()
    print("torch out:", ref.shape, "max", float(ref.max()))

    torch.onnx.export(
        model, dummy, out_path,
        input_names=["input"], output_names=["heatmap"],
        opset_version=17, do_constant_folding=True,
        dynamic_axes={"input": {0: "batch"}, "heatmap": {0: "batch"}},
    )
    print("saved:", out_path)

    m = onnx.load(out_path)
    onnx.checker.check_model(m)
    print("onnx checker ok; ir_version", m.ir_version)

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    print("input:", inp.name, inp.shape, inp.type)
    print("output:", out.name, out.shape, out.type)

    got = sess.run(None, {inp.name: dummy.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    print("onnxruntime vs torch max abs diff = %.3e" % diff)
    print("PASS" if diff < 1e-3 else "FAIL(>1e-3)")
    return 0 if diff < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
