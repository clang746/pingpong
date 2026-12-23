#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU 运行垫片:注册 pip 版 CUDA/cuDNN 的 DLL 目录后,转发执行目标脚本。

背景: Windows 上 `pip install nvidia-*-cu12` 的 DLL 藏在
site-packages/nvidia/*/bin,不在系统 PATH,onnxruntime-gpu 找不到就会
静默回退 CPU。本垫片开机把这些目录喂给进程,再跑目标脚本。

用法(必须用 Pose2SimGPU 环境的 python):
    python gpu_run.py --selftest
    python gpu_run.py batch_reference.py <视频目录> --out <输出> --device cuda ...
"""

import glob
import os
import runpy
import sys


def register_cuda_dlls():
    import site
    added = []
    for sp in site.getsitepackages():
        for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            added.append(d)
    return added


def selftest():
    dirs = register_cuda_dlls()
    print(f"注册 CUDA DLL 目录 {len(dirs)} 个")
    import onnxruntime as ort
    prov = ort.get_available_providers()
    print("providers:", prov)
    if "CUDAExecutionProvider" not in prov:
        print("❌ 没有 CUDA provider(onnxruntime-gpu 未生效)")
        return 1
    import time

    import numpy as np
    from rtmlib import BodyWithFeet
    print("加载模型到 GPU...")
    model = BodyWithFeet(mode="balanced", backend="onnxruntime", device="cuda")
    img = (np.random.rand(720, 1280, 3) * 255).astype("uint8")
    model(img)  # 预热(含首次显存分配/内核编译)
    t0 = time.time()
    n = 20
    for _ in range(n):
        model(img)
    dt = (time.time() - t0) / n
    print(f"✅ GPU 推理 {dt*1000:.0f} ms/帧 ({1/dt:.1f} fps)")
    print("   (CPU 基线约 125 ms/帧 / 8 fps,加速比≈{:.1f}x)".format(0.125 / dt))
    return 0


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    if len(sys.argv) < 2:
        sys.exit("用法: python gpu_run.py <脚本.py> [参数...] 或 --selftest")
    register_cuda_dlls()
    target = sys.argv[1]
    if not os.path.isabs(target):
        target = os.path.join(os.path.dirname(os.path.abspath(__file__)), target)
    sys.argv = [target] + sys.argv[2:]
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
