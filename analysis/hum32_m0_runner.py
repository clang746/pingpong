#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务-032 · 跑 M0（4D-Humans）的启动包装，不改第三方仓库一行代码。

为什么需要它
------------
`/gemini/code/4D-Humans` 的环境不是现成的：占用的 `spin31` 缺 pytorch_lightning，
`hum32_gvhmr` 有 pl 但缺 webdataset。而 `hmr2/datasets/__init__.py` 只是
**顺带** `import webdataset as wds`，真正用的 `vitdet_dataset.py` 里根本不用它
（已 grep 确认）。为了不往别人的环境里装包，这里把缺的模块挂成空壳再拉起官方脚本。

规矩：**不修改 4D-Humans 仓库任何文件**，只在本进程的 sys.modules 里补洞。
如果哪天官方脚本真的用到了这些模块，会当场 AttributeError，不会静默算错。

用法（参数与官方完全一致）：
  REAL_FOCAL=1069.23 python hum32_m0_runner.py <video> <kp.npz> <out.npz> [stride]
"""

import os
import runpy
import sys
import types

REPO = "/gemini/code/4D-Humans"
TARGET = os.path.join(REPO, "tools", "run_video_cam.py")

# `hmr2/datasets/__init__.py` 会顺带 import image_dataset / mocap_dataset，
# 它们依赖一串只在**训练数据加载**时才用到的包（webdataset、braceexpand…）。
# 我们只借 ViTDetDataset 做推理，所以这些可以挂空壳。
# pyrender 用仓库自带的 _stubs（里面有完整的 Node/Mesh 哑类），不要自己造
CANDIDATES = ("webdataset", "braceexpand", "detectron2", "detectron2.config",
              "detectron2.structures")


def patch_missing():
    filled = []
    for name in CANDIDATES:
        try:
            __import__(name)
            continue
        except Exception:
            pass
        mod = types.ModuleType(name)
        mod.__path__ = []          # 让它看起来像个包，允许 import 子模块
        sys.modules[name] = mod
        filled.append(name)
    if filled:
        sys.stderr.write("[hum32_m0_runner] 已用空壳顶替缺失模块：%s\n" % ", ".join(filled))
    return filled


def bypass_datasets_init():
    """预占 `hmr2.datasets` 包名，绕开它的 __init__。

    为什么不能靠 stub：`hmr2/datasets/__init__.py` 第 34 行有
    `class MixedWebDataset(wds.WebDataset)`，是**在 import 时就要执行的类定义**，
    空壳模块会让它 AttributeError。而我们要的 `vitdet_dataset.py` 只依赖
    `.utils` + cv2/skimage/torch/yacs，完全不需要 webdataset 那一套训练数据加载器。
    所以直接把 `hmr2.datasets` 换成一个带 __path__ 的空包，子模块照常加载。
    """
    import hmr2  # 父包 __init__ 是空的，安全
    pkg = types.ModuleType("hmr2.datasets")
    pkg.__path__ = [os.path.join(REPO, "hmr2", "datasets")]
    sys.modules["hmr2.datasets"] = pkg
    sys.stderr.write("[hum32_m0_runner] 已绕开 hmr2.datasets.__init__（只加载子模块）\n")


def alias_numpy_core():
    """把 `numpy._core` 别名到 `numpy.core`，让 numpy 2.x 存的 ckpt 能在 1.x 下 unpickle。

    报错长这样：`ModuleNotFoundError: No module named 'numpy._core'`。
    原因是 numpy 2.0 把 `numpy.core` 改名为 `numpy._core`，pickle 里记的是新路径；
    本机唯一带 pytorch_lightning 的 `hum32_gvhmr` 环境是 numpy 1.23.5。
    这里只在**本进程**注册别名，不动环境、不改 ckpt，属于标准兼容 shim。
    """
    import numpy
    if hasattr(numpy, "_core"):
        return                      # 已经是 numpy 2.x，不需要
    import numpy.core as _core
    sys.modules["numpy._core"] = _core
    for sub in ("multiarray", "numeric", "umath", "numerictypes",
                "_multiarray_umath", "_dtype", "_methods", "overrides", "function_base"):
        try:
            sys.modules["numpy._core." + sub] = __import__(
                "numpy.core." + sub, fromlist=["_"])
        except Exception:
            pass
    sys.stderr.write("[hum32_m0_runner] 已把 numpy._core 别名到 numpy.core（numpy %s）\n"
                     % numpy.__version__)


def main():
    if len(sys.argv) < 4:
        sys.stderr.write(__doc__)
        return 2
    # _stubs 放最前：让 `import pyrender` 命中仓库自带的空壳
    sys.path.insert(0, os.path.join(REPO, "_stubs"))
    sys.path.insert(0, REPO)
    alias_numpy_core()
    patch_missing()
    bypass_datasets_init()
    sys.argv = [TARGET] + sys.argv[1:]
    runpy.run_path(TARGET, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
