#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 TrackNetV3 的 dataset.py 里 PIL 缩放换成 cv2（任务-016，只改服务器上的副本）。

原因：这台机器上 `PIL.Image.resize` 实测 **8 帧/秒**，`cv2.resize` 是 **1178 帧/秒**。
训练/推理每帧都要 1080p -> 512x288，用 PIL 时整条数据流水线只有 0.8 帧/秒
（实测），30 个 epoch 根本跑不完。

只换缩放实现，坐标、通道顺序、归一化都没动。
原文件备份在 dataset.py.orig016。
"""

import io
import re
import sys

p = "/gemini/code/ballnet_016/TrackNetV3/dataset.py"
s = io.open(p, encoding="utf-8").read()

if "_fast_resize" in s:
    print("already patched")
    sys.exit(0)

helper = '''

# ---- 任务-016 补丁：PIL 的 resize 在这台机器上 8 帧/秒，cv2 是 1178 帧/秒 ----
# 训练/推理都要对每一帧做 1080p -> 512x288 的缩放，用 PIL 的话整条流水线
# 只有 0.8 帧/秒（实测），30 个 epoch 根本跑不完。这里换成 cv2，语义不变。
def _fast_resize(img, W, H):
    import numpy as _np
    import cv2 as _cv2
    arr = img if isinstance(img, _np.ndarray) else _np.asarray(img)
    return Image.fromarray(_cv2.resize(arr, (W, H), interpolation=_cv2.INTER_AREA))
'''

anchor = "data_dir = 'data'"
assert anchor in s, "找不到 data_dir 定义，dataset.py 版本不对？"
s = s.replace(anchor, anchor + "\n" + helper, 1)

pat = re.compile(r"(\w+)\.resize\(size=\(self\.WIDTH, self\.HEIGHT\)\)")
s, n = pat.subn(r"_fast_resize(\1, self.WIDTH, self.HEIGHT)", s)
io.open(p, "w", encoding="utf-8").write(s)
print("replaced", n)
