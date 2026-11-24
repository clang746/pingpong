#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补丁 2：`_fast_resize` 不要回成 PIL Image。

第一版补丁把缩放换成 cv2 后又 `Image.fromarray(...)` 包回去，
而 `Image.fromarray` 走的是 `ndarray.tobytes()` —— 这台机器上实测
**116 ms/次**（1.5 MB 的数组），比缩放本身贵两个数量级。

调用方紧接着就是 `np.array(...)`，所以直接返回 ndarray 语义完全一样。
"""

import io

p = "/gemini/code/ballnet_016/TrackNetV3/dataset.py"
s = io.open(p, encoding="utf-8").read()

old = """def _fast_resize(img, W, H):
    import numpy as _np
    import cv2 as _cv2
    arr = img if isinstance(img, _np.ndarray) else _np.asarray(img)
    return Image.fromarray(_cv2.resize(arr, (W, H), interpolation=_cv2.INTER_AREA))"""
new = """def _fast_resize(img, W, H):
    import numpy as _np
    import cv2 as _cv2
    arr = img if isinstance(img, _np.ndarray) else _np.asarray(img)
    return _cv2.resize(arr, (W, H), interpolation=_cv2.INTER_AREA)"""
assert old in s, "第一版补丁不在，先跑 patch_dataset_fastresize.py"
io.open(p, "w", encoding="utf-8").write(s.replace(old, new, 1))
print("patched2")
