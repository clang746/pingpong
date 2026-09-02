# -*- coding: utf-8 -*-
"""统一的视频打开入口 —— 所有读视频的地方都必须走这里。

## 为什么需要这个文件

手机竖着拍的视频,**画面在文件里是横着存的**,另外附一个"显示时转 90 度"的
旋转矩阵(display matrix)。播放器会照着转,所以你在相册里看是正的。

但 OpenCV 默认**不转**:

    cap.get(cv2.CAP_PROP_ORIENTATION_META)  ->  90.0   (知道该转)
    cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)  ->   0.0   (但不转)

结果就是骨架躺着被分析,躯干倾角、前臂角度这些全部错 90 度 —— 而且**不报错**,
数据看着正常,只是全是废的。

2026-08-31 在真实素材里查到 97 段里有 2 段是这样(matches__004、students__016),
它们此前一直是躺着算的。开放手机上传后这会变成常态,必须在入口处一次性堵死。

打开 `CAP_PROP_ORIENTATION_AUTO` 后:
  - 带旋转的:1920x1080 -> 1080x1920,转正
  - 不带旋转的:尺寸不变,无副作用(已实测)
"""

import cv2


def open_video(path):
    """打开视频,并确保手机竖拍的画面被转正。

    返回 cv2.VideoCapture。调用方仍需自己检查 isOpened()。
    """
    cap = cv2.VideoCapture(str(path))
    # 必须在 open 之后设置。对没有旋转元数据的视频是空操作。
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def rotation_of(path):
    """这段视频带多少度的旋转元数据(0 表示没有)。只用于诊断和日志。"""
    cap = cv2.VideoCapture(str(path))
    try:
        return float(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0.0)
    finally:
        cap.release()
