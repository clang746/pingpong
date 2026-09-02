# -*- coding: utf-8 -*-
"""数据目录的唯一来源。

## 为什么有这个文件

原来十来个脚本各自写死 `E:\\pingpong_data\\...`。在开发机上没问题,
但换台机器(尤其是 Linux 服务器)就全废 —— 而且**不会报错到明面上**:
自动重训会 `os.listdir` 一个不存在的目录,抛异常后被当成"这次没训成",
看日志才知道从来没成功过。

所以统一从环境变量取,并给一个跟当前系统匹配的兜底值。

## 怎么配

    PINGPONG_DATA=/srv/pingpong/data        # Linux 服务器
    PINGPONG_DATA=E:\\pingpong_data          # 开发机(也是不设时的默认)
"""

import os

# 不设环境变量时:Windows 上沿用原来的 E:\pingpong_data(开发机不用改任何东西),
# 其他系统退到 /srv/pingpong/data。
_DEFAULT = (r"E:\pingpong_data" if os.name == "nt"
            else "/srv/pingpong/data")

DATA_ROOT = os.environ.get("PINGPONG_DATA", _DEFAULT)


def under(*parts):
    """拼一个 DATA_ROOT 下的路径。"""
    return os.path.join(DATA_ROOT, *parts)


# 各脚本用到的固定子目录,集中在这里,免得又散回去。
REFERENCE_ANALYSIS = under("reference_analysis")
DATASET = under("dataset")
LABEL_BATCH = under("标注批次")
LABEL_TOOL = under("标注工具")
SCORING = under("待打分")
