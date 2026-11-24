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


# ---- 同一段视频的"衍生骨架"子目录 ----
#
# 一段视频的分析目录里,除了系统自动挑人跑出来的主骨架,还可能有按某个人
# 重跑的衍生骨架,放在子目录里:
#     <分析目录>/me/<轨迹号>/      上传者说"这是我",按那个人逐帧重跑(backend/self_pick.py)
#     <分析目录>/staff/<轨迹号>/   工作人员选的人重跑(预留,还没启用)
# 它们**不是新视频**,是同一段视频里某个人的另一副骨架。
#
# **递归扫 `**/*_angles.csv` 之类的脚本必须跳过它们**,否则同一段视频会被多算
# 一段(2026-09-20 查出:build_growth_reference 建成长刻度时会把别人的数据当成
# 一段额外的素材)。判断只写在这里一份,各脚本调 is_derived(),别各写一遍。
ME_SUBDIR = "me"
DERIVED_SUBDIRS = (ME_SUBDIR, "staff")


def is_derived(path):
    """这个文件或目录在不在某段视频的衍生骨架子目录里(<分析目录>/<衍生子目录>/<轨迹号>/ 之下)。

    三个条件都要满足,才算衍生:子目录名是 me/staff、后面紧跟纯数字的轨迹号、
    **上一层本身是一段视频的分析目录**(里面有主骨架的 *_angles.csv)。
    只看名字的话,哪天有个素材子集叫 staff、底下的视频目录又是数字编号,
    就会被整个漏掉。只有名字对上的少数路径才去查文件系统,扫描不会变慢。
    """
    import glob
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    for i, p in enumerate(parts):
        if (p in DERIVED_SUBDIRS and 0 < i and i + 1 < len(parts)
                and parts[i + 1].isdigit()):
            parent = os.sep.join(parts[:i])
            # **必须 escape**:目录名里的 [ ] 会被 glob 当成字符集,匹配不到角度表,
            # 这个 me 目录就又被当成新视频了。网上素材的标题带括号很常见。
            if glob.glob(os.path.join(glob.escape(parent) + os.sep, "*_angles.csv")):
                return True
    return False


# 各脚本用到的固定子目录,集中在这里,免得又散回去。
REFERENCE_ANALYSIS = under("reference_analysis")
DATASET = under("dataset")
LABEL_BATCH = under("标注批次")
LABEL_TOOL = under("标注工具")
SCORING = under("待打分")
