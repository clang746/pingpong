#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务-027 的路径约定（本机和服务器两套，自动按 os.name 选）。

服务器上除了 `/gemini/data-1/videos/v<id>.mp4`（平台数据集），其它输入
（表背景图、session_pnp.json、_wb_011 的 kp/3d npz、clips.csv）都放在
`/gemini/code/zoo/depth27/code/data/` 下（由本机上传，都是数字/小图，不是新视频）。

可用环境变量覆盖：DEPTH27_DATA、DEPTH27_VIDEOS、DEPTH27_OUT、DEPTH27_WEIGHTS、DEPTH27_REPOS。
"""
import os
from paths import DATA_ROOT

IS_WIN = os.name == "nt"

if IS_WIN:
    DATA = os.environ.get("DEPTH27_DATA", DATA_ROOT)
    OUT = os.environ.get("DEPTH27_OUT", DATA_ROOT + "/_wb_027")
    VIDEOS = os.environ.get("DEPTH27_VIDEOS", "")   # 空 = 用库里的 stored_path
    WEIGHTS = os.environ.get("DEPTH27_WEIGHTS", DATA_ROOT + "/_wb_027\weights")
    REPOS = os.environ.get("DEPTH27_REPOS", DATA_ROOT + "/_wb_027\repos")
else:
    DATA = os.environ.get("DEPTH27_DATA", "/gemini/code/zoo/depth27/code/data")
    OUT = os.environ.get("DEPTH27_OUT", "/gemini/code/zoo/depth27/out")
    VIDEOS = os.environ.get("DEPTH27_VIDEOS", "/gemini/data-1/videos")
    WEIGHTS = os.environ.get("DEPTH27_WEIGHTS", "/gemini/code/zoo/depth27/weights")
    REPOS = os.environ.get("DEPTH27_REPOS", "/gemini/code/zoo/depth27/repos")


def db_path():
    return os.path.join(DATA, "platform", "pingpong.db")


def wb11(name=""):
    return os.path.join(DATA, "_wb_011", name) if name else os.path.join(DATA, "_wb_011")


def wb12(name=""):
    return os.path.join(DATA, "_wb_012", name) if name else os.path.join(DATA, "_wb_012")


def table_bg(vid):
    return os.path.join(DATA, "platform", "table_bg", "%d.jpg" % vid)


def out_dir():
    return OUT


def video_path(vid, stored_path=None):
    """优先 VIDEOS 目录下的 v<id>.mp4，其次库里的 stored_path。"""
    if VIDEOS:
        p = os.path.join(VIDEOS, "v%d.mp4" % vid)
        if os.path.isfile(p):
            return p
    if stored_path and os.path.isfile(stored_path):
        return stored_path
    return None
